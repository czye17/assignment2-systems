import os
import json
import timeit
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.cuda.nvtx as nvtx
import torch.nn as nn

from cs336_basics.optimizer import AdamW
from cs336_basics.model import BasicsTransformerLM, Linear, Embedding, RMSNorm
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.bench_model import MODEL_PARAM_DICT

# TODO: Figure out FSDP


DEBUG = False
LOCAL = not torch.cuda.is_available()
if LOCAL:
    VOCAB_SIZE = 100
    SEQ_LEN = 32
    BATCH_SIZE = 4
    WARMUP = 1
    BENCH_ITER = 1
    OUTPUT_DIR = 'outputs/ddp_local/'
else:
    VOCAB_SIZE = 10000
    SEQ_LEN = 512
    BATCH_SIZE = 4
    WARMUP = 5
    BENCH_ITER = 10
    OUTPUT_DIR = '/czye/cs336/ass2/ddp'


def nccl_if_available():
    if torch.cuda.is_available():
        return 'nccl'
    else:
        return 'gloo'


def cuda_if_available(rank):
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        return f'cuda:{rank}'
    else:
        return 'cpu'


def setup(rank, world_size):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "29500"
    dist.init_process_group(nccl_if_available(), rank=rank, world_size=world_size)


class DDPNaive(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model
        self.ddp_type = 'naive'

        # rank = dist.get_rank()
        with torch.no_grad():
            for param in model.parameters():
                # print(f'[before broadcast] rank {rank} param: {param}')
                dist.broadcast(param, src=0)
                # print(f'[after broadcast] rank {rank} param: {param}')


    def forward(self, x):
        return self.module(x)


    def finish_gradient_synchronization(self, benchmark=False):
        # rank = dist.get_rank()
        world_size = dist.get_world_size()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if benchmark:
            if device.startswith('cuda'): torch.cuda.synchronize()
            start_time = timeit.default_timer()

        for p in self.module.parameters():
            if p.requires_grad and p.grad is not None:
                # print(f'[before reduce] rank {rank} param: {p.grad.data}')
                dist.all_reduce(p.grad)
                # dist.barrier()
                p.grad /= world_size
                # print(f'[after reduce] rank {rank} param: {p.grad.data}')

        if benchmark:
            if device.startswith('cuda'): torch.cuda.synchronize()
            elapsed = timeit.default_timer() - start_time
            return elapsed


class DDPFlat(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model
        self.ddp_type = 'flat'

        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)


    def forward(self, x):
        return self.module(x)


    def finish_gradient_synchronization(self, benchmark=False):
        world_size = dist.get_world_size()
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        if benchmark: 
            if device.startswith('cuda'): torch.cuda.synchronize()
            start_time = timeit.default_timer()

        param_grad_list = [p.grad for p in self.module.parameters() if (p.requires_grad) and (p.grad is not None)]
        param_grads = torch._utils._flatten_dense_tensors(param_grad_list)
        dist.all_reduce(param_grads)
        param_grads /= world_size
        unflattened_param_grads = torch._utils._unflatten_dense_tensors(param_grads, param_grad_list)
        i = 0
        for p in self.module.parameters():
            if p.requires_grad and p.grad is not None:
                p.grad = unflattened_param_grads[i]
                i += 1
        
        if benchmark: 
            if device.startswith('cuda'): torch.cuda.synchronize()
            comm_time = timeit.default_timer() - start_time
            return comm_time


class DDP(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model
        self.ddp_type = 'overlap'
        self.handle_list = []

        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(self.ddp_grad_hook)


    def ddp_grad_hook(self, p):
        world_size = dist.get_world_size()
        p.grad /= world_size
        handle  = dist.all_reduce(p.grad, async_op=True)
        self.handle_list.append(handle)


    def forward(self, x):
        return self.module(x)   


    def finish_gradient_synchronization(self, benchmark=False):        
        for h in self.handle_list:
            h.wait()
        self.handle_list = []


class ToyFSDPModel(nn.Module):
    """Simple model using cs336_basics Linear and Embedding for FSDP testing."""

    def __init__(self, vocab_size=100, d_model=64, d_ff=128):
        super().__init__()
        from cs336_basics.model import Embedding, Linear, RMSNorm

        self.embedding = Embedding(vocab_size, d_model)
        self.norm1 = RMSNorm(d_model)
        self.linear1 = Linear(d_model, d_ff)
        self.norm2 = RMSNorm(d_ff)
        self.linear2 = Linear(d_ff, d_model)
        self.lm_head = Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embedding(x)
        x = self.norm1(x)
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.norm2(x)
        x = self.linear2(x)
        x = self.lm_head(x)
        return x


class FSDP(nn.Module):
    def __init__(self, model, compute_dtype):
        super().__init__()
        self.module = model
        self.compute_dtype = compute_dtype
        self.grad_handle_list = []

        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
                if param.requires_grad:
                    param.register_post_accumulate_grad_hook(self.fsdp_post_grad_hook_param)

        self.triggers = {}
        self.bck_triggers = {}
        self.master_weights = {}
        self.weight_shapes = {}
        self.fwd_handles = {}
        self.bck_handles = {}

        world_size = dist.get_world_size()
        rank = dist.get_rank()

        param_list = []
        mod_cnt = 0
        with torch.no_grad():
            for mod in model.modules():
                if isinstance(mod, Linear) or isinstance(mod, Embedding):
                    param = mod.weight
                    param_list.append(param)
                    if mod_cnt == 0:
                        trigger_mod = mod
                        trigger_param = param
                    out_shape, in_shape = param.shape
                    self.weight_shapes[param] = (out_shape, in_shape)
                    if DEBUG and rank == 0 and mod_cnt == 0:
                        print(f'[setup] rank {rank} cnt {mod_cnt} full data {param.data}')

                    assert (out_shape % world_size == 0), f'out shape {out_shape} does not divide world size {world_size}'
                    start = rank * (out_shape // world_size)
                    end = (rank + 1) * (out_shape // world_size)

                    # permanent weight is slice of full weight
                    self.master_weights[param] = param.data[start:end].detach().clone()
                    param.data = self.master_weights[param]

                    if DEBUG and mod_cnt == 0:
                        print(f'[setup] rank {rank} cnt {mod_cnt} slice shape: {param.data.shape} full_shape {(out_shape, in_shape)}')
                        print(f'[setup] rank {rank} cnt {mod_cnt} slice data: {param.data}')

                    self.fwd_handles[param] = None
                    self.bck_handles[param] = None
                    if mod_cnt > 1:
                        self.triggers[trigger_param] = param
                        if isinstance(trigger_mod, Linear): self.bck_triggers[param] = trigger_param

                    mod.register_forward_pre_hook(self.fsdp_fwd_pre_hook)
                    mod.register_forward_hook(self.fsdp_fwd_post_hook)
                    if isinstance(mod, Linear): 
                        mod.register_full_backward_pre_hook(self.fsdp_pre_grad_hook)

                    mod_cnt += 1
                    if mod_cnt > 1:
                        trigger_mod = mod
                        trigger_param = param

        self.bck_param_ids = [id(p) for p in param_list[-2:]] if len(param_list) > 2 else [id(p) for p in param_list]
        self.fwd_params = param_list[:2] if len(param_list) > 2 else param_list

    def fsdp_fwd_pre_hook(self, mod, x):
        param = mod.weight
        if self.fwd_handles[param] is not None:
            self.fwd_handles[param].wait()
            self.fwd_handles[param] = None
        if DEBUG:
            rank = dist.get_rank()
            print(f'[pre-hook] rank {rank} shape: {param.data.shape} type: {param.data.dtype}')

    def gather_param_weight(self, param, fwd=True, async_op=True):
        out_shape, in_shape = self.weight_shapes[param]
        if async_op:
            param.data = torch.empty((out_shape, in_shape), dtype=self.compute_dtype, device=param.device)
            handle = dist.all_gather_into_tensor(param.data, self.master_weights[param].to(self.compute_dtype), async_op=True)
            if fwd:
                self.fwd_handles[param] = handle
            else:
                self.bck_handles[param] = handle
        else:
            param.data = torch.empty((out_shape, in_shape), dtype=torch.float32, device=param.device)
            dist.all_gather_into_tensor(param.data, self.master_weights[param], async_op=False)
    
    def fsdp_fwd_post_hook(self, mod, x, out):
        param = mod.weight
        if param in self.triggers:
            with torch.no_grad():
                target_param = self.triggers[param]
                self.gather_param_weight(target_param)
                param.data = self.master_weights[param]

                if DEBUG:
                    rank = dist.get_rank()
                    print(f'[post-hook] rank {rank} target shape: {target_param.data.shape} desired: {self.weight_shapes[target_param]}')
                    print(f'[post-hook] rank {rank} shape: {param.data.shape} dtype: {param.data.dtype} full shape: {self.weight_shapes[target_param]}')

    def fsdp_pre_grad_hook(self, mod, grad_out):
        param = mod.weight
        if id(param) in self.bck_param_ids:
            self.gather_param_weight(param, fwd=False)
        if self.bck_handles[param] is not None:
            self.bck_handles[param].wait()
            self.bck_handles[param] = None

    def fsdp_post_grad_hook_param(self, p):
        world_size = dist.get_world_size()
        p.grad /= world_size
        if p in self.weight_shapes:
            p.data = self.master_weights[p]

            rank_grad = p.grad.data.detach().clone().to(torch.float32)
            out_shape, in_shape = self.weight_shapes[p]
            p.grad.data = torch.empty((out_shape // world_size, in_shape), dtype=torch.float32, device=p.device)
            if DEBUG:
                rank = dist.get_rank()
                print(f'[post-grad] rank {rank} rank grad shape: {rank_grad.shape} full grad shape: {p.grad.data.shape}')
                print(f'[post-grad] rank {rank} total shape: {self.weight_shapes[p]}')
                print(f'[post-grad] rank {rank} rank grad dtype: {rank_grad.dtype} full grad dtype: {p.grad.data.dtype}')
            handle = dist.reduce_scatter_tensor(p.grad.data, rank_grad, async_op=True)
        else:
            handle = dist.all_reduce(p.grad, async_op=True)
        self.grad_handle_list.append(handle)

        if p in self.bck_triggers:
            with torch.no_grad():
                target_param = self.bck_triggers[p]
                self.gather_param_weight(target_param, fwd=False)

    def forward(self, *inputs, **kwargs):
        for param in self.fwd_params:
            self.gather_param_weight(param)
        return self.module(*inputs, **kwargs)

    def finish_gradient_synchronization(self):
        for h in self.grad_handle_list:
            h.wait()
        self.grad_handle_list = []

    def gather_full_params(self):
        param_dict = {}
        for name, param in self.module.named_parameters():
            if param in self.weight_shapes:
                self.gather_param_weight(param, async_op=False)
            param_dict[name] = param.data
        return param_dict


def bench_fsdp(rank, world_size):
    setup(rank, world_size)
    device = cuda_if_available(rank)
    model = ToyFSDPModel().to(device)

    optim = AdamW(params=model.parameters())
    ddp_model = FSDP(model, compute_dtype=torch.float16)

    x = torch.randint(0, 100, (BATCH_SIZE * SEQ_LEN,), device=device)

    optim.zero_grad()
    out = ddp_model(x)
    loss = out.sum()
    loss.backward()
    ddp_model.finish_gradient_synchronization()
    optim.step()
    
    dist.destroy_process_group()


def bench_ddp(rank, world_size, ddp_class):
    setup(rank, world_size)
    device = cuda_if_available(rank)

    model, optim = get_model_optim(device)
    ddp_model = ddp_class(model)
    if ddp_model.ddp_type == 'overlap':
        print(f'WARNING: DDP with asynchronous hooks does not support individual communication benchmarking!')
    times = []
    comm_pcts = None if ddp_model.ddp_type == 'overlap' else []

    dataset =  np.random.randint(0, VOCAB_SIZE, BATCH_SIZE * SEQ_LEN * 2)
    x, y = get_batch(dataset, BATCH_SIZE, SEQ_LEN, device)

    for i in range(WARMUP):
        train_one_step(ddp_model, x, y, optim, device, benchmark=False)

    for i in range(BENCH_ITER):
        with nvtx.range(f'ddp:{ddp_model.ddp_type}:{i}'):
            elapsed, comm = train_one_step(ddp_model, x, y, optim, device, benchmark=True)
            times.append(elapsed)
            if comm is not None: comm_pcts.append(comm / elapsed)

    result =  {'type': ddp_model.ddp_type,
               'rank': rank,
        'elapsed': times,
        'comm_pct': comm_pcts,
    }
    if rank > 0:
        dist.gather_object(result)
    else:
        result_list = [{} for i in range(world_size)]
        dist.gather_object(result, result_list)
        output_path = f'{OUTPUT_DIR}/{ddp_model.ddp_type}.json'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(result_list, f)

    dist.destroy_process_group()


def train_one_step(ddp_model, x, y, optim, device, benchmark=True):
    bench_comm = benchmark and (ddp_model.ddp_type != 'overlap')
    if device.startswith('cuda'): torch.cuda.synchronize()
    if benchmark: start_time = timeit.default_timer()

    optim.zero_grad()
    if benchmark:
        with nvtx.range('forward'):
            out = ddp_model(x)
        with nvtx.range('backward'):
            loss = cross_entropy(out, y)
            loss.backward()
        with nvtx.range('grad_sync'):
            comm_time = ddp_model.finish_gradient_synchronization(benchmark=bench_comm)
        with nvtx.range('optim step'):
            optim.step()
    else:
        out = ddp_model(x)
        loss = cross_entropy(out, y)
        loss.backward()
        comm_time = ddp_model.finish_gradient_synchronization(benchmark=bench_comm)
        optim.step()

    if device.startswith('cuda'): torch.cuda.synchronize()
    if benchmark: 
        elapsed_time = timeit.default_timer() - start_time
        return elapsed_time, comm_time


def get_model_optim(device):
    model_size = 'tiny' if LOCAL else 'medium'
    model_params = MODEL_PARAM_DICT[model_size]
    vocab = VOCAB_SIZE
    context_length = SEQ_LEN
    d_model = model_params['d_model']
    num_layers = model_params['num_layers']
    num_heads = model_params['num_heads']
    d_ff = model_params['d_ff']
    model = BasicsTransformerLM(vocab_size=vocab, context_length = context_length, d_model = d_model, num_layers = num_layers, num_heads = num_heads, d_ff=d_ff)

    model.to(device)

    optim = AdamW(params=model.parameters())
    return model, optim


def main():
    world_size = 2
    # mp.spawn(fn=bench_fsdp, args=(world_size, ), nprocs=world_size, join=True)
    mp.spawn(fn=bench_ddp, args=(world_size, DDPNaive), nprocs=world_size, join=True)
    mp.spawn(fn=bench_ddp, args=(world_size, DDPFlat), nprocs=world_size, join=True)
    mp.spawn(fn=bench_ddp, args=(world_size, DDP), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
