import os
import json
import timeit
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from cs336_basics.optimizer import AdamW
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.bench_model import MODEL_PARAM_DICT


LOCAL = not torch.cuda.is_available()
if LOCAL:
    VOCAB_SIZE = 100
    SEQ_LEN = 32
    BATCH_SIZE = 4
    WARMUP = 1
    BENCH_ITER = 1
    OUTPUT_DIR = 'outputs/ddp'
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


class _FC2(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 50, bias=True)
        self.fc.bias.requires_grad = False

    def forward(self, x):
        x = self.fc(x)
        return x


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 10, bias=False)
        self.fc2 = _FC2()
        self.fc3 = nn.Linear(50, 10, bias=False)
        self.relu = nn.ReLU()
        self.no_grad_fixed_param = nn.Parameter(torch.tensor([2.0, 2.0]), requires_grad=False)

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def ddp_local(rank, world_size):
    setup(rank, world_size)
    device = cuda_if_available(rank)

    model = ToyModel().to(device=device)
    ddp_model = DDP(model)
    optim = AdamW(ddp_model.parameters())

    x = torch.rand((4, 10), device=device)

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
    mp.spawn(fn=bench_ddp, args=(world_size, DDPNaive), nprocs=world_size, join=True)
    mp.spawn(fn=bench_ddp, args=(world_size, DDPFlat), nprocs=world_size, join=True)
    mp.spawn(fn=bench_ddp, args=(world_size, DDP), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
