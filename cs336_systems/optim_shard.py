import os
import timeit
import json
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from itertools import accumulate

from cs336_basics.optimizer import AdamW
from cs336_basics.model import BasicsTransformerLM
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy
from cs336_systems.bench_model import MODEL_PARAM_DICT
from cs336_systems.ddp import DDP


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


"""
Differences between this implmentation all ZeRO Stage 1

1. We partition by tensor (not by parameter), so the partitions are not exactly equal.
2. ZeRO uses a single all-gather to gather all parameters, whereas we broadcast one param at a time.
3. 
"""


class ShardedOptimizer(torch.optim.Optimizer):
    def __init__(self, params, optimizer_cls, **kwargs): 
        world_size = dist.get_world_size()
        self.rank_sizes = torch.zeros((world_size, ), dtype=torch.int64)
        self.param_to_rank = {}
        self.local_groups = []
        self.is_constructed = False

        super().__init__(params, kwargs)
        self.optim = optimizer_cls(self.local_groups, **kwargs)
        self.is_constructed = True

    def step(self, closure=None, **kwargs):
        val = self.optim.step(closure, **kwargs)

        for p_grp in self.param_groups:
            for p in p_grp['params']:
                true_rank = self.param_to_rank[p]
                with torch.no_grad():
                    dist.broadcast(p, src=true_rank)

        return val


    def add_param_group(self, param_group): 
        super().add_param_group(param_group)

        rank = dist.get_rank()
        grp_local_params = []
        for p in param_group['params']:
            min_rank = torch.argmin(self.rank_sizes).item()
            self.rank_sizes[min_rank] += p.numel()
            self.param_to_rank[p] = min_rank
            if min_rank == rank:
                grp_local_params.append(p)
        local_group = dict(param_group)
        local_group['params'] = grp_local_params
        self.local_groups.append(local_group)
        if self.is_constructed:
            self.optim.add_param_group(local_group)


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


def get_max_memory():
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated()
    else:
        return None


def get_memory():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated()
    else:
        return None


def reset_peak_memory():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def bench_shard_opt_mem(rank, world_size, shard_opt):
    setup(rank, world_size)
    device = cuda_if_available(rank)

    model, optim = get_model_optim(device, shard_opt)
    model_mem_max = get_max_memory()
    model_mem = get_memory()

    dataset =  np.random.randint(0, VOCAB_SIZE, BATCH_SIZE * SEQ_LEN * 2)
    x, y = get_batch(dataset, BATCH_SIZE, SEQ_LEN, device)

    optim.zero_grad()
    out = model(x)
    loss = cross_entropy(out, y)
    loss.backward()
    model.finish_gradient_synchronization()

    before_optim_max = get_max_memory()
    before_optim = get_memory()
    optim.step()
    after_optim_max = get_max_memory()
    after_optim = get_memory()

    result =  {'shard_opt': shard_opt,
               'rank': rank,
               'model': (model_mem, model_mem_max),
               'before_opt': (before_optim, before_optim_max),
               'after_opt': (after_optim, after_optim_max),
    }
    if rank > 0:
        dist.gather_object(result)
    else:
        result_list = [{} for i in range(world_size)]
        dist.gather_object(result, result_list)
        shard_str = 'shard' if shard_opt else 'naive'
        output_path = f'{OUTPUT_DIR}/mem_{shard_str}.json'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(result_list, f)
    
    dist.destroy_process_group()


def bench_shard_opt_time(rank, world_size, shard_opt):
    setup(rank, world_size)
    device = cuda_if_available(rank)

    model, optim = get_model_optim(device, shard_opt)
    dataset =  np.random.randint(0, VOCAB_SIZE, BATCH_SIZE * SEQ_LEN * 2)
    x, y = get_batch(dataset, BATCH_SIZE, SEQ_LEN, device)

    for i in range(WARMUP):
        train_one_step(model, x, y, optim)

    times = []
    for i in range(BENCH_ITER):
        elapsed = train_one_step(model, x, y, optim)
        times.append(elapsed)

    result =  {'shard_opt': shard_opt,
               'rank': rank,
               'elapsed': times
    }

    if rank > 0:
        dist.gather_object(result)
    else:
        result_list = [{} for i in range(world_size)]
        dist.gather_object(result, result_list)
        shard_str = 'shard' if shard_opt else 'naive'
        output_path = f'{OUTPUT_DIR}/time_{shard_str}.json'
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(result_list, f)
    
    dist.destroy_process_group()


def train_one_step(model, x, y, optim):
    if torch.cuda.is_available(): torch.cuda.synchronize()
    start_time = timeit.default_timer()

    optim.zero_grad()
    out = model(x)
    loss = cross_entropy(out, y)
    loss.backward()
    model.finish_gradient_synchronization()
    optim.step()

    if torch.cuda.is_available(): torch.cuda.synchronize()
    elapsed_time = timeit.default_timer() - start_time
    return elapsed_time


def get_model_optim(device, shard_opt=True):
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
    model = DDP(model)

    if shard_opt:
        optim = ShardedOptimizer(model.parameters(), AdamW)
    else:
        optim = AdamW(model.parameters())

    return model, optim


def main():
    world_size = 2
    mp.spawn(fn=bench_shard_opt_mem, args=(world_size, True), nprocs=world_size, join=True)
    mp.spawn(fn=bench_shard_opt_mem, args=(world_size, False), nprocs=world_size, join=True)
    mp.spawn(fn=bench_shard_opt_time, args=(world_size, True), nprocs=world_size, join=True)
    mp.spawn(fn=bench_shard_opt_time, args=(world_size, False), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
