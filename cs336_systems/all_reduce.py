import os
import json
import timeit
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WARMUP = 5
ITERS = 10
OUTPUT_PATH = '/czye/cs336/ass2/parallel/all_reduce.json'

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

def distributed_demo(rank, world_size, vector_size, size_str):
    setup(rank, world_size)
    device = cuda_if_available(rank)
    data = torch.rand((vector_size,), device=device)

    for i in range(WARMUP):
        dist.all_reduce(data)

    times = torch.zeros((ITERS,), device=device)
    for i in range(ITERS):
        if device == f'cuda:{rank}': torch.cuda.synchronize()
        start_time = timeit.default_timer()
        # print(f"rank {rank} data (before all-reduce): {data}")
        dist.all_reduce(data)
        # print(f"rank {rank} data (after all-reduce): {data}")
        if device == f'cuda:{rank}': torch.cuda.synchronize()
        elapsed_time = timeit.default_timer() - start_time
        times[i] = elapsed_time

    average_time = torch.mean(times)
    output_list = [0 for i in range(world_size)]
    # dist.all_gather_object(output_list, average_time)
    if rank == 0:
        dist.gather_object(average_time, object_gather_list=output_list)
        print(f'rank {rank}: elapsed_times {output_list}')
        with open(OUTPUT_PATH, 'rw') as f:
            output_obj = json.load(f)
            output_obj[str((world_size, size_str))] = {
                'elapsed': output_list
            }
            json.dump(output_obj, f)
    else:
        dist.gather_object(average_time)

    dist.destroy_process_group()


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    for world_size in [2, 4, 6]:
        for data_size_mb in [1, 10, 100, 1000]:
        # for data_size_mb in [1]:
            vector_size = int((data_size_mb * 1e6) // 4) # length of float32 array
            mp.spawn(fn=distributed_demo, args=(world_size, vector_size, data_size_mb), nprocs=world_size, join=True)
            

if __name__ == '__main__':
    main()
