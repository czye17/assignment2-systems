import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from statistics import mean
from cs336_basics.optimizer import AdamW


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


class DDP(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.module = model

        # rank = dist.get_rank()
        for param in model.parameters():
            # print(f'[before broadcast] rank {rank} param: {param}')
            dist.broadcast(param, src=0)
            # print(f'[after broadcast] rank {rank} param: {param}')


    def forward(self, x):
        return self.module(x)


    def finish_gradient_synchronization(self):
        # rank = dist.get_rank()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        for p in self.module.parameters():
            if p.requires_grad and p.grad is not None:
                # print(f'[before reduce] rank {rank} param: {p.grad.data}')
                dist.all_reduce(p.grad)
                # dist.barrier()
                p.grad /= world_size
                # print(f'[after reduce] rank {rank} param: {p.grad.data}')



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


def main():
    world_size = 2
    mp.spawn(fn=ddp_local, args=(world_size, ), nprocs=world_size, join=True)


if __name__ == '__main__':
    main()
