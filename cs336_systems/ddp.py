import os
import json
import timeit
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from statistics import mean
from cs336_systems.toy_model import ToyModel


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

        model_state = model.state_dict()
        print(model_state)
        for param in model.named_parameters():
            dist.broadcast(model_state[param], src=0)


    def forward(self, x):
        return self.module(x)

    def finish_gradient_synchronizatinon():
        pass


def main():
    model = ToyModel()
    ddp_model = DDP(model)
    
if __name__ == '__main__':
    main()
