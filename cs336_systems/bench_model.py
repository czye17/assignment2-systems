import numpy as np
import torch
import json
import os
import argparse

import timeit

from cs336_basics.model import BasicsTransformerLM
from cs336_basics.optimizer import AdamW
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy


MODEL_PARAM_DICT = {
    'small': {
        'd_model': 768,
        'd_ff': 3072,
        'num_layers': 12,
        'num_heads': 12
    },
    'medium': {
        'd_model': 1024,
        'd_ff': 4096,
        'num_layers': 24,
        'num_heads': 16
    }, 
    'large': {
        'd_model': 1280,
        'd_ff': 5120,
        'num_layers': 36,
        'num_heads': 20
    },
    'xl': {
        'd_model': 2560,
        'd_ff': 10240,
        'num_layers': 32,
        'num_heads': 32
    },
    '10b': {
        'd_model': 4608,
        'd_ff': 12288,
        'num_layers': 50,
        'num_heads': 36
    }
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, choices=['small' ,'medium', 'large', 'xl', '10b'], default='small', help='model size')
    parser.add_argument('--ctxt', type=int, default=512, help='context length')
    parser.add_argument('--vocab', type=int, default=10000, help='vocab size')
    parser.add_argument('--batch', type=int, default=4, help='batch size')

    parser.add_argument('--benchmark', type=str, choices=['forward', 'back', 'optim'], default='forward', help='benchmark setup')
    parser.add_argument('--warmup' ,type=int, default=5, help='warmup')
    parser.add_argument('--bench_iter', type=int, default=10, help='benchmark iter')
    parser.add_argument('--dump', type=str, help='dump path', required=True)

    args = parser.parse_args()
    device = cuda_if_available()
    if device == 'cuda': torch.cuda.reset_max_memory_allocated()

    model, optim = get_model_optim(args)
    
    dataset = generate_random_data(args)

    batch_size = args.batch
    context_length = args.ctxt
    x, y = get_batch(dataset, batch_size, context_length, device=cuda_if_available())

    warmup = args.warmup
    iters = args.bench_iter
    benchmark = args.benchmark

    for _ in range(warmup):
        run_profile(model, optim, x, y, benchmark)

    times = []
    for _ in range(iters):
        times.append(run_profile(model, optim, x, y, benchmark, device))

    dump_path = args.dump
    memory_gb = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0
    os.makedirs(os.path.dirname(dump_path), exist_ok=True)
    with open(dump_path, 'w') as f:
        json.dump({'times': times, 'mem': memory_gb}, f)

    return times

def run_profile(model, optim, x, y, benchmark, device=None):
    if device == 'cuda': torch.cuda.synchronize()
    start_time = timeit.default_timer()

    if benchmark == 'forward':
        model.eval()
        with torch.no_grad():
            out = model(x)
    if benchmark == 'back':
        model.train()
        optim.zero_grad()
        out = model(x)
        loss = cross_entropy(out, y)
        loss.backward()
    if benchmark == 'optim':
        model.train()
        optim.zero_grad()
        out = model(x)
        loss = cross_entropy(out, y)
        loss.backward()
        optim.step()

    if device == 'cuda': torch.cuda.synchronize()
    elapsed = timeit.default_timer() - start_time
    return elapsed
    

def get_model_optim(args):
    model_params = MODEL_PARAM_DICT[args.model]
    vocab = args.vocab
    context_length = args.ctxt
    d_model = model_params['d_model']
    num_layers = model_params['num_layers']
    num_heads = model_params['num_heads']
    d_ff = model_params['d_ff']
    model = BasicsTransformerLM(vocab_size=vocab, context_length = context_length, d_model = d_model, num_layers = num_layers, num_heads = num_heads, d_ff=d_ff)

    device = cuda_if_available()
    model.to(device)

    optim = AdamW(params=model.parameters())
    return model, optim


def generate_random_data(args):
    num_examples = args.batch * args.ctxt
    vocab_size = args.vocab 

    data = np.random.randint(0, vocab_size, size=(num_examples))
    return data


def cuda_if_available():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'


if __name__ == '__main__':
    main()


# usage 

# uv run python -m cs336_systems.bench_model --model small --benchmark forward --dump /czye/cs336/ass2/e2ebench/forward_small.json
# uv run python -m cs336_systems.bench_model --model medium --benchmark forward --dump /czye/cs336/ass2/e2ebench/forward_med.json
# uv run python -m cs336_systems.bench_model --model large --benchmark forward --dump /czye/cs336/ass2/e2ebench/forward_large.json
# uv run python -m cs336_systems.bench_model --model xl --benchmark forward --dump /czye/cs336/ass2/e2ebench/forward_xl.json
# uv run python -m cs336_systems.bench_model --model 10b --benchmark forward --dump /czye/cs336/ass2/e2ebench/forward_10b.json

# uv run python -m cs336_systems.bench_model --model small --benchmark back --dump /czye/cs336/ass2/e2ebench/back_small.json
# uv run python -m cs336_systems.bench_model --model medium --benchmark back --dump /czye/cs336/ass2/e2ebench/back_med.json
# uv run python -m cs336_systems.bench_model --model large --benchmark back --dump /czye/cs336/ass2/e2ebench/back_large.json
# uv run python -m cs336_systems.bench_model --model xl --benchmark back --dump /czye/cs336/ass2/e2ebench/back_xl.json
# uv run python -m cs336_systems.bench_model --model 10b --benchmark back --dump /czye/cs336/ass2/e2ebench/back_10b.json

# uv run python -m cs336_systems.bench_model --model small --benchmark optim --dump /czye/cs336/ass2/e2ebench/optim_small.json
# uv run python -m cs336_systems.bench_model --model medium --benchmark optim --dump /czye/cs336/ass2/e2ebench/optim_med.json
# uv run python -m cs336_systems.bench_model --model large --benchmark optim --dump /czye/cs336/ass2/e2ebench/optim_large.json
# uv run python -m cs336_systems.bench_model --model xl --benchmark optim --dump /czye/cs336/ass2/e2ebench/optim_xl.json
# uv run python -m cs336_systems.bench_model --model 10b --benchmark optim --dump /czye/cs336/ass2/e2ebench/optim_10b.json

# kubectl cp aryalab/czye-336:/czye/cs336/ass2/e2ebench assignment2-systems/outputs
