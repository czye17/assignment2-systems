from __future__ import annotations

import argparse
import json
import math
import os
import timeit

import einx
import torch
import torch.nn as nn
import torch.cuda.nvtx as nvtx
from torch.utils.checkpoint import checkpoint
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int
from torch import Tensor

from cs336_basics.nn_utils import softmax


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    d_k = K.shape[-1]
    attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if mask is not None:
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension

    return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


MODEL_DIM = [16, 32, 64, 128]
CONTEXT_LENGTH = [256, 1024, 4096, 8192, 16384]


def get_random_inputs(context_length, model_dim, batch_size=8, device=None):
    device = cuda_if_available() if device is None else device
    return torch.randn((batch_size, context_length, model_dim), device=device, requires_grad=True)


def get_output_path(args):
    if args.compile:
        return '/czye/cs336/ass2/flashattention/compile_benchmark.json'
    else:
        return '/czye/cs336/ass2/flashattention/init_benchmark.json'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--compile', action='store_true', help='compile')
    args = parser.parse_args()

    warmup = 10
    bench_iter = 100
    output_dict = {}

    output_path = get_output_path(args)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    for dim in MODEL_DIM:
        skip_larger_back = False
        for ctx in CONTEXT_LENGTH:
                torch._dynamo.reset()
                attn_fn = torch.compile(scaled_dot_product_attention, dynamic=False) if args.compile else scaled_dot_product_attention

                skip_larger = False
                for_times = []
                back_times = []
                back_mem = []
                try:
                    for i in range(warmup):
                        profile_attention(ctx, dim, attn_fn=attn_fn)
                    for t in range(bench_iter):
                        for_times.append(profile_attention(ctx, dim, attn_fn=attn_fn))
                    output_dict[str((dim, ctx))] = {'forward_time': for_times}
                except torch.cuda.OutOfMemoryError:
                    print(f'OOM error at dim {dim} and seq len {ctx}: forward pass.')
                    output_dict[str((dim, ctx))] = 'OOM'
                    skip_larger = True

                with open(output_path, 'w') as f:
                    json.dump(output_dict, f)
                torch.cuda.empty_cache()

                if skip_larger: break # move to next dimension
                if skip_larger_back: continue # try only forward

                try:
                    for i in range(warmup):
                        profile_attention_backwards(ctx, dim, attn_fn=attn_fn)
                    for t in range(bench_iter):
                        back_t, back_m = profile_attention_backwards(ctx, dim, attn_fn=attn_fn)
                        back_times.append(back_t)
                        back_mem.append(back_m)
                    output_dict[str((dim, ctx))]['back_time'] = back_times
                    output_dict[str((dim, ctx))]['back_mem'] = back_mem
                except torch.cuda.OutOfMemoryError:
                    print(f'OOM error at dim {dim} and seq len {ctx}: backward pass.')
                    output_dict[str((dim, ctx))]['back_time'] = 'OOM'
                    output_dict[str((dim, ctx))]['back_mem'] = 'OOM'
                    skip_larger_back = True

                with open(output_path, 'w') as f:
                    json.dump(output_dict, f)
                torch.cuda.empty_cache()


def cuda_if_available():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    else:
        return 'cpu'
            

def profile_attention(ctx, dim, attn_fn=None):
    device = cuda_if_available()
    q = get_random_inputs(ctx, dim, device=device)
    k = get_random_inputs(ctx, dim, device=device)
    v = get_random_inputs(ctx, dim, device=device)

    attention = scaled_dot_product_attention if attn_fn is None else attn_fn

    if device == 'cuda': torch.cuda.synchronize()
    start_time = timeit.default_timer()

    attention(q, k, v)

    if device == 'cuda': torch.cuda.synchronize()
    elapsed = timeit.default_timer() - start_time
    return elapsed


def profile_attention_backwards(ctx, dim, attn_fn=None):
    device = cuda_if_available()
    q = get_random_inputs(ctx, dim, device=device)
    k = get_random_inputs(ctx, dim, device=device)
    v = get_random_inputs(ctx, dim, device=device)
    attention = scaled_dot_product_attention if attn_fn is None else attn_fn
    out = attention(q, k, v)
    loss = out.sum()

    memory_gb = torch.cuda.memory_allocated() / 1e9 if device == 'cuda' else 0

    if device == 'cuda': torch.cuda.synchronize()
    start_time = timeit.default_timer()

    loss.backward()

    if device == 'cuda': torch.cuda.synchronize()
    elapsed = timeit.default_timer() - start_time
    return elapsed, memory_gb


if __name__ == '__main__':
    main()
