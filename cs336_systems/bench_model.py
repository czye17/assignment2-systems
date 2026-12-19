import numpy as np
import torch
import json
import os
import math
import argparse

import timeit
import torch.cuda.nvtx as nvtx

from torch import Tensor
import torch.nn as nn
from einops import einsum, rearrange
from jaxtyping import Bool, Float, Int

import cs336_basics
from cs336_basics.model import BasicsTransformerLM, RotaryEmbedding, CausalMultiHeadSelfAttention, SwiGLU, RMSNorm
from cs336_basics.optimizer import AdamW
from cs336_basics.data import get_batch
from cs336_basics.nn_utils import cross_entropy, softmax


def annotated_scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    mask: Bool[Tensor, " ... queries keys"] | None = None,
) -> Float[Tensor, " ... queries d_v"]:
    """Scaled dot-product attention.

    This function implements Eq. 1 of the Transformer paper.

    Args:
        Q: Tensor of queries, may have any number of leading dimensions.
        K: Tensor of keys, sharing leading dimensions with Q.
        V: Tensor of values, sharding leading dimensions with Q and K.
        mask: An (optional) mask of shape (..., seq_len, seq_len).
            Attention scores for positions with a mask value of `False` should
            be masked out, i.e., not affect the softmaxed attention probabilities.

    Returns:
        torch.FloatTensor of shape (..., seq_len, value_dimension)
        with the output of running your scaled dot product attention
        implementation with the provided key, query, and value tensors.
    """
    d_k = K.shape[-1]

    with nvtx.range('attention score matmul'):
        attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") 

    with nvtx.range('attention norm and masking'):
        attention_scores = attention_scores / math.sqrt(d_k)
        if mask is not None:
            attention_scores = torch.where(mask, attention_scores, float("-inf"))

    with nvtx.range('attention softmax'):
        attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension

    with nvtx.range('attention output matmul'):
        output = einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")

    return output


class AnnotatedTransformerBlock(nn.Module):
    """A single Transformer layer.

    This implements a single layer of the Transformer, as described in section 3.1
    of the paper.

    Args:
        d_model: int
            The dimensionality of the model embeddings and sublayer outputs.
        num_heads: int
            Number of heads to use in multi-headed attention. `d_model` must be
            evenly divisible by `num_heads`.
        d_ff: int
            Dimensionality of the feed-forward inner layer (section 3.3).

    Returns:
        FloatTensor of shape `(batch_size, sequence_length, d_model)`.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        positional_encoder: RotaryEmbedding | None,
    ):
        super().__init__()
        self.attn = CausalMultiHeadSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            positional_encoder=positional_encoder,
        )
        self.ffn = SwiGLU(d_model=d_model, d_ff=d_ff)
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: FloatTensor of shape `(batch_size, sequence_length, d_model)`.
                The input to process with the Transformer block.

        Returns:
            FloatTensor of shape `(batch_size, sequence_length, d_model)`.
        """
        # NOTE: this is a pre-norm Transformer, and differs from the original
        # description in the paper.
        # Apply the multi-head self-attention sublayer
        with nvtx.range('transformer block forward pass'):
            x_attn = self.attn(self.ln1(x))
            attn_sublayer_output = x + x_attn

            # Apply the feed-forward sublayer
            x_ffn = self.ffn(self.ln2(attn_sublayer_output))
            ffn_sublayer_output = attn_sublayer_output + x_ffn
        return ffn_sublayer_output


MODEL_PARAM_DICT = {
    'tiny': {
        'd_model': 32,
        'd_ff': 32,
        'num_layers': 4,
        'num_heads': 4
    },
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
    parser.add_argument('--model', type=str, choices=['tiny', 'small' ,'medium', 'large', 'xl', '10b'], default='small', help='model size')
    parser.add_argument('--ctxt', type=int, default=512, help='context length')
    parser.add_argument('--vocab', type=int, default=10000, help='vocab size')
    parser.add_argument('--batch', type=int, default=4, help='batch size')

    parser.add_argument('--benchmark', type=str, choices=['forward', 'back', 'optim'], default='forward', help='benchmark setup')
    parser.add_argument('--precision', type=str, choices=['none', 'bf16', 'fp16'], default='none', help='use mixed precision')
    parser.add_argument('--memory', action='store_true', help='profile memory')
    parser.add_argument('--checkpoint', type=int, help='number of checkpoints')
    parser.add_argument('--compile', action='store_true', help='compile')
    parser.add_argument('--warmup' ,type=int, default=5, help='warmup')
    parser.add_argument('--bench_iter', type=int, default=10, help='benchmark iter')
    parser.add_argument('--dump', type=str, help='dump path', required=True)

    args = parser.parse_args()
    device = cuda_if_available()
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    if not args.compile:
        cs336_basics.model.scaled_dot_product_attention = annotated_scaled_dot_product_attention
        cs336_basics.model.TransformerBlock = AnnotatedTransformerBlock


    model, optim = get_model_optim(args)
    
    dataset = generate_random_data(args)

    batch_size = args.batch
    context_length = args.ctxt
    x, y = get_batch(dataset, batch_size, context_length, device=cuda_if_available())

    warmup = args.warmup
    iters = args.bench_iter
    benchmark = args.benchmark
    mixed_precision, mixed_dtype = get_precision(args.precision)
    checkpoint = args.checkpoint

    for _ in range(warmup):
        if mixed_precision:
            with torch.autocast(device_type='cuda', dtype=mixed_dtype):
                run_profile(model, optim, x, y, benchmark, device=device, checkpoint=checkpoint)
        else:
            run_profile(model, optim, x, y, benchmark, device=device, checkpoint=checkpoint)

    if device == 'cuda': torch.cuda.synchronize()

    if args.memory: 
        torch.cuda.memory._record_memory_history(max_entries=1000000, stacks='python')

    with nvtx.range('measure'):
        times = []
        for _ in range(iters):
            if mixed_precision:
                with torch.autocast(device_type='cuda', dtype=mixed_dtype):
                    times.append(run_profile(model, optim, x, y, benchmark, device=device, checkpoint=checkpoint))
            else:
                times.append(run_profile(model, optim, x, y, benchmark, device=device, checkpoint=checkpoint))

    if args.memory:
        mem_snapshot_path = f'{args.dump.split('.')[0]}_mem_snap.pickle'
        torch.cuda.memory._dump_snapshot(mem_snapshot_path)
        torch.cuda.memory._record_memory_history(enabled=None)

    dump_path = args.dump
    memory_gb = torch.cuda.max_memory_allocated() / 1e9 if device == 'cuda' else 0
    os.makedirs(os.path.dirname(dump_path), exist_ok=True)
    with open(dump_path, 'w') as f:
        json.dump({'times': times, 'mem': memory_gb}, f)

    return times


@nvtx.range("profile model")
def run_profile(model, optim, x, y, benchmark, device=None, checkpoint=None):
    if device == 'cuda': torch.cuda.synchronize()
    start_time = timeit.default_timer()

    if benchmark == 'forward':
        with nvtx.range('forward pass in eval'):
            model.eval()
            with torch.no_grad():
                out = model(x, checkpoint)
            if device == 'cuda': torch.cuda.synchronize()
    if benchmark == 'back':
        with nvtx.range('forward pass with gradient'):
            model.train()
            optim.zero_grad()
            out = model(x, checkpoint)
            if device == 'cuda': torch.cuda.synchronize()

        with nvtx.range('backward pass'):
            loss = cross_entropy(out, y)
            loss.backward()
            if device == 'cuda': torch.cuda.synchronize()
    if benchmark == 'optim':
        with nvtx.range('forward pass in training'):
            model.train()
            optim.zero_grad()
            out = model(x, checkpoint)
            if device == 'cuda': torch.cuda.synchronize()

        with nvtx.range('backward pass in training'):
            loss = cross_entropy(out, y)
            loss.backward()
            if device == 'cuda': torch.cuda.synchronize()

        with nvtx.range('optimizer step in training'):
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
    if args.compile:
        model = torch.compile(model)

    device = cuda_if_available()
    model.to(device)

    optim = AdamW(params=model.parameters())
    return model, optim


def get_precision(precision_str):
    if precision_str == 'none':
        return False, None
    str_to_type = {
        'bf16': torch.bfloat16,
        'fp16': torch.float16
    }
    return True, str_to_type[precision_str]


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

# uv run python -m cs336_systems.bench_model --model tiny --benchmark forward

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

# kubectl cp czye-336:/czye/cs336/ass2/e2ebench outputs/e2e/

# kubectl cp czye-336:/czye/cs336/ass2/nsys outputs/nsys/
