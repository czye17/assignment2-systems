import pdb
import os
import json
import math
import torch
from einops import einsum, rearrange

import triton
import triton.language as tl
from jaxtyping import Bool, Float, Int
from torch import Tensor

from cs336_basics.nn_utils import softmax
from cs336_systems.bench_attention import cuda_if_available

TILE_SIZE = 16

class PyFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        device = q.device
        *batch_dims, n_q, d_k = q.size()
        n_k, d_v = v.size()[-2:]

        num_q_tiles = n_q // TILE_SIZE
        num_k_tiles = n_k // TILE_SIZE
        outputs = torch.zeros((*batch_dims, n_q, d_v), device=device, dtype=q.dtype)
        log_sum_exp = torch.zeros((*batch_dims, n_q, 1), device=device)

        for i in range(num_q_tiles):
            tile_row_maxes = torch.zeros((*batch_dims, TILE_SIZE, 1), device=device) - torch.inf
            tile_row_sum_exp = torch.zeros((*batch_dims, TILE_SIZE, 1), device=device)
            tile_row_sum_exp_v = torch.zeros((*batch_dims, TILE_SIZE, d_v), device=device)
            k_tile_range = min(i+1, num_k_tiles) if is_causal else num_k_tiles
            for j in range(k_tile_range):
                q_tile_start = i * TILE_SIZE
                q_tile_end = min((i+1)*TILE_SIZE, n_q)
                k_tile_start = j * TILE_SIZE
                k_tile_end = min((j+1)*TILE_SIZE, n_k)

                q_tile = q[..., q_tile_start:q_tile_end, :]
                k_tile = k[..., k_tile_start:k_tile_end, :]
                tile_scores = einsum(q_tile, k_tile, '... tq d, ... tk d  -> ... tq tk') / math.sqrt(d_k)
                if is_causal and j == i:
                    mask = torch.tril(torch.ones((*batch_dims, TILE_SIZE, TILE_SIZE), device=q.device, dtype=torch.bool))
                    tile_scores = torch.where(mask, input=tile_scores, other=-torch.inf)
                
                tile_maxes = torch.max(tile_scores, dim=-1, keepdim=True).values
                new_maxes = torch.maximum(tile_row_maxes, tile_maxes)
                # pdb.set_trace()
                
                tile_exp = torch.exp(tile_scores - new_maxes) 
                tile_row_sum_exp = tile_row_sum_exp * torch.exp(tile_row_maxes - new_maxes) + torch.sum(tile_exp, dim=-1, keepdim=True)
                # pdb.set_trace()

                v_tile = v[..., k_tile_start:k_tile_end, :]
                tile_sum_exp_v = einsum(tile_exp, v_tile, '... tq tk, ... tk dv -> ... tq dv')
                tile_row_sum_exp_v = tile_row_sum_exp_v * torch.exp(tile_row_maxes - new_maxes) + tile_sum_exp_v
                # pdb.set_trace()

                tile_row_maxes = new_maxes

            # pdb.set_trace()
            outputs[..., q_tile_start:q_tile_end, :] = tile_row_sum_exp_v / tile_row_sum_exp
            log_sum_exp[..., q_tile_start:q_tile_end, :] = torch.log(tile_row_sum_exp) + tile_row_maxes

        # pdb.set_trace()
        log_sum_exp = rearrange(log_sum_exp, '... s 1 -> ... s')
        ctx.save_for_backward(q, k, v, log_sum_exp, outputs)

        ctx.key_dim = d_k
        ctx.is_causal = is_causal
        return outputs


    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, log_sum_exp, output = ctx.saved_tensors
        return compiled_backwards(q, k, v, log_sum_exp, output, grad_output, ctx.key_dim, is_causal=ctx.is_causal)


def flash_backwards_pytorch(q, k, v, log_sum_exp, output, grad_output, key_dim, is_causal=False):
    precompute_d = torch.sum(output * grad_output, dim=-1, keepdim=True)
    scores = einsum(q, k, '... nq d, ... nk d -> ... nq nk') / math.sqrt(key_dim)
    *batch_dims, n_q, n_k = scores.shape
    if is_causal:
        mask = torch.tril(torch.ones((*batch_dims, n_q, n_k), device=q.device, dtype=torch.bool))
        scores = torch.where(mask, input=scores, other=-torch.inf)
    scaled_scores = torch.exp(scores - rearrange(log_sum_exp, '... nq -> ... nq 1'))
    d_V = einsum(scaled_scores, grad_output, '... nq nk, ... nq d -> ... nk d')
    d_scaled_scores = einsum(grad_output, v, '... nq d, ... nk d -> ... nq nk') 

    d_scores = scaled_scores * (d_scaled_scores - precompute_d)
    d_Q = einsum(d_scores, k, '... nq nk, ... nk d -> ... nq d') / math.sqrt(key_dim)
    d_K = einsum(d_scores, q, '... nq nk, ... nq d -> ... nk d') / math.sqrt(key_dim)
    return d_Q, d_K, d_V, None

compiled_backwards = torch.compile(flash_backwards_pytorch)


class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        input_shape = q.shape
        q = rearrange(q, '... n d -> (...) n d')
        k = rearrange(k, '... n d -> (...) n d')
        v = rearrange(v, '... n d -> (...) n d')

        device = q.device
        BATCH_DIM, N_QUERIES, D = q.shape
        N_KEYS = v.shape[-2]

        assert N_QUERIES % TILE_SIZE == 0, 'TILE_SIZE divides N_QUERIES'
        assert N_KEYS % TILE_SIZE == 0, 'TILE_SIZE divides N_KEYS'

        out = torch.empty((BATCH_DIM, N_QUERIES, D), device=device, dtype=q.dtype)
        log_sum_exp = torch.empty((BATCH_DIM, N_QUERIES), device=device, dtype=torch.float32)

        flash_fwd_kernel[(triton.cdiv(N_QUERIES, TILE_SIZE), BATCH_DIM)](
            q, k, v, out, log_sum_exp,
            q.stride(0), q.stride(1), q.stride(2),
            k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2),
            log_sum_exp.stride(0), log_sum_exp.stride(1),
            N_QUERIES, N_KEYS, math.sqrt(D), D,
            TILE_SIZE, TILE_SIZE, is_causal
        )

        ctx.save_for_backward(q, k, v, log_sum_exp, out)
        ctx.is_causal = is_causal
        ctx.key_dim = D
        return out.view(input_shape)


    @staticmethod
    def backward(ctx, grad_output):
        q, k, v, log_sum_exp, output = ctx.saved_tensors
        return compiled_backwards(q, k, v, log_sum_exp, output, grad_output, ctx.key_dim, ctx.is_causal)


@triton.jit
def flash_fwd_kernel(Q_ptr, K_ptr, V_ptr, O_ptr, L_ptr,
                     stride_qb, stride_qq, stride_qd,
                     stride_kb, stride_kk, stride_kd,
                     stride_vb, stride_vk, stride_vd,
                     stride_ob, stride_oq, stride_od,
                     stride_lb, stride_lq,
                     N_QUERIES, N_KEYS, scale, D: tl.constexpr,
                     Q_TILE_SIZE: tl.constexpr, K_TILE_SIZE: tl.constexpr,
                     is_causal: tl.constexpr):
        
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )

    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )

    tile_row_maxes = tl.full((Q_TILE_SIZE,), float("-inf"), dtype=tl.float32)
    tile_row_sum_exp = tl.full((Q_TILE_SIZE,), 0, dtype=tl.float32)
    tile_row_sum_exp_v = tl.full((Q_TILE_SIZE, D), 0, dtype=tl.float32)

    q_tile = tl.load(Q_block_ptr)
    if is_causal:
        q_indices = tl.arange(0, Q_TILE_SIZE) + query_tile_index * Q_TILE_SIZE
        k_indices = tl.arange(0, K_TILE_SIZE)

    for i in range(tl.cdiv(N_KEYS, K_TILE_SIZE)):
        
        k_tile = tl.load(K_block_ptr)
        tile_scores = tl.dot(q_tile, tl.trans(k_tile)) / scale
        if is_causal:
            # mask OUT if q < k (equivalently q - k < 0)
            tile_mask = tl.minimum(q_indices[:,None] - k_indices[None,:], 0)
            tile_scores = tile_scores + tile_mask * 1e6
        tile_maxes = tl.max(tile_scores, axis=1)
        new_maxes = tl.maximum(tile_row_maxes, tile_maxes)

        tile_exp = tl.exp(tile_scores - new_maxes[:,None])
        tile_row_sum_exp = tile_row_sum_exp * tl.exp(tile_row_maxes - new_maxes) 
        tile_row_sum_exp = tile_row_sum_exp + tl.sum(tile_exp, axis=1)

        v_tile = tl.load(V_block_ptr)
        tile_row_sum_exp_v = tile_row_sum_exp_v * (tl.exp(tile_row_maxes - new_maxes)[:,None]) 
        tile_row_sum_exp_v = tl.dot(tile_exp.to(v_tile.dtype), v_tile, acc=tile_row_sum_exp_v)

        tile_row_maxes = new_maxes
        if is_causal: k_indices = k_indices + K_TILE_SIZE

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    output = (tile_row_sum_exp_v / tile_row_sum_exp[:,None]).to(q_tile.dtype)
    tl.store(O_block_ptr, output)

    log_sum_exp = tl.log(tile_row_sum_exp) + tile_row_maxes
    tl.store(L_block_ptr, log_sum_exp)


@triton.jit
def flash_bck_kernel():
    pass


def scaled_dot_product_attention(
    Q: Float[Tensor, " ... queries d_k"],
    K: Float[Tensor, " ... keys    d_k"],
    V: Float[Tensor, " ... keys    d_v"],
    is_causal: Bool = False
) -> Float[Tensor, " ... queries d_v"]:
    d_k = K.shape[-1]
    *batch_dims, n_q, n_k = Q.shape
    attention_scores = einsum(Q, K, "... query d_k, ... key d_k -> ... query key") / math.sqrt(d_k)

    if is_causal:
        mask = mask = torch.tril(torch.ones((*batch_dims, n_q, n_k), device=Q.device, dtype=torch.bool))
        attention_scores = torch.where(mask, attention_scores, float("-inf"))

    attention_weights = softmax(attention_scores, dim=-1)  # Softmax over the key dimension

    return einsum(attention_weights, V, "... query key, ... key d_v ->  ... query d_v")


def get_random_inputs(context_length, model_dim, batch_size=8, device=None, dtype=None, requires_grad=True):
    device = cuda_if_available() if device is None else device
    return torch.randn((batch_size, context_length, model_dim), device=device, dtype=None, requires_grad=requires_grad)


def main():
    device = cuda_if_available()
    output_path = '/czye/cs336/ass2/flash/triton_fwd_flash_bench.json'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    output_dict = {}
    for s in range(7, 17):
        seq_len = 2 ** s
        for d in range(4, 8):
            embed_dim = 2 ** d
            for dtype in [torch.bfloat16, torch.float32]:
                fwd_time, fwd_pytorch_time, fwd_triton_time = profile_forward(seq_len, embed_dim, dtype, device)
                bck, bck_pytorch, bck_triton, full, full_pytorch, full_triton = profile_backward(seq_len, embed_dim, dtype, device)

                output_dict = {
                    'fwd_naive_time': fwd_time,
                    'fwd_pytorch_time': fwd_pytorch_time, 
                    'fwd_triton_time': fwd_triton_time,
                    'bck_naive_time': bck,
                    'bck_pytorch_time': bck_pytorch,
                    'bck_triton_time': bck_triton,
                    'full_naive_time': full,
                    'full_pytorch_time': full_pytorch,
                    'full_triton_time': full_triton,
                }

                with open(output_path, 'w') as f:
                    json.dump(output_dict, f)


def profile_forward(seq_len, embed_dim, dtype, device):
    q = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype, requires_grad=False)
    k = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype, requires_grad=False)
    v = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype, requires_grad=False)

    try:
        attn_fwd = lambda: scaled_dot_product_attention(q, k, v, is_causal=True)
        fwd_time = triton.testing.do_bench(attn_fwd)
    except torch.cuda.OutOfMemoryError:
        fwd_time = None

    torch._dynamo.reset()
    try:
        pytorch_attn = torch.compile(scaled_dot_product_attention, dynamic=False)
        pytorch_attn_fwd = lambda: pytorch_attn(q, k, v, is_causal=True)
        fwd_pytorch_time = triton.testing.do_bench(pytorch_attn_fwd)
    except torch.cuda.OutOfMemoryError:
        fwd_pytorch_time = None

    try: 
        triton_attn_fwd = lambda: TritonFlashAttention.apply(q, k, v, is_causal=True)
        fwd_triton_time = triton.testing.do_bench(triton_attn_fwd)
    except torch.cuda.OutOfMemoryError:
        fwd_triton_time = None

    return fwd_time, fwd_pytorch_time, fwd_triton_time


def profile_backward(seq_len, embed_dim, dtype, device):
    q = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype)
    k = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype)
    v = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype)

    grad_output = get_random_inputs(seq_len, embed_dim, device=device, dtype=dtype)

    try:
        attn_out = scaled_dot_product_attention(q, k, v, is_causal=True)
        loss = attn_out.sum()
        attn_bck = lambda: loss.backward()
        bck_time = triton.testing.do_bench(attn_bck)
    except torch.cuda.OutOfMemoryError:
        bck_time = None

    try:
        def attn_full():
            out = scaled_dot_product_attention(q, k, v, is_causal=True)
            loss = out.sum()
            loss.backward()
        full_time = triton.testing.do_bench(attn_full)
    except torch.cuda.OutOfMemoryError:
        full_time = None

    torch._dynamo.reset()
    pytorch_attn = torch.compile(scaled_dot_product_attention, dynamic=False)
    try:
        pytorch_out = pytorch_attn(q, k, v, is_causal=True)
        loss = pytorch_out.sum()
        pytorch_attn_bck = lambda: loss.backward()
        bck_pytorch_time = triton.testing.do_bench(pytorch_attn_bck)
    except torch.cuda.OutOfMemoryError:
        bck_pytorch_time = None

    try:
        def pytorch_full():
            out = pytorch_attn(q, k, v, is_causal=True)
            loss = out.sum()
            loss.backward()
        full_pytorch_time = triton.testing.do_bench(pytorch_full)
    except torch.cuda.OutOfMemoryError:
        full_pytorch_time = None
    
    try: 
        triton_output = TritonFlashAttention.apply(q, k, v, is_causal=True)
        triton_attn_bck = lambda: triton_output.backward(grad_output)
        bck_triton_time = triton.testing.do_bench(triton_attn_bck)
    except torch.cuda.OutOfMemoryError:
        bck_triton_time

    try: 
        def triton_full():
            output = TritonFlashAttention.apply(q, k, v, is_causal=True)
            output.backward(grad_output)
        full_triton_time = triton.testing.do_bench(triton_full)
    except torch.cuda.OutOfMemoryError:
        full_triton_time = None

    return bck_time, bck_pytorch_time, bck_triton_time, full_time, full_pytorch_time, full_triton_time


if __name__ == '__main__':
    main()