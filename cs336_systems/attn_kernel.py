import pdb
import math
import torch
from einops import einsum, rearrange


TILE_SIZE = 16

# TODO: implement PyTorch FlashAttention

# rescaled_input = x - torch.max(x, dim=dim, keepdim=True)[0]
# exponentiated_rescaled_input = torch.exp(rescaled_input)
# return exponentiated_rescaled_input / torch.sum(exponentiated_rescaled_input, dim=dim, keepdim=True)

class PyFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, is_causal=False):
        device = q.device
        *batch_dims, n_q, d_k = q.size()
        n_k, d_v = v.size()[-2:]

        num_q_tiles = n_q // TILE_SIZE
        num_k_tiles = n_k // TILE_SIZE
        outputs = torch.zeros((*batch_dims, n_q, d_v), device=device)
        log_sum_exp = torch.zeros((*batch_dims, n_q, 1), device=device)

        for i in range(num_q_tiles):
            tile_row_maxes = torch.zeros((*batch_dims, TILE_SIZE, 1), device=device) - torch.inf
            tile_row_sum_exp = torch.zeros((*batch_dims, TILE_SIZE, 1), device=device)
            tile_row_sum_exp_v = torch.zeros((*batch_dims, TILE_SIZE, d_v), device=device)
            for j in range(num_k_tiles):
                q_tile_start = i * TILE_SIZE
                q_tile_end = min((i+1)*TILE_SIZE, n_q)
                k_tile_start = j * TILE_SIZE
                k_tile_end = min((j+1)*TILE_SIZE, n_k)

                q_tile = q[..., q_tile_start:q_tile_end, :]
                k_tile = k[..., k_tile_start:k_tile_end, :]
                v_tile = v[..., k_tile_start:k_tile_end, :]
                # pdb.set_trace()

                tile_scores = einsum(q_tile, k_tile, '... tq d, ... tk d  -> ... tq tk') / math.sqrt(d_k)
                tile_maxes = torch.max(tile_scores, dim=-1, keepdim=True).values
                new_maxes = torch.maximum(tile_row_maxes, tile_maxes)
                # pdb.set_trace()
                
                tile_exp = torch.exp(tile_scores - new_maxes) 
                tile_row_sum_exp = tile_row_sum_exp * torch.exp(tile_row_maxes - new_maxes) + torch.sum(tile_exp, dim=-1, keepdim=True)
                # pdb.set_trace()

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
        return outputs


    @staticmethod
    def backward():
        raise NotImplementedError
