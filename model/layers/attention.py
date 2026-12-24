import torch
from torch import Tensor
from torch.nn import Linear
from torch.nn.init import xavier_uniform_, constant_, xavier_normal_
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module

from .functional import multi_head_attention_forward


def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(x, sin, cos):
    return (x * cos) + (rotate_half(x) * sin)


class MultiheadAttention(Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.,
        bias=True,
        add_bias_kv=False,
        add_zero_attn=False,
        kdim=None,
        vdim=None,
        use_rope=False,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.use_rope = use_rope

        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self._qkv_same_embed_dim = (
            self.kdim == embed_dim and self.vdim == embed_dim
        )

        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim

        if use_rope:
            assert self.head_dim % 2 == 0, "RoPE requires even head_dim"

            inv_freq = 1.0 / (
                10000 ** (
                    torch.arange(0, self.head_dim, 2).float()
                    / self.head_dim
                )
            )
            self.register_buffer("inv_freq", inv_freq)

        if not self._qkv_same_embed_dim:
            self.q_proj_weight = Parameter(torch.Tensor(embed_dim, embed_dim))
            self.k_proj_weight = Parameter(torch.Tensor(embed_dim, self.kdim))
            self.v_proj_weight = Parameter(torch.Tensor(embed_dim, self.vdim))
            self.register_parameter('in_proj_weight', None)
        else:
            self.in_proj_weight = Parameter(
                torch.empty(3 * embed_dim, embed_dim)
            )
            self.register_parameter('q_proj_weight', None)
            self.register_parameter('k_proj_weight', None)
            self.register_parameter('v_proj_weight', None)

        if bias:
            self.in_proj_bias = Parameter(torch.empty(3 * embed_dim))
        else:
            self.register_parameter('in_proj_bias', None)

        self.out_proj = Linear(embed_dim, embed_dim, bias=bias)

        if add_bias_kv:
            self.bias_k = Parameter(torch.empty(1, 1, embed_dim))
            self.bias_v = Parameter(torch.empty(1, 1, embed_dim))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn
        self._reset_parameters()

    def _reset_parameters(self):
        if self._qkv_same_embed_dim:
            xavier_uniform_(self.in_proj_weight)
        else:
            xavier_uniform_(self.q_proj_weight)
            xavier_uniform_(self.k_proj_weight)
            xavier_uniform_(self.v_proj_weight)

        if self.in_proj_bias is not None:
            constant_(self.in_proj_bias, 0.)
            constant_(self.out_proj.bias, 0.)
        if self.bias_k is not None:
            xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            xavier_normal_(self.bias_v)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_padding_mask=None,
        need_weights=True,
        attn_mask=None
    ):

        if not self.use_rope:
            return multi_head_attention_forward(
                query, key, value,
                self.embed_dim, self.num_heads,
                self.in_proj_weight, self.in_proj_bias,
                self.bias_k, self.bias_v, self.add_zero_attn,
                self.dropout, self.out_proj.weight, self.out_proj.bias,
                training=self.training,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                use_separate_proj_weight=not self._qkv_same_embed_dim,
                q_proj_weight=self.q_proj_weight if not self._qkv_same_embed_dim else None,
                k_proj_weight=self.k_proj_weight if not self._qkv_same_embed_dim else None,
                v_proj_weight=self.v_proj_weight if not self._qkv_same_embed_dim else None,
            )


        assert query is key and key is value, \
            "RoPE only supports self-attention"

        S, N, _ = query.shape

        qkv = torch._C._nn.linear(
            query, self.in_proj_weight, self.in_proj_bias
        )
        q, k, v = qkv.chunk(3, dim=-1)

        q = q.view(S, N, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        k = k.view(S, N, self.num_heads, self.head_dim).permute(1, 2, 0, 3)
        v = v.view(S, N, self.num_heads, self.head_dim).permute(1, 2, 0, 3)


        pos = torch.arange(S, device=query.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)  # (S, D/2)

        sin = freqs.sin()
        cos = freqs.cos()

        sin = torch.repeat_interleave(sin, repeats=2, dim=-1)
        cos = torch.repeat_interleave(cos, repeats=2, dim=-1)

        # broadcast to (1, 1, S, D)
        sin = sin[None, None, :, :]
        cos = cos[None, None, :, :]

        q = apply_rope(q, sin, cos)
        k = apply_rope(k, sin, cos)

        attn_scores = torch.matmul(
            q, k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        if attn_mask is not None:
            attn_scores += attn_mask

        if key_padding_mask is not None:
            attn_scores = attn_scores.masked_fill(
                key_padding_mask[:, None, None, :],
                float("-inf")
            )

        attn_weights = torch.softmax(attn_scores, dim=-1)
        attn_weights = torch.dropout(
            attn_weights, self.dropout, self.training
        )

        attn_output = torch.matmul(attn_weights, v)

        attn_output = attn_output.permute(2, 0, 1, 3).contiguous()
        attn_output = attn_output.view(S, N, self.embed_dim)

        attn_output = self.out_proj(attn_output)

        if need_weights:
            attn_weights = attn_weights.mean(dim=1)  # (N, S, S)
            return attn_output, attn_weights
        else:
            return attn_output, None