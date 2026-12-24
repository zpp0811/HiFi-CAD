from .layers.transformer import *
from .layers.improved_transformer import *
from .layers.positional_encoding import *
from .model_utils import _make_seq_first, _make_batch_first, \
    _get_padding_mask_svg, _get_key_padding_mask_svg

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# --- Optimized SVGEmbedding (keeps your improvements) ---
class SVGEmbedding(nn.Module):
    def __init__(self, cfg, seq_len, fourier_dims=16):
        super().__init__()
        self.cfg = cfg
        self.fourier_dims = fourier_dims
        self.svg_n_args = cfg.svg_n_args

        # --- view & command embeddings ---
        if cfg.input_option in ("3x", "4x"):
            self.view_embed = nn.Embedding(4, 16)
            cmd_dim = 32
        else:
            self.view_embed = nn.Embedding(1, 16)
            cmd_dim = 32

        self.command_embed = nn.Embedding(cfg.svg_n_commands, cmd_dim)

        # --- Fourier frequencies initialization (log-spaced) ---
        with torch.no_grad():
            init_freqs = torch.logspace(start=0.0, end=4.0, steps=fourier_dims, base=2.0)
            raw_init = torch.log(torch.exp(init_freqs) - 1.0 + 1e-6)
        self.raw_freqs = nn.Parameter(raw_init.view(1, 1, 1, -1))
        self.freq_scale = nn.Parameter(torch.tensor(1.0))

        # --- Fourier -> MLP ---
        in_dim = fourier_dims * 2 * cfg.svg_n_args
        self.fourier_norm = nn.LayerNorm(in_dim)

        self.args_mlp = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, 128),
        )

        total_input = 16 + cmd_dim + 128
        self.mlp = nn.Linear(total_input, cfg.d_model)

        self.pos_encoding = PositionalEncodingLUT(cfg.d_model, max_len=seq_len + 2)

    @property
    def freqs(self):
        return torch.nn.functional.softplus(self.raw_freqs) * self.freq_scale

    def encode_fourier(self, x):
        device = x.device
        valid_mask = (x >= 0).unsqueeze(-1)
        x_norm = torch.clamp(x, min=0).float() / 255.0
        x_in = x_norm.unsqueeze(-1)

        v = x_in * self.freqs.to(device)

        sin = torch.sin(2 * math.pi * v)
        cos = torch.cos(2 * math.pi * v)
        feat = torch.cat([sin, cos], dim=-1)

        feat = feat * valid_mask.to(feat.dtype)

        return feat

    def forward(self, view, command, args):
        S, N = command.shape

        cmd_emb = self.command_embed(command.long())

        # view embedding: if single embedding, use zeros; otherwise we expect token-level
        # view inputs may be token-level or view-level; safe approach: if values are small
        # (0..V-1) we use them, else fallback to zeros.
        if self.view_embed.num_embeddings == 1:
            view_idx = torch.zeros_like(command, dtype=torch.long, device=command.device)
            view_emb = self.view_embed(view_idx)
        else:
            # if `view` already encodes view indices at token level, use it; otherwise
            # caller can provide view indices after reshape.
            view_emb = self.view_embed(view.long())

        fourier_feat = self.encode_fourier(args)  # (S,N,A,2K)
        fourier_feat = fourier_feat.view(S, N, -1)
        fourier_feat = self.fourier_norm(fourier_feat)
        args_emb = self.args_mlp(fourier_feat)

        src = torch.cat([view_emb, cmd_emb, args_emb], dim=-1)
        src = self.mlp(src)
        src = self.pos_encoding(src)
        return src


class ConstEmbedding(nn.Module):
    """learned constant embedding"""

    def __init__(self, cfg):
        super().__init__()

        self.d_model = cfg.d_model
        self.PE = PositionalEncodingLUT(cfg.d_model, max_len=cfg.cad_max_total_len)
        self.seq_len = cfg.cad_max_total_len

    def forward(self, z):
        N = z.size(1)
        src = self.PE(z.new_zeros(self.seq_len, N, self.d_model))
        return src


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.view_num = int(cfg.input_option[0])   # 1 / 3 / 4
        self.seq_len_per_view = cfg.svg_max_total_len

        # ===== Shared SVG embedding (NO positional encoding here) =====
        self.embedding = SVGEmbedding(cfg, self.seq_len_per_view)

        # ===== Intra-view Transformer Encoder =====
        encoder_layer = TransformerEncoderLayerImproved(
            cfg.d_model,
            cfg.n_heads,
            cfg.dim_feedforward,
            cfg.dropout
        )
        self.intra_encoder = TransformerEncoder(
            encoder_layer,
            cfg.n_layers,
            LayerNorm(cfg.d_model)
        )

        # ===== Attention pooling query =====
        self.pool_query = nn.Parameter(torch.randn(1, cfg.d_model))

        # ===== Multi-view fusion =====
        if self.view_num > 1:
            self.view_tokens = nn.Embedding(self.view_num, cfg.d_model)
            self.cls_token = nn.Parameter(torch.randn(1, 1, cfg.d_model))

            fusion_layers = getattr(cfg, "fusion_layers", 3)
            fusion_layer = TransformerEncoderLayerImproved(
                cfg.d_model,
                cfg.n_heads,
                cfg.dim_feedforward,
                cfg.dropout
            )
            self.fusion = TransformerEncoder(
                fusion_layer,
                fusion_layers,
                LayerNorm(cfg.d_model)
            )

    # =============================
    # 🔹 Attention Pooling
    # =============================
    def _attn_pool(self, memory, key_padding_mask):
        """
        memory: (S, N, D)
        key_padding_mask: (N, S) where True indicates padding
        """
        S, N, D = memory.shape

        query = self.pool_query.unsqueeze(1).expand(-1, N, -1)  # (1, N, D)

        attn_scores = torch.einsum(
            "bnd,snd->bns", query, memory
        ) / math.sqrt(D)

        attn_scores = attn_scores.masked_fill(
            key_padding_mask.unsqueeze(0),
            float("-inf")
        )

        attn = F.softmax(attn_scores, dim=-1)
        pooled = torch.einsum("bns,snd->bnd", attn, memory).squeeze(0)

        return pooled  # (N, D)

    # =============================
    # 🔹 Forward
    # =============================
    def forward(self, view, command, args):
        """
        view    : (S_total, N, ...)
        command : (S_total, N)
        args    : (S_total, N, ...)
        """
        S_total, N = command.shape

        # ========== Single-view ==========
        if self.view_num == 1:
            key_padding_mask = _get_key_padding_mask_svg(command, seq_dim=0)  # (N, S)

            # embedding NO positional encoding
            src = self.embedding(view, command, args)  # (S, N, D)

            memory = self.intra_encoder(
                src,
                src_key_padding_mask=key_padding_mask
            )

            pooled = self._attn_pool(memory, key_padding_mask)
            return pooled.unsqueeze(0)  # (1, N, D)

        # ========== Multi-view ==========
        else:
            V = self.view_num
            S = self.seq_len_per_view

            expected_S_total = V * S
            if S_total != expected_S_total:
                raise ValueError(
                    f"Expected S_total={expected_S_total}, got {S_total}"
                )

            # reshape into views
            view = view.view(V, S, N, -1)
            command = command.view(V, S, N)
            args = args.view(V, S, N, -1)

            view_tokens = []

            for i in range(V):
                view_idx = torch.full(
                    (S, N),
                    i,
                    dtype=torch.long,
                    device=command.device
                )

                key_padding_mask = _get_key_padding_mask_svg(
                    command[i], seq_dim=0
                )

                src = self.embedding(
                    view_idx,
                    command[i],
                    args[i]
                )  # (S, N, D)

                memory = self.intra_encoder(
                    src,
                    src_key_padding_mask=key_padding_mask
                )

                pooled = self._attn_pool(memory, key_padding_mask)
                view_tokens.append(pooled)

            # (N, V, D)
            view_tokens = torch.stack(view_tokens, dim=1)

            # add learned view embeddings (NOT positional)
            view_tokens = view_tokens + self.view_tokens.weight.unsqueeze(0)

            # CLS token
            cls = self.cls_token.expand(-1, N, -1)  # (1, N, D)

            fusion_input = torch.cat(
                [cls, view_tokens.transpose(0, 1)],
                dim=0
            )  # (1+V, N, D)

            fused = self.fusion(fusion_input)
            return fused[0:1]  # CLS output (1, N, D)


class CommandFCN(nn.Module):
    def __init__(self, d_model, n_commands):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, n_commands)
        )

    def forward(self, out):
        command_logits = self.mlp(out)
        return command_logits


class ArgsFCN(nn.Module):
    def __init__(self, d_model, n_args, args_dim):
        super().__init__()
        self.n_args = n_args
        self.args_dim = args_dim

        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        self.cls_head = nn.Linear(d_model, n_args * args_dim)
        self.var_head = nn.Linear(d_model, n_args)

    def forward(self, out):
        """
        out: (S, N, D)
        """
        S, N, _ = out.shape
        h = self.shared(out)

        logits = self.cls_head(h).view(S, N, self.n_args, self.args_dim)
        log_var = torch.clamp(self.var_head(h), -5.0, 5.0)

        return logits, log_var


class CommandDecoder(nn.Module):
    def __init__(self, cfg):
        super(CommandDecoder, self).__init__()

        self.embedding = ConstEmbedding(cfg)

        decoder_layer = TransformerDecoderLayerGlobalImproved(cfg.d_model, cfg.dim_z, cfg.n_heads, cfg.dim_feedforward,
                                                              cfg.dropout)
        decoder_norm = LayerNorm(cfg.d_model)
        self.decoder = TransformerDecoder(decoder_layer, cfg.n_layers_decode, decoder_norm)

        self.fcn = CommandFCN(cfg.d_model, cfg.cad_n_commands)

    def forward(self, z):
        src = self.embedding(z)
        out = self.decoder(src, z, tgt_mask=None, tgt_key_padding_mask=None)

        command_logits = self.fcn(out)

        return command_logits, out


# --- ArgsDecoder (keeps your FiLM + zero-init trick) ---
class ArgsDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.embedding = ConstEmbedding(cfg)

        decoder_layer = TransformerDecoderLayerGlobalImproved(
            cfg.d_model, cfg.dim_z, cfg.n_heads,
            cfg.dim_feedforward, cfg.dropout
        )
        self.decoder = TransformerDecoder(
            decoder_layer,
            cfg.n_layers_decode,
            LayerNorm(cfg.d_model)
        )

        args_dim = cfg.args_dim + 1
        self.fcn = ArgsFCN(cfg.d_model, cfg.cad_n_args, args_dim)

        # FiLM 保持不变
        self.film = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model * 2),
            nn.GELU(),
            nn.Linear(cfg.d_model * 2, cfg.d_model * 2),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

    def forward(self, z, guidance):
        src = self.embedding(z)
        out = self.decoder(src, z)

        # FiLM
        film_params = self.film(guidance)
        scale, shift = film_params.chunk(2, dim=-1)
        scale = 0.5 * torch.tanh(scale)
        shift = F.layer_norm(shift, shift.shape[-1:])
        out = out * (1 + scale) + shift

        logits, log_var = self.fcn(out)
        return logits, log_var



class Bottleneck(nn.Module):
    def __init__(self, cfg):
        super(Bottleneck, self).__init__()

        self.bottleneck = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model // 2),
                                        nn.GELU(),
                                        nn.Linear(cfg.d_model // 2, cfg.d_model))

    def forward(self, z):
        return z + self.bottleneck(z)


class SVG2CADTransformer(nn.Module):
    def __init__(self, cfg):
        super(SVG2CADTransformer, self).__init__()

        self.args_dim = cfg.args_dim + 1

        self.encoder = Encoder(cfg)

        self.bottleneck = Bottleneck(cfg)

        self.command_decoder = CommandDecoder(cfg)
        self.args_decoder = ArgsDecoder(cfg)

    def forward(self, views_enc, commands_enc, args_enc):
        views_enc_, commands_enc_, args_enc_ = _make_seq_first(views_enc, commands_enc,
                                                               args_enc)

        z = self.encoder(views_enc_, commands_enc_, args_enc_)
        z = self.bottleneck(z)

        command_logits, guidance = self.command_decoder(z)
        command_logits = _make_batch_first(command_logits)

        args_logits, args_log_var = self.args_decoder(z, guidance)
        args_logits = _make_batch_first(args_logits)
        args_log_var = _make_batch_first(args_log_var)

        res = {
            "command_logits": command_logits,
            "args_logits": args_logits,
            "args_log_var": args_log_var,
        }
        return res