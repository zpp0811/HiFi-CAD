import torch
import torch.nn as nn
import torch.nn.functional as F
from model.model_utils import _get_padding_mask_cad, _get_visibility_mask
from config.macro import CAD_CMD_ARGS_MASK


class NewCADLoss(nn.Module):
    def __init__(self, cfg):
        super().__init__()

        self.n_commands = cfg.cad_n_commands
        self.weights = cfg.loss_weights
        self.label_smoothing = getattr(cfg, "label_smoothing", 0.05)

        # 不确定性正则
        self.var_reg_weight = getattr(cfg, "var_reg_weight", 1e-3)

        # ⭐ Dynamic alpha 参数（核心）
        self.alpha_base = getattr(cfg, "gumbel_alpha", 2.0)
        self.alpha_min = getattr(cfg, "gumbel_alpha_min", 0.9)

        self.register_buffer(
            "cmd_args_mask",
            torch.tensor(CAD_CMD_ARGS_MASK, dtype=torch.bool)
        )

    def forward(self, outputs, cad_data):

        tgt_commands = cad_data["command"].cuda()
        tgt_args = cad_data["args"].cuda()

        visibility_mask = _get_visibility_mask(tgt_commands, seq_dim=-1)
        padding_mask = (
            _get_padding_mask_cad(tgt_commands, seq_dim=-1, extended=True)
            * visibility_mask.unsqueeze(-1)
        )  # (B,S)


        command_logits = outputs["command_logits"]
        args_logits = outputs["args_logits"]
        args_log_var = outputs["args_log_var"]

        loss_cmd = F.cross_entropy(
            command_logits[padding_mask.bool()].reshape(-1, self.n_commands),
            tgt_commands[padding_mask.bool()].reshape(-1),
            label_smoothing=self.label_smoothing,
        )

        log_var = torch.clamp(args_log_var, min=-5.0, max=5.0)

        # ---------- Dynamic Alpha (safe) ----------
        sigma = torch.exp(0.5 * log_var.detach())
        alpha = self.alpha_base / sigma
        alpha = torch.clamp(alpha, min=0.9, max=self.alpha_base)

        raw_loss = gumbel_loss_per_pixel(
            args_logits,
            tgt_args,
            alpha=alpha
        )

        # ---------- Heteroscedastic weighting ----------
        precision = torch.exp(-log_var)
        precision = torch.clamp(precision, min=0.3)

        loss_uncertain = precision * raw_loss + 0.5 * log_var

        # ---------- Mask ----------
        args_mask = self.cmd_args_mask[tgt_commands.long()]
        padding_mask_exp = padding_mask.bool().unsqueeze(-1)
        combined_mask = args_mask & padding_mask_exp

        loss_args = (
                (loss_uncertain * combined_mask).sum()
                / (combined_mask.sum() + 1e-6)
        )

        # ---------- 强不确定性惩罚 ----------
        loss_var_reg = (
            log_var[combined_mask].mean()
            if combined_mask.any()
            else log_var.new_tensor(0.0)
        )

        loss_args = loss_args + self.var_reg_weight * loss_var_reg

        return {
            "loss_cmd": self.weights["loss_cmd_weight"] * loss_cmd,
            "loss_args": self.weights["loss_args_weight"] * loss_args,
        }


def gumbel_loss_per_pixel(
    pred,
    target,
    alpha,
    tolerance=3
):

    B, S, N_ARGS, N_CLASS = pred.shape
    device = pred.device

    target = target.long() + 1  # padding shift

    pred_probs = F.softmax(pred, dim=-1)
    target_dist = torch.zeros_like(pred_probs)

    for shift in range(-tolerance, tolerance + 1):
        shifted_target = torch.clamp(target + shift, 0, N_CLASS - 1)

        # ⭐ dynamic decay
        weight = torch.exp(-alpha * abs(shift))

        src = weight.unsqueeze(-1).to(pred.dtype)

        target_dist.scatter_add_(
            dim=3,
            index=shifted_target.unsqueeze(-1),
            src=src
        )

    target_dist = target_dist / (target_dist.sum(dim=-1, keepdim=True) + 1e-9)

    loss = -torch.sum(
        target_dist * torch.log(pred_probs + 1e-9),
        dim=-1
    )

    return loss