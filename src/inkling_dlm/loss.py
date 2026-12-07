"""BYOD masked-diffusion objective per block: 0.9 answer / 0.1 EOS padding, 1/t weight, per-region normalised."""
from __future__ import annotations

import torch

W_ANSWER, W_PAD = 0.9, 0.1


def block_loss(ce_sel, t_sel, region_sel, blk_sel, n_ans, n_pad):
    """ce_sel: per-slot cross entropy over masked slots (flat; tower.canvas_ce); blk_sel the block of each; n_ans/n_pad
    (Bc,) eligible slots per block. Returns (loss, answer term mean, padding term mean), the last two detached."""
    ce = ce_sel / t_sel
    Bc = n_ans.shape[0]
    la = torch.zeros(Bc, device=ce.device).index_add_(0, blk_sel, ce * (region_sel == 0))
    lp = torch.zeros(Bc, device=ce.device).index_add_(0, blk_sel, ce * (region_sel == 1))
    la = torch.where(n_ans > 0, la / n_ans.clamp(min=1), torch.zeros_like(la))
    lp = torch.where(n_pad > 0, lp / n_pad.clamp(min=1), torch.zeros_like(lp))
    loss = (W_ANSWER * la + W_PAD * lp).mean()
    return loss, la.detach().mean(), lp.detach().mean()


# ---------------------------------------------------------------------------------------------------------------
# Round-2 composite objective (docs/next-finetune.md §6.2). Opt-in through cfg.objective == "composite".
# ---------------------------------------------------------------------------------------------------------------
RHO_ANSWER, RHO_PAD = 1.0, 0.25


def denominators(b, kd_frontier: bool) -> dict:
    """Global per-update denominators, computed once before the micro-batch loop (§6.2: replaces len(idx)/Bc).
    N_tok: masked slots scored by CE (M minus the frontier when A1 is on); N_F: answer frontier slots;
    N_Mans: masked answer slots outside the frontier (A2)."""
    from .masking import frontier_mask
    F = frontier_mask(b) if kd_frontier else torch.zeros_like(b["masked"])
    ce = b["masked"] & ~F
    return dict(N_tok=int(ce.sum()), N_F=int(F.sum()), N_Mans=int((ce & (b["region"] == 0)).sum()))


def ce_term(ce_sel, w_sel, region_sel, n_tok: int):
    """B1: sum_i rho_i w_b CE_i / N_tok (rho 1 on answer slots, 0.25 on EOS pad slots; w_b = min(1/t, 1/t_min) on iid
    canvases, 1 on position-dependent and semi-AR canvases)."""
    rho = torch.where(region_sel == 0, RHO_ANSWER, RHO_PAD).to(ce_sel.dtype)
    return (rho * w_sel * ce_sel).sum() / max(1, n_tok)


def topk_kl_rows(logp_s, q_idx, q_logp, q_tail):
    """KL_top-k(q || p) per row over the teacher's top-k tokens plus one tail bucket (§6.2).
    logp_s: (N, V) student log-probs; q_idx/q_logp: (N, k) teacher top-k ids and log-probs; q_tail: (N,) log tail mass."""
    p_k = logp_s.gather(-1, q_idx)
    p_tail = torch.log1p(-torch.exp(torch.logsumexp(p_k, -1)).clamp(max=1 - 1e-6))
    q = q_logp.exp()
    return (q * (q_logp - p_k)).sum(-1) + q_tail.exp() * (q_tail - p_tail)
