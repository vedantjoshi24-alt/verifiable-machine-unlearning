"""SPEED closed-form null-space editing (Li et al., ICLR 2026, arXiv 2503.07392).

Edit E = R C1^T P Q M for one cross-attention projection W (out x d), where
  C1 = edited (target) embeddings, C* = anchor embeddings (columns), R = W (C* - C1),
  P  = projector onto the (near-)null space of C0 C0^T, C0 = refined retain embeddings,
  M  = (C1 C1^T P + I)^-1,  Q = I - M C2 (C2^T P M C2)^-1 C2^T P,  C2 = invariant embeddings.
This minimises ||(W + E) C1 - W C*||^2 + ||E||^2 subject to E C0 = 0 (via P) and E C2 = 0 (IEC).
Influence-based prior filtering (IPF) keeps retain embeddings whose erasure-only shift exceeds the
mean; directed prior augmentation (DPA) adds noisy copies along W's weakest input directions.
Defaults follow the paper's few-concept setting as far as it states them (threshold 1e-1, N_A = 10,
r = 1); token selection follows this repository's UCE (token before end-of-text).
"""
from __future__ import annotations


def _erase_only(weight, c1, cstar):
    import torch
    d = c1.shape[0]
    eye = torch.eye(d, dtype=c1.dtype, device=c1.device)
    return weight @ (cstar @ c1.T - c1 @ c1.T) @ torch.linalg.inv(eye + c1 @ c1.T)


def _ipf(delta_erase, retain_rows):
    shift = ((delta_erase @ retain_rows.T) ** 2).sum(0)
    return retain_rows[shift > shift.mean()]


def refine_retain(weight, edit, guide, retain, *, augment: int = 10, rank: int = 1, seed: int = 20261207):
    """IPF, then DPA on the kept set, then IPF again; returns the union (rows are embeddings)."""
    import torch
    w = torch.as_tensor(weight).double(); c1 = torch.as_tensor(edit).double().T; cs = torch.as_tensor(guide).double().T
    r0 = torch.as_tensor(retain).double()
    de = _erase_only(w, c1, cs)
    kept = _ipf(de, r0)
    if augment <= 0 or len(kept) == 0:
        return kept
    _, _, vh = torch.linalg.svd(w, full_matrices=False)
    vmin = vh[-rank:].T                                   # d x r, weakest input directions of W
    pmin = vmin @ vmin.T
    gen = torch.Generator().manual_seed(seed)
    noise = torch.randn(len(kept) * augment, w.shape[1], generator=gen, dtype=torch.float64)
    aug = kept.repeat_interleave(augment, 0) + noise @ pmin
    return torch.cat([kept, _ipf(de, aug)])


def null_space_projector(retain_rows, *, threshold: float = 1e-1):
    import torch
    c0 = torch.as_tensor(retain_rows).double().T
    vals, vecs = torch.linalg.eigh(c0 @ c0.T)
    basis = vecs[:, vals < threshold]
    if basis.shape[1] == 0:
        raise ValueError("Empty null space: lower the retain set or raise the threshold")
    return basis @ basis.T


def speed_weight_delta(original_weight, edit_embeddings, guide_embeddings, retain_embeddings, invariant_embeddings,
                       *, threshold: float = 1e-1, augment: int = 10, rank: int = 1, seed: int = 20261207):
    """Return (delta, info) for one projection. Embedding arguments are (count, width) rows."""
    import torch
    w = torch.as_tensor(original_weight).double()
    c1 = torch.as_tensor(edit_embeddings).double().T
    cs = torch.as_tensor(guide_embeddings).double().T
    c2 = torch.as_tensor(invariant_embeddings).double().T
    if c1.shape != cs.shape or c1.shape[0] != w.shape[1] or c2.shape[0] != w.shape[1]:
        raise ValueError("Embedding widths must match the projection input width")
    refined = refine_retain(w, edit_embeddings, guide_embeddings, retain_embeddings, augment=augment, rank=rank, seed=seed)
    p = null_space_projector(refined, threshold=threshold)
    eye = torch.eye(w.shape[1], dtype=torch.float64)
    m = torch.linalg.inv(c1 @ c1.T @ p + eye)
    q = eye - m @ c2 @ torch.linalg.inv(c2.T @ p @ m @ c2) @ c2.T @ p
    delta = w @ (cs - c1) @ c1.T @ p @ q @ m
    info = {"retain_input": int(torch.as_tensor(retain_embeddings).shape[0]), "retain_refined": int(refined.shape[0]),
            "null_space_dim": int(round(float(torch.trace(p))))}
    return delta, info
