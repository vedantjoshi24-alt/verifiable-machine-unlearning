"""ESD-x helpers (Gandikota et al., 2023, "Erasing Concepts from Diffusion Models").

ESD fine-tunes a copy of the model so that, conditioned on the erased concept c, it predicts the
negatively guided noise of the frozen model:  eps_target = eps(x_t) - eta * (eps(x_t, c) - eps(x_t)).
ESD-x restricts the update to cross-attention parameters. Here it is restricted further to the
attn2 key/value projections, the same parameters UCE edits, so that both methods produce a
weight delta in one format and run through one generation and evaluation pipeline.
"""
from __future__ import annotations

from typing import Iterable

from .uce import edit_prompt_pairs


def esd_target(eps_uncond, eps_cond, eta: float):
    """Negatively guided target for the student's conditional prediction."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    return eps_uncond - eta * (eps_cond - eps_uncond)


def esd_prompts(artist_names: Iterable[str]) -> tuple[str, ...]:
    """Training prompts for the erased concept: the same edited phrasings UCE uses."""
    return tuple(edited for edited, _ in edit_prompt_pairs(artist_names))
