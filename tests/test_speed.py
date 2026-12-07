import torch

from verifiable_unlearning.unlearning.speed import null_space_projector, speed_weight_delta


def setup(seed=0, d=16, out=8):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, d, generator=g, dtype=torch.float64)
    edit, guide = torch.randn(2, d, generator=g, dtype=torch.float64), torch.randn(2, d, generator=g, dtype=torch.float64)
    retain = torch.randn(4, d, generator=g, dtype=torch.float64) * 3
    inv = torch.randn(2, d, generator=g, dtype=torch.float64)
    return w, edit, guide, retain, inv


def test_projector_is_orthogonal_projection_killing_retain():
    _, _, _, retain, _ = setup()
    p = null_space_projector(retain, threshold=1e-8)
    assert torch.allclose(p @ p, p, atol=1e-10) and torch.allclose(p, p.T)
    assert torch.allclose(p @ retain.T, torch.zeros_like(retain.T), atol=1e-8)


def test_delta_preserves_retain_and_invariants_and_moves_target():
    w, edit, guide, retain, inv = setup()
    delta, info = speed_weight_delta(w, edit, guide, retain, inv, threshold=1e-8, augment=0)
    refined_kept = info["retain_refined"]
    assert refined_kept >= 1
    assert torch.allclose(delta @ inv.T, torch.zeros(8, 2, dtype=torch.float64), atol=1e-8)
    before = ((w @ edit.T - w @ guide.T) ** 2).sum()
    after = (((w + delta) @ edit.T - w @ guide.T) ** 2).sum()
    assert after < before


def test_augmentation_runs_and_is_seeded():
    w, edit, guide, retain, inv = setup(1)
    a, _ = speed_weight_delta(w, edit, guide, retain, inv, threshold=1e-8, augment=3, seed=5)
    b, _ = speed_weight_delta(w, edit, guide, retain, inv, threshold=1e-8, augment=3, seed=5)
    assert torch.equal(a, b)
