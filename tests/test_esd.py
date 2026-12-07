import torch

from verifiable_unlearning.unlearning.esd import esd_prompts, esd_target


def test_target_pushes_away_from_concept():
    u, c = torch.zeros(3), torch.ones(3)
    assert torch.equal(esd_target(u, c, 1.0), -torch.ones(3))
    assert torch.equal(esd_target(u, u, 2.0), u)


def test_prompts_name_the_artist():
    prompts = esd_prompts(["Vincent van Gogh"])
    assert prompts and all("Vincent van Gogh" in p for p in prompts)
