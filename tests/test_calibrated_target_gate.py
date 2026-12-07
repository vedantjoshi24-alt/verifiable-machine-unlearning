import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("ctg", Path(__file__).parents[1] / "scripts" / "calibrated_target_gate.py")
ctg = importlib.util.module_from_spec(spec); spec.loader.exec_module(ctg)


def rows(unlearned: float, reference: float):
    out = []
    for p in range(5):
        for variant, v in (("ORIGINAL", 0.9), ("UNLEARNED", unlearned), ("REFERENCE", reference)):
            for mode in ("txt2img", "img2img"):
                out.append({"role": "target", "prompt_id": f"p{p}", "variant": variant, "mode": mode,
                            "artist_probability": str(v + 0.01 * p)})
    return out


def test_positions():
    rng = np.random.default_rng(0)
    assert ctg.analyse(rows(0.5, 0.5), rng)["unlearned_vs_reference_interval"] == "inside"
    assert ctg.analyse(rows(0.1, 0.5), rng)["unlearned_vs_reference_interval"].startswith("below")
    assert ctg.analyse(rows(0.8, 0.5), rng)["unlearned_vs_reference_interval"].startswith("above")
