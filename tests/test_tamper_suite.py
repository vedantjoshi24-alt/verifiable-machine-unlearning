"""Run the tamper-and-failure suite and assert every case matches its documented expectation."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("run_tamper_suite", Path(__file__).resolve().parents[1] / "scripts" / "run_tamper_suite.py")
suite = importlib.util.module_from_spec(spec); spec.loader.exec_module(suite)


def test_all_cases_match_expectation_and_cover_actors():
    cases = suite.run()
    assert len(cases) >= 10
    assert all(c["ok"] for c in cases), [c["id"] for c in cases if not c["ok"]]
    assert {c["actor"] for c in cases} >= {"A1", "A2", "A3", "A4"}


def test_in_chain_attacks_detected_and_known_limits_stay_documented():
    by_id = {c["id"]: c for c in suite.run()}
    for i in ("T01", "T02", "T03", "T04", "T06"):
        assert by_id[i]["detected_by_chain_alone"]
    # Truncation and recomputed rewrites need a retained trusted head; state outside the chain is not covered at all.
    assert not by_id["T05"]["detected_by_chain_alone"] and by_id["T05"]["detected_with_trusted_head"]
    assert not by_id["T21"]["detected_by_chain_alone"] and not by_id["T21"]["detected_with_trusted_head"]
