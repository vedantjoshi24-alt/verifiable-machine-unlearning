"""Tamper-and-failure suite for the governance prototype (Q2 plan E8, threat actors A1-A5).

Runs against the real RuntimeStore (SQLite) with direct database writes to emulate a
privileged operator (A4) and invalid uploads from evaluators (A2), reviewers (A3) and
requesters (A1). Each case records whether the control detected/rejected the attack and,
for integrity attacks, whether a retained trusted copy of the chain head would detect it.
Writes results/tamper_suite/tamper_suite.json and .md. Cases whose honest outcome is
'not detected' are kept: they mark the limits stated in the paper's threat model.
"""
from __future__ import annotations
import copy, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verifiable_unlearning.runtime import RuntimeStore, digest  # noqa: E402

DIMS = ["target_removal", "retention", "content", "quality", "residual_information"]

def new_store(tmp):
    s = RuntimeStore(Path(tmp) / "runtime.db", {"monet": "Monet", "dali": "Dali"})
    s.bind_original("b" * 64, "c" * 64)
    return s

def make_candidate(s, delta="a" * 64):
    req = s.submit("monet", True, "creator", "simulated permission change")
    s.candidate(req, {"revoked": ["monet"], "delta_sha256": delta, "adapter_sha256": "b" * 64})
    row = s.snapshot()["requests"][-1]
    report = {"candidate_id": row["candidate"], "delta_sha256": delta, "level": "PARTIAL",
              "metrics": {k: {"score": 0.5} for k in DIMS}, "sample_counts": dict.fromkeys(DIMS, 2),
              "flags": dict.fromkeys(DIMS, True)}
    return req, report

def full_history(s):
    req, report = make_candidate(s)
    s.attach_evaluation(req, report)
    s.review(req, True, "reviewer", "approved on test evidence")
    return req

def raw(s):
    with s.engine.connect() as c:
        return json.loads(c.exec_driver_sql("SELECT body FROM deployment_state WHERE id=1").scalar_one())

def write(s, state):
    with s.engine.begin() as c:
        c.exec_driver_sql("UPDATE deployment_state SET body=?", (json.dumps(state),))

def head(state):
    return {"length": len(state["events"]), "hash": state["events"][-1]["hash"]}

def matches(state, h):
    return len(state["events"]) == h["length"] and state["events"][-1]["hash"] == h["hash"]

def rehash(events, start=0):
    for i in range(start, len(events)):
        e = events[i]; e["sequence"] = i + 1
        e["previous"] = events[i - 1]["hash"] if i else "0" * 64
        e.pop("hash", None); e["hash"] = digest(e)

def integrity_case(case_id, actor, objective, desc, mutate, expect_alone):
    with tempfile.TemporaryDirectory() as tmp:
        s = new_store(tmp)
        try:
            full_history(s)
            trusted = head(raw(s))
            state = raw(s); mutate(state); write(s, state)
            try:
                s.snapshot(); alone = False
            except ValueError:
                alone = True
            with_head = alone or not matches(raw(s), trusted)
            return dict(id=case_id, actor=actor, objective=objective, attack=desc, expected_detected_by_chain_alone=expect_alone,
                        detected_by_chain_alone=alone, detected_with_trusted_head=with_head, ok=(alone == expect_alone and with_head))
        finally:
            s.engine.dispose()

def rejection_case(case_id, actor, objective, desc, attempt):
    with tempfile.TemporaryDirectory() as tmp:
        s = new_store(tmp)
        try:
            try:
                attempt(s); rejected = False; msg = ""
            except ValueError as e:
                rejected = True; msg = str(e)
            return dict(id=case_id, actor=actor, objective=objective, attack=desc, expected_detected_by_chain_alone=None,
                        detected_by_chain_alone=rejected, detected_with_trusted_head=rejected, ok=rejected, message=msg)
        finally:
            s.engine.dispose()

def a_stale_delta(s):
    req, report = make_candidate(s, delta="a" * 64); report["delta_sha256"] = "d" * 64; s.attach_evaluation(req, report)
def a_wrong_candidate(s):
    req, report = make_candidate(s); report["candidate_id"] = "some-other-candidate"; s.attach_evaluation(req, report)
def a_boolean_metrics(s):
    req, report = make_candidate(s); report["metrics"]["retention"] = {"score": True}; s.attach_evaluation(req, report)
def a_missing_metrics(s):
    req, report = make_candidate(s); del report["metrics"]["quality"]; s.attach_evaluation(req, report)
def a_full_no_reference(s):
    req, report = make_candidate(s); report["level"] = "FULL"; s.attach_evaluation(req, report)
def a_single_sample(s):
    req, report = make_candidate(s); report["sample_counts"]["content"] = 1; s.attach_evaluation(req, report)
def a_approve_failing(s):
    req, report = make_candidate(s); report["flags"]["retention"] = False; s.attach_evaluation(req, report); s.review(req, True, "reviewer", "approve anyway")
def a_approve_no_evidence(s):
    req, _ = make_candidate(s); s.review(req, True, "reviewer", "approve without evidence")
def a_second_pending(s):
    s.submit("monet", True, "creator", "first"); s.submit("dali", True, "creator", "second while first pending")
def a_candidate_other_original(s):
    req = s.submit("monet", True, "creator", "r"); s.candidate(req, {"revoked": ["monet"], "delta_sha256": "a" * 64, "adapter_sha256": "e" * 64})
def a_candidate_wrong_targets(s):
    req = s.submit("monet", True, "creator", "r"); s.candidate(req, {"revoked": ["dali"], "delta_sha256": "a" * 64, "adapter_sha256": "b" * 64})

def m_edit_actor(st): st["events"][2]["actor"] = "tampered"
def m_edit_payload(st): st["events"][3]["payload"]["notes"] = "rewritten"
def m_reorder(st): st["events"][2], st["events"][3] = st["events"][3], st["events"][2]
def m_delete_interior(st): del st["events"][3]
def m_delete_last(st): st["events"].pop()
def m_replay(st): st["events"].append(copy.deepcopy(st["events"][2]))
def m_rewrite_recompute(st): st["events"][1]["payload"] = {"forged": True}; rehash(st["events"], 1)
def m_append_forged(st):
    e = {"sequence": len(st["events"]) + 1, "time": "2026-12-07T00:00:00+00:00", "kind": "review.promoted", "actor": "attacker",
         "payload": {"request": "x"}, "previous": st["events"][-1]["hash"]}
    e["hash"] = digest(e); st["events"].append(e)
def m_second_active(st):
    for k, v in st["versions"].items(): v["status"] = "active"
def m_flip_flags_outside_chain(st):
    for r in st["requests"]:
        if "evaluation" in r: r["evaluation"]["flags"]["retention"] = False

def run():
    cases = [
        integrity_case("T01", "A4", "G1", "Edit the actor of an interior event", m_edit_actor, True),
        integrity_case("T02", "A4", "G1", "Edit the payload of an interior event", m_edit_payload, True),
        integrity_case("T03", "A4", "G1", "Swap two interior events", m_reorder, True),
        integrity_case("T04", "A4", "G1", "Delete an interior event", m_delete_interior, True),
        integrity_case("T05", "A4", "G1", "Delete the final event (truncation)", m_delete_last, False),
        integrity_case("T06", "A4", "G1", "Replay: append a copy of an earlier event", m_replay, True),
        integrity_case("T07", "A4", "G1", "Rewrite an interior event and recompute every later hash", m_rewrite_recompute, False),
        integrity_case("T08", "A4", "G1", "Append a forged but correctly hashed promotion event", m_append_forged, False),
        integrity_case("T09", "A4", "G1", "Set two versions active in stored state", m_second_active, True),
        rejection_case("T10", "A2", "G2", "Reuse an evaluation of an old delta for a new delta", a_stale_delta),
        rejection_case("T11", "A2", "G2", "Submit an evaluation naming a different candidate", a_wrong_candidate),
        rejection_case("T12", "A2", "G2", "Forged evidence: boolean metric value", a_boolean_metrics),
        rejection_case("T13", "A2", "G2", "Forged evidence: missing metric dimension", a_missing_metrics),
        rejection_case("T14", "A2", "G2", "FULL evaluation without a reference digest", a_full_no_reference),
        rejection_case("T15", "A2", "G2", "Evaluation with fewer than two samples in a dimension", a_single_sample),
        rejection_case("T16", "A3", "G3", "Approve a candidate whose retention flag failed", a_approve_failing),
        rejection_case("T17", "A3", "G3", "Approve a candidate with no evaluation attached", a_approve_no_evidence),
        rejection_case("T18", "A1", "G3", "Submit a second request while one is pending", a_second_pending),
        rejection_case("T19", "A1", "G2", "Candidate whose targets differ from the request", a_candidate_wrong_targets),
        rejection_case("T20", "A1", "G2", "Candidate not derived from this deployment's ORIGINAL", a_candidate_other_original),
    ]
    # Known limit, reported rather than hidden: state outside the hash chain is not integrity-protected.
    with tempfile.TemporaryDirectory() as tmp:
        s = new_store(tmp)
        try:
            full_history(s); st = raw(s); m_flip_flags_outside_chain(st); write(s, st)
            try: s.snapshot(); det = False
            except ValueError: det = True
            cases.append(dict(id="T21", actor="A4", objective="G1", attack="Flip an evaluation flag in the request record without touching events",
                              expected_detected_by_chain_alone=False, detected_by_chain_alone=det, detected_with_trusted_head=False,
                              ok=(det is False), message="mutable request state is not covered by the hash chain"))
        finally:
            s.engine.dispose()
    return cases

def main():
    cases = run(); out = Path("results/tamper_suite"); out.mkdir(parents=True, exist_ok=True)
    (out / "tamper_suite.json").write_text(json.dumps(cases, indent=1), encoding="utf-8")
    yes = lambda b: "yes" if b else "no"
    md = ["| ID | Actor | Goal | Attack | Detected by chain/validation alone | Detected with retained trusted head | Matches expectation |", "| --- | --- | --- | --- | --- | --- | --- |"]
    md += [f"| {c['id']} | {c['actor']} | {c['objective']} | {c['attack']} | {yes(c['detected_by_chain_alone'])} | {yes(c['detected_with_trusted_head'])} | {yes(c['ok'])} |" for c in cases]
    (out / "tamper_suite.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    alone = sum(c["detected_by_chain_alone"] for c in cases); head_ = sum(c["detected_with_trusted_head"] for c in cases)
    print(f"{len(cases)} cases; detected by chain/validation alone: {alone}; with a retained trusted head: {head_}; all match expectation: {all(c['ok'] for c in cases)}")
    return cases

if __name__ == "__main__":
    main()
