| ID | Actor | Goal | Attack | Detected by chain/validation alone | Detected with retained trusted head | Matches expectation |
| --- | --- | --- | --- | --- | --- | --- |
| T01 | A4 | G1 | Edit the actor of an interior event | yes | yes | yes |
| T02 | A4 | G1 | Edit the payload of an interior event | yes | yes | yes |
| T03 | A4 | G1 | Swap two interior events | yes | yes | yes |
| T04 | A4 | G1 | Delete an interior event | yes | yes | yes |
| T05 | A4 | G1 | Delete the final event (truncation) | no | yes | yes |
| T06 | A4 | G1 | Replay: append a copy of an earlier event | yes | yes | yes |
| T07 | A4 | G1 | Rewrite an interior event and recompute every later hash | no | yes | yes |
| T08 | A4 | G1 | Append a forged but correctly hashed promotion event | no | yes | yes |
| T09 | A4 | G1 | Set two versions active in stored state | yes | yes | yes |
| T10 | A2 | G2 | Reuse an evaluation of an old delta for a new delta | yes | yes | yes |
| T11 | A2 | G2 | Submit an evaluation naming a different candidate | yes | yes | yes |
| T12 | A2 | G2 | Forged evidence: boolean metric value | yes | yes | yes |
| T13 | A2 | G2 | Forged evidence: missing metric dimension | yes | yes | yes |
| T14 | A2 | G2 | FULL evaluation without a reference digest | yes | yes | yes |
| T15 | A2 | G2 | Evaluation with fewer than two samples in a dimension | yes | yes | yes |
| T16 | A3 | G3 | Approve a candidate whose retention flag failed | yes | yes | yes |
| T17 | A3 | G3 | Approve a candidate with no evaluation attached | yes | yes | yes |
| T18 | A1 | G3 | Submit a second request while one is pending | yes | yes | yes |
| T19 | A1 | G2 | Candidate whose targets differ from the request | yes | yes | yes |
| T20 | A1 | G2 | Candidate not derived from this deployment's ORIGINAL | yes | yes | yes |
| T21 | A4 | G1 | Flip an evaluation flag in the request record without touching events | no | no | yes |
