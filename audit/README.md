# Timing, depth and signed-utility checks

The four evaluation samples A–D are fixed. All three analyses start from the released numeric panels. None reconstructs which votes a different agent would have cast. Use a 64-bit CPython 3.11 interpreter with assertions enabled from the repository root. All four commands run offline with no third-party libraries.

```sh
python -B -S audit_controls.py --out local-controls
python -B -S check_clocks.py
python -B -S release_witness.py
python -B -S hybrid_witness.py --check audit/hybrid_witness.csv
```

## Timing and the denominator

Compare the two generated CSVs to [clock_control.csv](clock_control.csv) and [depth_control.csv](depth_control.csv). Each file contains sample and pooled rows. The two clock runs preserve the strict visibility test and omit votes from sessions without a known finish. The interval check allows even these votes to arrive at any time at or after their start or never. A release tied with a query start is invisible at that query.

* `early_hits` and `early_impossible` count full hits and individually impossible full hits if completed sessions release at their starts. These counts are 1,453 and 249. Changing release times can help both the target and its rivals. Neither endpoint bounds every intermediate result.
* `finish_hits` counts 1,438 original full hits. Of these, 238 have no possible first credit, even if every strictly earlier start could supply one. This is `finish_hits_always_blocked`.
* `always_hits` counts 1,425 votes that score even when the target has only its certainly released grants and all rivals have every possibly released grant. The intersection with the no-credit test contains **234** votes (`always_hits_blocked`). Each of these must score under full history and cannot score under any replay restricted to visible votes, for any allowed clock. The next test attains the bound. The 243 replacements instead concern equal-score joint replay under the completion clock.
* [check_clocks.py](../check_clocks.py) enumerates 34,132 release assignments over 180 small histories with tied starts, delayed votes and missing finishes. For each assignment it enumerates all visible admission choices and checks both implications.
* The `all`, `contested` and `common` scoring masks respectively require at least five items, both five or more items and more than k items, or at least eleven items. The last mask keeps the same 1,469 positives in contention through depth ten. Full minus accept-all hits are 224, 237, 202 and 64 at depths 1, 3, 5 and 10. All panels can update state under every mask.

## Two sharp timing minima

[release_witness.py](../release_witness.py) gives the attaining histories. Each history uses one release choice across the whole evaluation sample. The checker rebuilds the two sets of unavoidable votes and verifies exact identity equality with the individually unreachable full hits produced by the corresponding schedules in every repository.

| Release rule | Full hits on a witnessing schedule | Individually unreachable full hits |
|---|---:|---:|
| Completion (fixed) | 1,438 | 239 |
| Vary releases subject to receipt order within each session | 1,436 | 236 minimum |
| Vary releases independently within each session | 1,435 | 234 minimum |

To preserve receipt order, the receipts visible from a session at any read must form a prefix. For each rival and target, the checker computes the largest rival advantage over the prefixes of every active session, then adds these maxima to the completed count difference. A different best prefix for each rival can only favor those rivals. Even then, two more target votes must score and have no feasible first grant. The script checks this implication by exhaustive enumeration of 22,293 prefix combinations on 500 short instances.

In the ordered schedule, sessions 10005390, 30000790 and 40000375 release all their positive votes at the start. Everything else keeps the completion rule. This even attains the bound if each session must release its positives as a batch. The independent schedule also advances selected receipts in seven other sessions. The constants in the checker map session IDs to receipt positions (the field named ri). An absent finish yields no baseline update. The checker also moves each advanced receipt strictly inside its session, half an ordinal unit after its start. It verifies equality of both hit sets in each affected repository. The half step has no wall-clock interpretation. Neither construction asserts that the logged system actually released these votes at those times. Full-hit identities and denominators are recomputed for each schedule.

## Signed selectors in Supplement Table 3

[hybrid_witness.csv](hybrid_witness.csv) contains one schedule per sample, policy and repository. The five policies are the all-candidate hybrid, the five-key hybrid, HLE, HLE with shortlist feedback only, and ALFWorld. The checker reconstructs the required outputs, counts outside grants, replays the selected grants and checks equality of sets at every read, including unscored reads. It checks the original full-hit count and both cost columns against [channels.csv](../summary/channels.csv) for each sample and policy.

| Policy | Selected outside votes | Available outside votes |
|---|---:|---:|
| all | 631 | 1,027 |
| width5 | 394 | 1,335 |
| HLE | 318 | 3,011 |
| HLE_shortlist | 91 | 172 |
| ALF | 4 | 5,433 |

The space-delimited field `admissions` gives zero-based indices in the repository's vote stream, counting in panel, item and vote order. Skip panels without a finish and, only for HLE_shortlist, keys outside the first stage. A selected vote incurs cost one if its key falls outside the reference output at the source panel. Events enter state by finish time, with original order breaking ties. The resulting utilities need not match the original utilities.

A schedule establishes feasibility. To independently recompute the minima, [hybrid_witness.py](../hybrid_witness.py) branches over grants, retaining a cheapest schedule for each vector of live scalar utilities. Integer fields index values without quantization. A fast score comparison falls back to the scalar population standard deviation for small scales and near ties. This is a second floating-point calculation. The integer dual certificates for cumulative votes do not cover these five selectors.

```sh
python -B -S hybrid_witness.py --parts CABD --output local-witness.csv
python -B -S hybrid_witness.py --check local-witness.csv
```

Use a fresh output name. The search can take substantially longer than replay. On Linux with CPython 3.11.11 the scalar search reached 23,100,000 intermediate states before filtering in sample C. Allow at least 10 GiB of available memory for the full search. The subset `--parts ABD` skips the largest state spaces. Compare costs by sample and policy if row ordering or equally cheap schedules differ.

To check the selected schedules against the published MemRL functions, follow the environment and source review instructions in [step 4](../REPRODUCE.md#4-cross-check-the-selected-upstream-definitions). Run the following in a disposable copy of this repository. The adapter downloads and caches two public source files in the current directory if absent, verifies both digests and uses the selected definitions with the numeric store and similarity inputs. The check covers both the reference and the selected history, for 2 × 5 × 21,437 = 214,370 panel comparisons. It does not run the native end-to-end task.

```sh
python -B hybrid_witness.py --check audit/hybrid_witness.csv --upstream
```
