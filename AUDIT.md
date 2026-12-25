# Checking another ranker's log

Use CPython 3.11 or later. These commands need only the standard library, no model, service or network. Run from the repository root.

```sh
python -B -S memory_audit.py audit examples/bank.json --screen-only
python -B -S memory_audit.py audit examples/bank.json --out report.json
python -B -S memory_audit.py verify examples/bank.json report.json
python -B -S test_memory_audit.py
python -B -S check_memory_audit.py
```

[Example input](examples/bank.json) and [certificate](examples/report.json) show the full interface. In both panels the base order is A then B. Returning one key leaves the first vote for B outside. Full replay uses it to select B next time. A closed replay cannot earn that first vote. One outside vote recovers both outputs. The test changes the first finish time to the second start, making the vote unavailable and the minimum zero.

## Input contract

Each JSON file describes one bank with initially zero counts. Split independent users or repositories into separate files. Store only opaque identifiers. Retain **all** candidate keys including unreturned keys and all update-only panels. Logs with only returned items cannot answer this question.

| Field | Meaning |
|---|---|
| `k` | Positive integer depth |
| `min_size` | Minimum candidate count to score a panel. Smaller panels still supply updates |
| `panels` | Nonempty array in nondecreasing start order |
| `id` | Nonempty string unique within this bank |
| `start`, `finish` | Integer times on one clock, finish at or after start. A null finish gives no release |
| `items` | Nonempty array in fixed best-to-worst base order after tie resolution |
| `key`, `votes` | Nonempty string unique in this panel and count of observed positive votes, a nonnegative integer |

Counts take precedence over the base order. A vote is released only when its finish strictly precedes the new start. Votes at missing finishes can score but cannot update. A scored hit counts each positive vote once even if the replay declines it. The target is the unordered set at every read under **full positive-count replay** derived from the input. This tool does not infer a hidden logging policy, accept arbitrary observed target sets or model signed rewards, learned embeddings or changes in user behavior.

## Report

* `reads` contains full and accept-all result sets, sorted by key for comparison. Accept-all admits every vote on its own returns.
* `outside` lists observed batches on keys omitted from the full target. The list includes terminal and unreleased batches. These can have zero reconstruction cost.
* `unreachable` lists scored full hits that no closed schedule can earn, with current base rank, best earlier completed positive rank and a source panel when one exists. Multiplicities contribute to `impossible_full_hits`. This is a per-hit screen. Passing it gives no guarantee of joint attainability.
* `certificate.minimum` counts the fewest imported outside units needed for exactly the full sets. Visible grants are optional. The schedule lists every nonzero admission in release order, all others are zero. No grant after the last read is required.
* `verify` rejects malformed inputs, a different input digest, changed read sets, infeasible grants, an inconsistent schedule or a gap between the schedule cost and its certified lower bound. It rebuilds the constraints using the same log parser, then replays the schedule in a separate pass without graph nodes. It does not call the optimizer. A screen-only report has no certificate.

For large logs, run the screen first. The full compiler adds two bounds per release and a comparison per winner–loser pair. Per bank it sends flow through the residual graph using shortest augmenting paths. A full report can be much larger than its input.

## Reading the proof

Node 0 is the shared initial count. At each read, eligible releases are consumed in order of finish, panel index, then base rank. A batch of q votes creates a new node v with predecessor u for the same key and edges (u,v,0), (v,u,−q). An edge (a,b,w) requires x[b] ≥ x[a] + w. Each read adds edges from every loser to each winner with weight one if the winner has worse base rank and zero otherwise, in winner then loser base order. Only winner–loser comparisons matter.

The cost vector c adds one at the new node of each outside release and subtracts one at its predecessor. Each dual entry is a zero-based edge index and positive integer multiplier. The weighted inequalities telescope to c·x ≥ lower. An integer schedule with that cost establishes the minimum. The solver uses the full path's nonnegative slacks as edge costs. The checker needs neither these costs nor a solver.

The differential test enumerates grant schedules on 120 deterministic small banks, checks the one-hit screen and optimal import cost, and rejects corrupted reports. The adapter in `check_memory_audit.py` converts four evaluation samples and checks 21,437 panels, 239 impossible full hits and 586 required imports in aggregate. The [separate pooled overlap analysis](supplement/README.md) answers the equal-total question. It proves 243 replacements on the fixed evaluation workload.
