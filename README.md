# Can an Agent Memory Ranker Observe the Feedback It Replays?

This repository reproduces an audit of feedback visibility in logged agent-memory retrieval. It includes the numeric inputs, the ranking and optimization code, the reference outputs, and independent checks of the claimed bounds. All primary experiments run on a CPU. The recorded lists and votes stay fixed throughout the audit.

## Start here

* [Audit your own ranked panels](AUDIT.md) with the standard-library command line tool. Run the screen alone or produce and verify a minimum outside-vote certificate for all returned sets.
* [Check the answer study](answers/README.md) from stored paired records, or rebuild the selected inputs and scores with a CPU. Identical retrieved annotation sets can accompany different answers.
* [Reproduce the two source checks](protocol-checks/README.md) with pinned ExpeL and ACE functions and synthetic fixtures. The checks concern access to feedback under specified inputs.

## Check the main result

Extract the complete repository. From its root, use CPython 3.11 with assertions enabled. The following commands run offline with the standard library.

```sh
python -B -S compare.py --manifest
python -B -S verify.py
python -B -S supplement/overlap.py
python -B -S supplement/validate.py .
python -B -S test_memory_audit.py
python -B -S check_memory_audit.py
python -B -S answers/verify.py
```

The four evaluation samples contain 21,437 panels and 2,282 positive votes that meet the scoring rule. The pilot sample is excluded from these totals.

| Replay | Scored hits | What the check establishes |
|---|---:|---|
| All past positive votes | 1,438 | Reference set of hit identities |
| Accept every vote on a returned item | 1,160 | Deterministic replay with visible feedback |
| Select visible updates with hindsight | 1,439 | Maximum number of hits, pooled across repositories |
| Match the reference score with hindsight | 1,438 | At most 1,195 original hits can be retained |

The constrained match must replace **243 hits**. The [witness](supplement/witness.json) attains that bound. The [proof and independent checker](supplement/README.md) explain the distinction between matching a score and reproducing the underlying hits. The equal-score comparison and the [eight-query example](figo/opening.csv) were selected after examining the data. These are offline results. They do not estimate task success after a change in the displayed list.

## How much depends on timing?

The start and finish clocks need not bound the scores in between. The exact minimum number of individually unreachable full hits is **234** over arbitrary releases within source sessions and **236** when releases preserve receipt order. The [additional checks](audit/README.md) prove and attain both minima, compare depths on the same 1,469 scored positives and check the signed-utility schedules in Supplement Table 3.

## Cross-system study and archive queries

The [transfer experiments](transfer/README.md) run LangChain's time-weighted retriever and MemRL utility kernels on controlled LoCoMo streams. They also test which writes can be removed together. At one minute between questions, 122 writes change an output when deleted alone. Retaining only these outside writes leaves seven of ten banks infeasible. A different choice of 83 outside writes suffices with optional visible writes. The extension includes a second check of the 873 AgentLogs batches. Its environment is separate from the original experiment.

## Reproduce the experiments

- [Full reproduction instructions](REPRODUCE.md) cover the 24 tests, CPU replay, 160 reference result files, resource checks, the optional upstream adapter and rebuilding inputs from public sources.
- [Data provenance and release boundaries](SOURCES.md) identify the pinned inputs, modifications, attribution and limitations. The compact traces contain numeric features and identifiers. The raw conversations and model weights are excluded.
- [Result map](REPRODUCE.md#3-locate-the-results) links each reported comparison to its output and generating program.
- [Study chronology](protocol/README.md) records the order in which the analyses were specified. The dated notes are in Chinese and were not independently registered.
- [Figure data and code](figo/README.md) include the overlap table and the generated TikZ. Open [explorer.html](explorer.html) locally for an optional Chinese-language interactive view. The commands and numerical checks above require no browser.

The source for the article is maintained separately. This package can be checked without access to the manuscript repository.
