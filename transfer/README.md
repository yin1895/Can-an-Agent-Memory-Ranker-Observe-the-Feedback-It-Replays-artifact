# Reproducing the cross-system and archive queries

The second workload is a controlled retrieval experiment on LoCoMo. The questions are real benchmark entries. Their order and the retrieval clock are experimental inputs. AgentLogs remains the only source of operational voting events. These runs used the CPU on a separate Linux compute server. For the paired answer-generation extension, see [the answer study](../answers/README.md).

## Check the published measurements

From this directory, run `python -B -S check.py` with CPython 3.11 and assertions enabled. It reads the committed CSVs, recomputes aggregates and verifies cross-file identities. This is a results check. The following procedure regenerates the measurements.

## Rebuild and test on a CPU

Use a fresh checkout and a separate Python environment for this extension. The original AgentLogs environment pins other versions. On Linux x86-64, run these commands from the **repository root**.

```sh
cd transfer
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r environment.txt
bash run.sh
```

The pinned environment records the Linux run (CPython 3.11.11, Intel Xeon Silver 4416+). The main dependencies are NumPy 1.26.4, SciPy 1.14.1 with HiGHS, ONNX Runtime 1.20.1, Tokenizers 0.21.1, Requests 2.32.4, langchain-classic 1.0.1, langchain-core 1.2.5 and python-sat 1.8.dev24. Keep the CPU backend. Allow several minutes for encoding, direct checks, binary optimization and the five timing repetitions. Time depends on hardware, solvers and host load. `bash run.sh` expects the existing `../compact` directory and `../verify.py`. No AgentLogs source download is needed here.

[fetch.py](fetch.py) downloads four files into ignored `data/` and checks SHA-256. It accepts a Hugging Face mirror through `HF_ENDPOINT` and reuses matching local files. The compute run used a mirror and pinned hashes. To run without network access, stage all four files on a connected machine with `python fetch.py` and transfer `data/` and the installed dependencies. No credentials are needed. Use clean inputs. Do not execute code extracted from unverified source files. No text from either dataset is interpreted as code.

The runner writes the deterministic tables to `out/` and times to `timings.csv`. It compares ten non-timing tables byte for byte with [reference/](reference/). Check the current timing file separately. Timings naturally vary. Different CPU kernels may change borderline similarities before rounding. The measured [encode.py](encode.py) output had SHA-256 `c661df78f56ad54ca9a50efbba5fde61c138091f34d9c30afb5b5191e7e3dca3` on the test host. The pinned upstream retriever source hash refers to the Linux wheel with LF line endings.

## Measurement map

| Question | Program and inputs | Reference output |
|---|---|---|
| How do shadow, log-restricted, and self-updating paths differ? | [systems.py](systems.py) invokes LangChain, then the pinned MemRL selection and update kernels. It uses a controlled clock, an exact top-100 store, and an in-memory ledger. | [time](reference/time.csv), [utility](reference/utility.csv) |
| Which differences depend on the clock, order or reward assignment? | [sensitivity.py](sensitivity.py) and [credit.py](credit.py) change the interval or award positive feedback per annotated turn. A within-slate permutation preserves the number of positives. | [sensitivity](reference/sensitivity.csv), [credit](reference/credit.csv) |
| Which original vote batches are fully forced, and when? | [counts.py](counts.py) builds tight arcs, shares minimax searches, compares with the independent graph in the original verifier and checks adjacent prefixes. | [counts](reference/counts.csv). Read numbers start at 1, item positions at 0. A zero result means no finite threshold. |
| Can timestamp updates substitute for one another? | [recency.py](recency.py) shares suffixes, computes the earliest impossible prefix, verifies 500 small streams by enumeration, and checks the hourly singleton witnesses directly. [witness.py](witness.py) replays all 50 logged streams and tests query six. | [recency](reference/recency.csv), [sixth read](reference/sixth.csv) |
| How many outside writes suffice in a joint solution? | [cost.py](cost.py) uses binary optimization with shared suffixes. [satcheck.py](satcheck.py) generates explicit clauses independently and uses incremental Glucose 3 and RC2 MaxSAT. Both replay each minimizing schedule. | [binary](reference/cost.csv), [SAT](reference/sat.csv) |
| How much does the oracle add over practical alternatives? | [bench.py](bench.py) measures single-deletion retention, feasible greedy deletion in seven orders and five alternating runs of two feasibility implementations. | [policies](reference/policies.csv), [wall seconds](reference/timings.csv) |

`bank` uses the released sample ID. Seed 0 means file order, seeds 1–5 permute questions within bank. Each condition starts with fresh state. A reader returns three records. The logger width is `width`. Counts are hits on distinct query and evidence-turn pairs. `reference` reads the logger's pre-query state, `logged` updates from the intersection of its returns and the logger's records using the logger's reward, and `live` updates its own returns and recomputes any task reward. In the timestamp experiment, the logger's choice of recent candidates can depend on its own width. The shadow and live readers both use the native depth-three fallback. A mismatch in a result set does not imply a different evidence score.

For archive tests only the logger's writes can be retained. In `policies.csv`, a positive `only_single_fails` gives the first failing prefix when every write flagged by an isolated deletion and every visible write remain available. For `sat.csv` and `cost.csv`, a positive `first_without_optional` means the individually indispensable outside writes alone cannot suffice even if all visible writes are available. No cost or timing row treats a regenerated local access as a logged write.

The initial experiment design is in [PROTOCOL.md](PROTOCOL.md). The intermediate clock sweep, credit reassignment, joint cost, seven-order greedy test and sixth-read example were added after the initial results. No held-out claim applies to this extension.

## Provenance

* [LoCoMo](https://github.com/snap-research/locomo/tree/cbfbc1dba6bc53d00625212a0f22d55ffee7c1fc) by Maharana et al., [ACL 2024](https://aclanthology.org/2024.acl-long.747/). We keep dialogue turns in numeric session order, use speaker and text, and omit images. Questions in categories 1–4 must have nonempty, fully resolvable evidence. Output tables summarize controlled replays. Raw dialogue, embeddings, questions and answers are excluded.
* [MiniLM checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). We use the ONNX model, 256-token truncation, masked mean pooling, unit normalization, stable cosine order and six-decimal scores.
* [LangChain Classic](https://pypi.org/project/langchain-classic/1.0.1/) supplies the retrieval implementation. [MemRL](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py) supplies the utility kernels. The upstream trajectory-to-ID convention is in [MemoryService](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py). The utility experiment uses an evidence-retrieval task and does not reproduce an end-to-end MemRL agent benchmark.
* The count tests reuse the [AgentLogs numerical derivatives](../SOURCES.md). Upstream licenses and attribution apply to their respective materials. The package has no private conversation logs, platform credentials or model weights.
