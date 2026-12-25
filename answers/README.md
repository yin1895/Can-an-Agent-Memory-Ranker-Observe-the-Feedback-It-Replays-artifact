# From memory updates to scored answers

This is a controlled extension of the [retrieval study](../transfer/README.md). It uses the MemRL selection and update definitions with a fixed five-turn shortlist, an in-memory store, and a separate question-answering model. The original MemRL benchmark and production agents are outside this comparison.

## Verify stored outcomes

From the repository root, use Python 3.11 without optimization. The first command needs only the standard library. It checks the four reference arms, the five rows of [comparison.csv](comparison.csv), the paired endpoints of the deletion witnesses and the normalized answer hashes for the running example. The remaining commands recompute means, cluster intervals, sign flips and order checks using NumPy 1.26.4. They do not generate answers.

```bash
python -B -S answers/verify.py
ROOT="$PWD"
WORK="$(mktemp -d)"
cp answers/results/*.jsonl "$WORK/"
cd "$WORK"
python "$ROOT/answers/code/summarize.py"
python -c 'import json,sys; assert json.load(open("summary.json")) == json.load(open(sys.argv[1]))' "$ROOT/answers/results/summary.json"
```

The checks above verify the recorded numeric rows and their consistency. Hashes alone cannot recover raw text or independently rescore unseen generations. The full run below reconstructs inputs, runs the model and invokes the benchmark scorer.

## Record layout and comparisons

Every record uses a conversation ID and a zero-based question index after filtering. Turn IDs are zero-based, in conversation order. Only categories 1–4 with complete, nonempty evidence mappings enter the stream. State is reset across banks. The fixed sampling seed uses the prefix `20261223/` and the bank name. Each bank contributes 30 questions. Unselected questions still update the full stream.

| File prefix | Contents |
|---|---|
| `retrieval` | 1,527 questions, annotated IDs, sample flags and selected turn IDs |
| `cold-` | Primary 300 questions with reset decoding, one answer per distinct prompt within a question |
| `loc-`, `repeat-` | Initial decoding order with prefix reuse, then a 20-question repeat check |
| `matched-` | Short 30-question streams with evidence reward |
| `reward-` | Short streams, reward equal to twice unit F1 minus one or +1 for perfect F1 and −1 otherwise |
| `witnesses.json` | Individual omissions that produce a previously scored alternate presentation with changed F1 |
| `summary.json` | Answer statistics from all five comparisons |

`shadow` reads five-return state. `restricted` credits its own returns using the wider reward. `own` is live and recomputes the reward. `static` uses cosine alone. `source` denotes the five-return logger where recorded. We store turn IDs, hashes of prompts and normalized predictions, F1 and decoding metadata. No conversation or model output text is included.

The reset live–shadow comparison changes 149 contexts, 67 normalized answers and 38 F1 scores. Of those 38, 23 preserve the exact set of retrieved annotated IDs, 17 with two empty intersections and six with nonempty intersections. In the other 15 the identities differ. This describes paired changes. The bootstrap interval for the average F1 difference includes zero.

In conversation 44, write 52 promotes turn 471 even though the shadow omitted it. Removing this one write admits annotated turn 15 at read 61, changing the normalized answer from “unknown” to “eagles”. Across 300 questions we find 21 with at least one F1-changing omission. We reuse an alternate answer only when the same question and ordered context were actually scored. Omissions yielding unscored contexts are unresolved. Multiple writes can witness the same read. The intervention keeps all other writes fixed and does not establish global necessity.

## Full reconstruction with a CPU

Use a new Linux scratch directory, network access to the pinned public sources, CPython 3.11, CMake and a C++ compiler. The model is Qwen2.5-3B-Instruct GGUF Q4_K_M, revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`. See [prepare.py](code/prepare.py) for its digest, [the score source](code/sources.lock.json) and [the transfer pin list](../transfer/fetch.py). Review upstream terms before downloading. No weights or upstream source snapshots are distributed here.

```bash
# Start at the repository root
ROOT="$PWD"
WORK="$(mktemp -d)"
cp -R answers/code/. "$WORK/"
cp -R transfer "$WORK/"
cd "$WORK"
python3.11 -m venv env
. env/bin/activate
export PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 NVIDIA_VISIBLE_DEVICES=none
export CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DLLAMA_CURL=OFF"
export CMAKE_BUILD_PARALLEL_LEVEL=8
python -m pip install -r requirements.txt
bash run.sh
python cases.py
python "$ROOT/answers/verify.py" "$WORK"
```

The reference used an Intel Xeon Silver 4416+ and llama-cpp-python 0.3.16. Decoding can change with hardware, prefix reuse and builds even at zero temperature. The last two commands deliberately test against the stored answers and counts. Investigate mismatches, including changes in tokenization or backend arithmetic, and keep new logs separate. The first checks work offline on the frozen records irrespective of the decoding environment.
