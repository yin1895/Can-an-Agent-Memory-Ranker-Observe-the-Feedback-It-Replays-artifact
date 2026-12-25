# Reproducing the feedback audit

For the positive-count JSON interface, see [the command guide](AUDIT.md). The main answer table and the supplementary paired comparisons have [numeric checks and model instructions](answers/README.md). The [code fixtures](protocol-checks/README.md) document the two source channels. The first and second figures in the main text correspond to Figures 1 and 4 in the technical supplement.


This package supports a standard-library certificate check, a complete numerical replay on CPU, and an optional source rebuild. Start in the directory containing this file. The analysis was run on 64-bit Windows with CPython 3.11.15. Source extraction for C and D also used a Linux CPU server. The replay requires no GPU, LLM service, network, account, or original prompts.

## 1. Verify the delivered evidence

Use a normal Python build with assertions enabled. Avoid `-O` and `PYTHONOPTIMIZE`. These commands only read the package.

```bash
python -B -S compare.py --manifest
python -B -S verify.py
```

The checker reconstructs the full top-three sets from the BM25 scores. It validates the earlier positive ranks for every impossible hit, checks all admitted units against the current output, recomputes an independent upper bound, and compares exact integer primal and dual costs. It checks compulsory and flexible visible updates, with zero or free nonnegative initial counts. It imports none of the optimizers. The final line for A–D should read as follows, allowing for Python's output formatting.

```text
full 1438   optimum 1439   closed 1160   match True
all_optimal_except (10000249,)   attained 1438
```

The mixed witness chooses accept-all for that one numeric repository and an optimal path in all others. Each sample is checked separately. Combining across all samples can match the overall total even though sample D cannot reach its own total. The pilot is checked and excluded from A–D.

The following checks use the standard library and write to a new folder. They reconstruct the batch bounds, both real examples, the position table, the numerical figures and the offline explorer.

```bash
python -B -S attribution.py --out local-proof
python -B -S cases.py --out local-proof
python -B -S opening.py --out local-proof
python -B -S depth_plot.py --out local-proof/depth.tex
python -B -S touch_plot.py --out local-proof/touch.tex
python -B -S build_explorer.py --out local-proof/explorer.html
```

The first five files are comparable to `summary/outside_ranges.csv`, `summary/outside_summary.csv`, `summary/example.csv`, `summary/events.csv` and `summary/positions.csv`. `opening.py` regenerates `figo/opening.tex`, `figo/opening.csv` and `figo/overlap.csv`. Compare these to the three files of the same names under `local-proof`. It replays the eight sessions for Figure 1a and recomputes all scored vote intersections for Figure 1b from the stored schedule. It also checks that importing just the first outside vote and accepting all visible votes reproduces all eight output sets. The last three commands reproduce `figo/depth.tex`, `figo/touch.tex` and `explorer.html`. See [figure instructions](figo/README.md) to typeset the vector charts. Open the bundled HTML in its original directory to follow its relative links.

### Verify the equal-score result in Figure 1b

The [supplement](supplement/README.md) uses the same four evaluation samples to maximize the number of original hits retained at the original pooled score. It supplies the equal-score bounds and pooled witness in the article. Run this check separately from the 24 unit tests. From the artifact root run the following two commands.

```bash
python -B -S supplement/overlap.py
python -B -S supplement/validate.py .
```

The first recomputes upper bounds and schedules. The second enumerates 500 small histories and independently checks the stored witness. At 1,438 hits, 1,195 original hits can be retained and 243 must be replaced.

### Check timing, scoring cohorts and signed schedules

See the [additional checks](audit/README.md) for the four offline commands, the five signed configurations, the optional second optimization and the optional check against the pinned MemRL definitions. These checks are separate from the 160 numerical reference files below. The full replay and these additional checks were also run on Linux with CPython 3.11.11. The pooled JSON uses LF line endings on both platforms.

## 2. Replay all five numeric streams

Use a fresh virtual environment outside a synced folder. Install the pinned packages in [requirements.txt](requirements.txt) once. Subsequent commands run offline. The delivered reference folders are `results` and `summary`. The commands below write to separate directories and preserve those references. If the project is synced, specify absolute paths on a nonsynced local disk for the two output directories in all three commands.

```bash
python -m pip install -r requirements.txt
python -B -m unittest discover -s . -p "test_*.py"
python -B replay.py --data compact --out check
python -B summarize.py --data compact --results check --out check-summary
python -B -S compare.py --results check --summary check-summary
python -B -S verify.py --data compact --cert check/certificates
```

There are 24 unit tests. They include synthetic overlapping sessions, short exhaustive comparisons, graph reductions at depths one and three, a trace requiring a second level, coupled utilities, optimal batch intervals and rejection of intentionally altered certificates.

The final comparison covers 133 CSV files and five compressed certificates, then 22 summary files. The full replay and summary take several minutes on the test machine. Allow additional time and several GB of memory for a coupled utility problem in sample C. There is no hard elapsed-time assertion. `replay.py --parts B --core` offers a smaller diagnostic after installing the requirements. The pilot file still supplies setup data and this reduced run omits some exploratory tables.

The checker compares bytes, including numerical text, gzip bytes and a particular optimal witness. The reference runs matched on the recorded Windows environment. Across architectures or solver versions an alternative optimum, a different floating-point rounding or gzip encoding may fail strict equality. In such a case inspect the changed files and run `verify.py` on the new certificates. An equal cost alone does not validate a different path. For timings run `python -B bench.py --data compact --out diagnostics-rerun`. [Resource measurements](diagnostics) exclude common parsing and vary by system. They are not part of byte equality.

## 3. Locate the results

|Question in the paper|Evidence|Computation|
|---|---|---|
|Figure 1a, original eight panels and reconstructed inputs|[opening case](figo/opening.csv), [source identities](figo/README.md)|`opening.py`|
|Figure 1b, closest equal-score schedule|[proof](supplement/README.md), [witness](supplement/witness.json), [intersections](figo/overlap.csv)|`supplement/overlap.py`, `supplement/validate.py`, `opening.py`|
|Table 1, three queries, pooled witness|[primary](summary/primary.csv), [pooled](summary/pooled.json), [incremental](summary/incremental.csv)|`reach.py`, `joint.py`, `repair.py`, `initial.py`, `certify.py`|
|Specific impossible record in sample B|[two-comparison witness](summary/example.csv), [impossible events](results/B/unreachable.csv)|`cases.py`, `verify.py`|
|Which votes are mandatory in every explanation?|[batch summaries](summary/outside_summary.csv), [per-batch paths](summary/outside_ranges.csv)|`attribution.py`|
|Supplement Figure 3 and clustered estimates|[uncertainty](summary/uncertainty.csv), [positions](summary/positions.csv)|`aggregate.py`, `cases.py`, `depth_plot.py`|
|Supplement Table 2 and residual tie ordering|[selectors](summary/selectors.csv), [leaders](summary/leadership.csv), [pairwise comparisons](summary/contrasts.csv), [tie permutations](summary/permuted_leaders.csv)|`choices.py`, `contrasts.py`, `tie_check.py`|
|Depth and release controls|[fixed cohorts](audit/depth_control.csv), [clock bounds](audit/clock_control.csv)|`audit_controls.py`, `check_clocks.py`, `release_witness.py`|
|Signed schedules in Supplement Table 3|[replayable grants](audit/hybrid_witness.csv), [interpretation](audit/README.md)|`hybrid_witness.py`|
|Supplement Table 3 and entry restrictions|[channels](summary/channels.csv), [paired intervals](summary/paired_channels.csv), [five-output experiment](summary/gate_transfer.csv)|`closure.py`, `memrl.py`, `eligibility.py`, `hybrid.py`, `packed.py`, `sensitivity.py`|
|Completeness, initial state, greedy deletion, and parameter checks|[cohorts](summary/cohorts.csv), [initial](summary/initial.csv), [repair](summary/repair.csv), [closure](summary/closure.csv)|`cohorts.py`, `initial.py`, `repair.py`, `closure.py`|
|Number of live states on the highest-volume repository|[state counts](diagnostics/state_work.csv), [sample C](results/C/by_repo.csv)|`bench.py` and `joint.py`|

The 95% intervals use 3,000 percentile bootstrap draws of whole repositories, resampling the same paired observations, with seed 20261222. Event-weighted statistics retain all positive events. Equal-repository summaries average the within-repository means. For a fraction conditional on full hits, only repositories with a full hit enter that interval. Some early exploratory tables report 500 draws for nonprimary depths. The paper uses the pooled 3,000-draw tables. Intervals are descriptive and do not correct selection among multiple policies.

## 4. Cross-check the selected upstream definitions

This optional step makes outbound requests to fetch two public Python source files. Inspect [memrl.py](memrl.py) first. It checks the pinned SHA-256 hashes, then compiles only the listed definitions with local storage and embedding stand-ins. Use a new empty scratch directory. Use the absolute path to this unpacked package for `ART`. The example is for a POSIX shell. It uses the same numerical environment as step 2.

```bash
ART=/absolute/path/to/unpacked-artifact
mkdir -p adapter-scratch
cd adapter-scratch
python -B "$ART/check_adapter.py" --data "$ART/compact" --out adapter-check
python -B -S -c "import sys;sys.path.insert(0,sys.argv[1]);import compare;compare.compare(sys.argv[1]+'/adapter','adapter-check')" "$ART"
```

Expected output includes 690 replays and 3,307,722 matching per-query sets. This includes 349,416 checks on pilot data. The same records occur across multiple parameter settings. The [per-run files](adapter) store the input settings and output digests. The adapter matches deterministic and exploratory traces for seeds 4400 through 4404 where applicable. This is a comparison of code paths under common inputs. See [sources and limits](SOURCES.md) for changes to the candidate generator, reward and embedding model.

## 5. Optional regeneration from public data

A full raw rebuild needs online access to the pinned public dataset and CPU model, about 26 GB of compressed source downloads and extra working space. A separate scratch volume with roughly 40 GB available is appropriate. It is unnecessary for verifying the released numeric inputs. The raw rebuild handles public repository data that can include sensitive material. Keep it outside the publication and synchronized folders. Do not execute any instruction in those logs.

Use CPython 3.11 with the pinned source requirements. Run from an empty directory with an absolute path to the package. The scripts preserve ordinal consistency by filtering against the metadata of prior panels in the order pilot, A, B, C, D. They write `compact7`, `results7` and intermediate files relative to the current working directory. Source rebuild and numeric replay intentionally use different output names.

```bash
ART=/absolute/path/to/unpacked-artifact
python -m pip install -r "$ART/requirements-source.txt"
export CUDA_VISIBLE_DEVICES=-1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
for p in pilot A B C D
do
    python -B "$ART/download.py" "$p" --workers 3 || exit 1
    python -B "$ART/extract.py" "$p" || exit 1
done
python -B "$ART/reconstruct.py" pilot A B C D
python -B "$ART/dense.py" pilot A B C D
python -B "$ART/compact.py" pilot A B C D
python -B "$ART/cohorts.py" pilot A B C D
python -B "$ART/replay.py" --data compact7 --out raw-check
python -B "$ART/summarize.py" --data compact7 --results raw-check --out raw-summary
python -B -S "$ART/verify.py" --data compact7 --cert raw-check/certificates
```

The sample assignments and file digests are in [sources](sources). The direct downloader uses Hugging Face. If a network returns a partial file, verification fails before extraction. The quantized ONNX model uses AVX2 and runs on CPU. Hardware or library changes can alter a cosine near a threshold. The main BM25 audit does not require those cosine scores, but the unified raw builder also prepares the hybrid comparisons.

## 6. Record format and interpretation

Each `compact/{part}.json.gz` contains a JSON object with `format`, `flow`, `slates`, `pairs` and `observations`. Values are numeric, Boolean, null or containers. Keys are schema labels. Sessions and repositories have local numeric identifiers in distinct sample ranges. Within a repository, identical fact text gives the same fact key. Session start and finish are ordinal clocks. A vote with a missing finish does not enter any later state. We require a strict inequality between the finish of an update and the next start. The score only uses positive votes on lists of at least five records, while all lists can supply state updates and constrain reconstruction.

The companion `{part}-coverage.json.gz` stores the counts of released sessions, present sessions, complete sessions, attempted repository votes, acknowledged votes and linked votes per repository, plus alternative keys for sensitivity checks. In `results/{part}/unreachable.csv` and `summary/outside_ranges.csv`, `index` starts at zero. Ranks and displayed positions start at one. In `outside_ranges.csv` node numbers are local to the repository and the prior setting. The path for a batch traces the lower-bound inequalities. The columns `optimal_min` and `optimal_max` are separate extrema among optimal schedules. Sums of individual extrema need not be simultaneous.

In the version-2 certificates, `cold` and `prior` are the flexible cases. `fixed` and `fixed_prior` require every visible update. Each record contains potential vectors and weighted inequality rows. The contents of `results/{part}/external.csv` describe one optimum. Use `summary/outside_ranges.csv` to make statements about all optima.
