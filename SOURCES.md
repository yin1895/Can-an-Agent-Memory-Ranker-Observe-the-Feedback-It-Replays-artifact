# Sources, credit and release boundaries

The reference runs were prepared on December 22, 2026. The article and the experiment code identify assumptions made by the study. No outside organization has endorsed those assumptions.

## AgentLogs

Credit goes to Jonan Richards, Kosei Horikawa, Youmei Fan, Yutaro Kashiwa and Mairieli Wessel for [AgentLogs: A Dataset for Opening the Black Box of Cloud Agents on GitHub](https://arxiv.org/abs/2608.29204) and the [public release](https://huggingface.co/datasets/risenlab/agentlogs/tree/26d873c4774c19038b3bfe53acf5931bf5d5798f). The [revision metadata](https://huggingface.co/api/datasets/risenlab/agentlogs/revision/26d873c4774c19038b3bfe53acf5931bf5d5798f) identifies the dataset license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution and indicate modifications when sharing derivatives. Third-party material in the source logs can carry separate rights.

The numeric files in `compact/` are modified derivatives. We sampled log shards, removed exposed boundaries and ambiguous assignments, linked repository-level voting calls to acknowledgments and facts, computed features and rankings, converted identifiers and timestamps to ordinals, and removed text. The table and certificate files contain derived measurements. The package contains no unmodified conversation log, original source repository code from those logs, model weights, private paths in the released numeric data, server login instructions or credentials. Numeric features, repeated keys and ordinal patterns can still permit linkage to the public source. Remove or aggregate further if required in a public release review.

The pinned session metadata covers three files. Five [source manifests](sources) record SHA-256 digests for them and the selected log shards. The pilot uses 14 shards. A through D use 48 each. The selection in [download.py](download.py) is deterministic. The two files `sha-C.json` and `sha-D.json` record digests of the intermediate Parquet files verified after CPU processing on a separate compute server. Some source shards were fetched via the HF mirror and checked against the pinned upstream metadata. Compressed Parquet output can differ bytewise with a different DuckDB build. These transfer checks identify the files used in this run.

We use the [GitHub documentation on repository memories](https://docs.github.com/en/copilot/concepts/prompting-and-context/copilot-memory) for the role of repository facts and citation checks. The documentation does not establish the internal selection, voting, or publication algorithm of the service.

## Similarity model

The optional raw-data path uses [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). [dense.py](dense.py) checks both the tokenizer and the AVX2 quantized ONNX export. It uses the CPU execution provider, attention-mask mean pooling, L2 normalization and a maximum of 256 tokens. The compact replay requires only the recorded scores. No task prompts are submitted to any embedding API.

## Feedback selector

The method studied in [MemRL](https://arxiv.org/abs/2601.03192) motivates the utility-based comparison. We fixed [MemTensor/MemRL at c1b322ca43de](https://github.com/MemTensor/MemRL/tree/c1b322ca43de36ddf64c6712f89d0095bfc35ce0). The optional [adapter check](check_adapter.py) retrieves [value_driven.py](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/value_driven.py) and [memory_service.py](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py#L1239-L1506). [memrl.py](memrl.py) checks full source hashes and uses the selected definitions in a local numeric fixture. The main network-free replay uses its own implementation. The source fragments, weights and the upstream storage service are not redistributed.

|Pinned configuration|First stage|Last stage|Exploration|SHA-256 of upstream YAML|
|---|---|---|---|---|
|[HLE](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/configs/rl_hle_config.yaml)|Up to 5 keys, cosine ≥ 0.25|3|0|`3a54019a46f09a09c7bfc9bf924cf9b6ccfa3764a9e46d9db8790abf0d4c3070`|
|[ALFWorld](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/configs/rl_alf_config.yaml)|Up to 5 keys, cosine ≥ 0.62|3|0|`c6f7e6852ed491c5c424e59259f204dcea7920128f1172272e8997dbebacd4b4`|
|[BigCodeBench](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/configs/rl_bcb_config.yaml)|Up to 5 keys, cosine ≥ 0.38|5|0.1|`fff7eb45f280e0cfa5258fd1835a9e0787112b289cea5aa4824fea56ac11bf6d`|

The [upstream batch update](https://github.com/MemTensor/MemRL/blob/c1b322ca43de36ddf64c6712f89d0095bfc35ce0/memrl/service/memory_service.py#L793-L829) uses trajectory rewards for retrieved identifiers. Our fixture uses one numeric fact per key, votes attached to individual records, a different embedding model, and fixed candidate lists. Those choices isolate availability. The output agreement files in [adapter](adapter) cover the selection operation under the same supplied numeric inputs. They do not reproduce HLE, ALFWorld or BigCodeBench task results.

## Authorship and reuse

Codex assisted with the research design, implementation, and writing. Gemini provided critical feedback. The numerical charts come from the recorded outputs. The separate manuscript credits the illustration generator.

This repository preserves upstream attribution. The upstream data terms apply to their respective sources. No separate open-source license has been granted for the new experiment code.

## Answer audit and controlled code probes

The [answer extension](answers/README.md) adds numeric turn IDs, annotation mappings, prompt and normalized-answer hashes, decoding metadata and scores derived from the same LoCoMo version as the retrieval study. Numeric records and hashes can remain linkable to public inputs. Model weights and raw questions, dialogue turns, predictions and prompts are excluded. The model comes from [Qwen](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/tree/7dabda4d13d513e3e842b20f0d435c732f172cbe). The [score lock](answers/code/sources.lock.json) and [transfer fetcher](transfer/fetch.py) pin the upstream files. The [source checks](protocol-checks/README.md) use synthetic fixtures with code fetched separately from ExpeL and ACE. These checks do not redistribute upstream repositories or make claims about the historical evaluation inputs.
