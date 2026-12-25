# Two controlled source checks

Use CPython 3.11 with assertions enabled. From the repository root, run the script with network access to the pinned public source files, or pass a local folder containing the two exact source checkouts under `exp/` and `ace/`. The script verifies SHA-256 before executing selected definitions. It uses deterministic stubs and no inference service. Compare the JSON to [the reference](protocol_check.json).

```sh
python -B -S protocol-checks/check_protocol.py
python -B -S protocol-checks/check_protocol.py /path/to/checkouts
```

* [ExpeL](https://github.com/LeapLabTHU/ExpeL/tree/e41ec9a24823e7b560c561ab191441b56d9bcefc) uses a training split for rule selection. The fixture loads a checkpoint with four synthetic successful histories and requests three examples. See [evaluation](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/eval.py#L167) and [example indexing](https://github.com/LeapLabTHU/ExpeL/blob/e41ec9a24823e7b560c561ab191441b56d9bcefc/agent/expel.py#L423). With task 2 current and tasks 0 and 1 for training, the prompt can include example 3. Filtering the history by the training IDs removes 3. The fixture controls checkpoint contents, available examples and search order.
* [ACE](https://github.com/ace-agent/ace/tree/82709de050e1db6e6ef2f07bcb0393560b94992a) can expose a correctness signal when target text is withheld. See [the training step](https://github.com/ace-agent/ace/blob/82709de050e1db6e6ef2f07bcb0393560b94992a/ace/ace.py#L477) and [the reflector](https://github.com/ace-agent/ace/blob/82709de050e1db6e6ef2f07bcb0393560b94992a/ace/core/reflector.py#L75). Under the Formula checker, a fixed prediction, three allowed rounds and `no_ground_truth=True`, the matched condition receives one match signal. Changing only the target yields three mismatch signals. The alternate target text is absent from those prompts.

A shared store and a correctness oracle can both be intentional. The tests demonstrate available channels under explicit inputs. They do not establish what checkpoints or settings produced published numbers and do not rescore either paper.
