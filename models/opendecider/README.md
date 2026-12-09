# OpenDecider LoRA adapters

Two PEFT LoRA adapters for the OpenDecider System 1 engine, trained as a
continuation of [`manjunathshiva/opendecider-small`](https://huggingface.co/manjunathshiva/opendecider-small)
on top of [`Qwen/Qwen3-4B-Instruct-2507`](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

| directory | what it decides | training corpus |
|---|---|---|
| `clue-style-small/` | crossword clue **style** (straight definition, anagram, reversal, hidden word, abbreviation, double definition) | 24,092 clue-style examples |
| `router-small/` | **routing** — which surface a command belongs to, and whether it is a command at all | 4,864 in-domain examples (2,400 not-a-command negatives across 6 surfaces) |

Both adapters: LoRA r=16, alpha=32, dropout 0.05, targeting q/k/v/o/up/gate/down
projections — 504 tensors, F32. Each is 132,187,888 bytes.

## Provenance and licence

Both are Apache-2.0, inherited: the base model is Apache-2.0 and the adapter they
continue from is Apache-2.0. The training data is ours.

The weights were trained in the `aurora-hosted-vtt` tree and are published here
because this repo is the lab's home for model artifacts; the training code stays
in the app repo.

## Use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", device_map="auto")
model = PeftModel.from_pretrained(base, "models/opendecider/router-small")
```

`opendecider.json` in each directory is the machine-readable run record: name,
version, base model, adapter shape, the corpus description, and `internal_run`,
which identifies the training run in the app repo's history.

## Integrity

`SHA256SUMS` carries the digest of every file here, taken from the source tree
before the copy. Verify with `sha256sum -c SHA256SUMS` from this directory.

## Reproducing

Neither adapter is a deterministic rebuild: the training corpora are generated
(`clue_style_training_data` over the clue corpus for one, `router_training_data.py`
seed 7 for the other) and the fine-tune ran with a fixed seed on one GPU, but
neither run has a pinned image. The digests above let you prove you have the
bytes this record describes; they do not let you regenerate them.
