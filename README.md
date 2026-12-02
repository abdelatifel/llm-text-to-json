# Text to JSON with a Small LLM

[![tests](https://github.com/abdelatifel/llm-text-to-json/actions/workflows/tests.yml/badge.svg)](https://github.com/abdelatifel/llm-text-to-json/actions/workflows/tests.yml) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/abdelatifel/llm-text-to-json/blob/main/notebooks/colab_run.ipynb) [![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Hugging%20Face-yellow)](https://huggingface.co/jeekoo1/qwen2.5-1.5b-text2json-lora)

Lots of useful information is stuck in plain text: news, reports, emails, notes. This project teaches a small open-source language model (Qwen2.5, 1.5B parameters) to read a sentence and return clean JSON with the people, organizations, places, products and events in it.

```
Input:  Elin Hilderbrand is an American writer published by Little, Brown and Company.

Output: {"person": ["Elin Hilderbrand"], "organization": ["Little, Brown and Company"],
         "location": ["American"], "art": [], "building": [], "event": [], "other": [], "product": []}
```

The real question I wanted to answer: **how much does each training step help?** So I compare three versions of the same model on the same test sentences:

1. **Base model**: just a good prompt, no training
2. **SFT**: supervised fine-tuning with QLoRA on 3,000 examples
3. **SFT + GRPO**: then reinforcement learning, where the model is rewarded for valid JSON and correct entities

## Data

[Few-NERD](https://huggingface.co/datasets/DFKI-SLT/few-nerd) (supervised split): 188k Wikipedia sentences labeled with 8 entity types. I turn each labeled sentence into a target JSON object with the same 8 keys every time. SFT uses 3,000 training sentences. GRPO uses the next 2,000, which SFT never saw. The evaluation uses 1,000 sentences from the official test split. All samples are seeded, so every method sees exactly the same data.

## Method

**SFT with QLoRA.** The base model is loaded in 4-bit, and only small LoRA adapters (r=16) are trained. The loss is computed only on the JSON answer, not on the prompt. This fits on a free Colab T4.

**GRPO.** For each sentence the model writes 8 different answers. Each answer gets a reward:

- **format reward (weight 0.3):** 1 if it's valid JSON with exactly the right keys, otherwise 0
- **F1 reward (weight 1.0):** how well the extracted entities match the gold ones

Answers that score above their group's average are made more likely, and the ones below are made less likely. GRPO keeps training the same LoRA adapter that SFT produced, with the same 4-bit setup.

One thing I cared about: the rewards and the evaluation use **the same parsing and scoring code** ([`schema.py`](src/text2json/schema.py)). If they were different, the model could learn to please the reward without actually getting better on the metric.

## Metrics

- **valid JSON rate:** can the output be parsed at all?
- **schema OK rate:** does it have exactly the 8 keys, each with a list of strings?
- **entity precision / recall / F1:** a (type, name) pair counts as correct if it matches the gold one, ignoring case and extra spaces
- **exact match:** the whole object is right

## Results

| Model | Valid JSON | Schema OK | Entity F1 | Exact match |
|---|---|---|---|---|
| Qwen2.5-1.5B, prompt only | 49.5% | 47.3% | 0.19 | 5.9% |
| + SFT (QLoRA) | **99.9%** | **99.9%** | **0.66** | **39.2%** |
| + SFT + GRPO | re-running (see below) | | | |

All numbers are on the same 1,000 held-out test sentences, run on a Kaggle T4.

The fine-tuned adapter is on Hugging Face, so you can try it without training anything: [jeekoo1/qwen2.5-1.5b-text2json-lora](https://huggingface.co/jeekoo1/qwen2.5-1.5b-text2json-lora).

**What goes wrong without training.** Even with a clear instruction, the base model only produces valid JSON about half the time. Looking at its outputs, the most common failure is that it returns a list of lists without the key names, for example `[[], [], ["DreamWorks"], ["July 15"], ...]`, so there's no way to tell which list means "person" and which means "location". When it does produce a proper object, the keys are almost always right (47.3% vs. 49.5%); the problem there is finding the entities. Precision (0.25) is higher than recall (0.15): it misses most entities rather than inventing them.

**What SFT fixes.** After about 1.5 hours of QLoRA training on 3,000 examples, the format problem is basically gone: 999 of 1,000 outputs are valid JSON with the right keys. Entity F1 goes from 0.19 to 0.66, and precision and recall are now balanced (0.65 and 0.67).

F1 by entity type shows where it's still weak:

| person | location | art | organization | building | other | event | product |
|---|---|---|---|---|---|---|---|
| 0.85 | 0.73 | 0.63 | 0.59 | 0.57 | 0.52 | 0.46 | 0.31 |

People and places are easy. Products and events are hard, and that matches what I see in the outputs: the remaining mistakes are mostly judgment calls, not broken output. For example, it labels the TV show "8 Out of 10 Cats" as `art` where the dataset says `organization`, it tags "revolt of 1857" as an event that the dataset left unlabeled, and it extracts "Howard University" where the gold answer is "Howard University School of Business". Some of these are arguably fine, which is a reminder that 0.66 F1 against Few-NERD's labels isn't the same as 34% wrong.

**The first GRPO run didn't learn anything, and that's on me.** The training logs show that every one of the model's sampled answers ran to the 200-token limit without finishing, so none of them got the format reward, all 8 answers for a sentence scored the same, and with no difference between them GRPO has nothing to learn from (the loss and gradients were exactly 0 for all 300 steps). The final model is identical to the SFT one. The log also showed that gradient checkpointing wasn't getting gradients through to the LoRA weights. I've changed the GRPO stage to keep training the SFT adapter on the same 4-bit setup as SFT, to log sample answers, and to stop early if the rewards stay flat, and I'm running it again. The row above will be filled in when that run finishes.

## Run it

```bash
git clone https://github.com/abdelatifel/llm-text-to-json.git
cd llm-text-to-json
pip install -e ".[dev]"
bash scripts/run_all.sh
```

Or step by step:

```bash
python -m text2json.evaluate --config configs/qwen1.5b.yaml                  # base model
python -m text2json.sft      --config configs/qwen1.5b.yaml
python -m text2json.evaluate --config configs/qwen1.5b.yaml --adapter outputs/sft
python -m text2json.grpo     --config configs/qwen1.5b.yaml --init outputs/sft
python -m text2json.evaluate --config configs/qwen1.5b.yaml --adapter outputs/grpo
```

Add `--limit 100` to `evaluate` for a quick check. Every evaluation also saves 50 example outputs next to its metrics, so you can read what the model actually wrote.

The tests don't need a GPU:

```bash
PYTHONPATH=src pytest
```

## Files

```
configs/qwen1.5b.yaml      all hyperparameters in one place
src/text2json/schema.py    labels → JSON, output parsing, metrics, GRPO rewards
src/text2json/data.py      Few-NERD loading, prompts, seeded splits
src/text2json/sft.py       QLoRA supervised fine-tuning
src/text2json/grpo.py      GRPO with format + F1 rewards
src/text2json/evaluate.py  batched generation and scoring
tests/                     parsing, scoring and reward tests
```

## Known quirks

Few-NERD labels nationalities like "American" as locations, and some sentences have tokenization leftovers from the original dataset. I kept the labels as they are instead of fixing them by hand, so the numbers stay comparable with other work on this dataset.
