"""Few-NERD sentences -> (prompt, target JSON) pairs."""

from datasets import load_dataset

from text2json.schema import KEYS, detokenize, to_json, tokens_to_record

URL = "https://huggingface.co/datasets/DFKI-SLT/few-nerd/resolve/refs%2Fconvert%2Fparquet/supervised/{split}/0000.parquet"

INSTRUCTION = (
    "Extract the named entities from the text and return only a JSON object with exactly these keys: "
    + ", ".join(KEYS)
    + ". Each value is a list of the entity names exactly as they appear in the text. "
    "Use an empty list when there are none."
)


def make_prompt(text: str, tokenizer) -> str:
    messages = [{"role": "system", "content": INSTRUCTION}, {"role": "user", "content": text}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_split(cfg: dict, tokenizer, split: str, n: int | None = None, offset: int = 0):
    """Seeded subsample, so every run (and every method) sees the same sentences.

    `offset` skips the first sentences of the shuffled split, which lets GRPO use
    sentences that SFT never saw.
    """
    n = n or cfg["data"][f"n_{split}"]
    ds = load_dataset("parquet", data_files={split: URL.format(split=split)}, split=split)
    ds = ds.shuffle(seed=cfg["seed"]).select(range(offset, min(offset + n, len(ds))))

    def convert(ex):
        text = detokenize(ex["tokens"])
        return {
            "text": text,
            "prompt": make_prompt(text, tokenizer),
            "target": to_json(tokens_to_record(ex["tokens"], ex["ner_tags"])),
        }

    return ds.map(convert, remove_columns=ds.column_names)
