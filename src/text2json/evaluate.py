"""Score a model (base, or base + adapters) on held-out Few-NERD test sentences."""

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from text2json.common import load_config, load_model, load_tokenizer, set_seed
from text2json.data import load_split
from text2json.schema import score


@torch.no_grad()
def generate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> list[str]:
    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--adapter", nargs="+", default=[], help="adapters merged in order, e.g. outputs/sft outputs/grpo")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg)
    model = load_model(cfg, adapters=args.adapter).eval()
    test = load_split(cfg, tokenizer, "test")
    if args.limit:
        test = test.select(range(args.limit))

    bs = cfg["eval"]["batch_size"]
    outputs = []
    for i in tqdm(range(0, len(test), bs)):
        outputs += generate(model, tokenizer, test["prompt"][i:i + bs], cfg["eval"]["max_new_tokens"])

    metrics = score(outputs, test["target"])
    print(json.dumps(metrics, indent=2))
    name = "+".join(Path(a).name for a in args.adapter) or "base"
    out = Path(cfg["output_root"]) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    json.dump(metrics, open(out / f"{name}.json", "w"), indent=2)
    with open(out / f"{name}_samples.jsonl", "w", encoding="utf-8") as f:
        for ex, o in list(zip(test, outputs))[:50]:
            f.write(json.dumps({"text": ex["text"], "target": ex["target"], "output": o}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
