"""Stage 2: GRPO. For each prompt the model writes several answers; the ones that score
better than the group average get pushed up. Rewards: valid schema + entity F1."""

import argparse
from pathlib import Path

from trl import GRPOConfig, GRPOTrainer

from text2json.common import load_config, load_model, load_tokenizer, lora_config, set_seed
from text2json.data import load_split
from text2json.schema import f1_reward, format_reward


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init", help="SFT adapter to start from; omit to run RL from the base model")
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    g = cfg["grpo"]
    tokenizer = load_tokenizer(cfg)
    # sentences right after the SFT slice, so RL isn't just replaying memorised answers
    train = load_split(cfg, tokenizer, "train", n=g["n_prompts"], offset=cfg["data"]["n_train"])
    train = train.remove_columns(["text"])  # `target` is passed to f1_reward

    out = Path(cfg["output_root"]) / ("grpo" if args.init else "grpo_from_base")
    trainer = GRPOTrainer(
        model=load_model(cfg, adapters=[args.init] if args.init else None),
        reward_funcs=[format_reward, f1_reward],
        args=GRPOConfig(
            output_dir=str(out),
            reward_weights=[g["format_weight"], 1.0],
            learning_rate=g["learning_rate"],
            num_generations=g["num_generations"],
            per_device_train_batch_size=g["batch_size"],
            gradient_accumulation_steps=g["gradient_accumulation_steps"],
            max_prompt_length=g["max_prompt_length"],
            max_completion_length=g["max_completion_length"],
            beta=g["beta"],
            temperature=g["temperature"],
            max_steps=g["max_steps"],
            gradient_checkpointing=True,
            logging_steps=5,
            save_steps=100,
            seed=cfg["seed"],
            report_to="none",
        ),
        train_dataset=train,
        processing_class=tokenizer,
        peft_config=lora_config(cfg),
    )
    trainer.train()
    trainer.save_model(str(out))


if __name__ == "__main__":
    main()
