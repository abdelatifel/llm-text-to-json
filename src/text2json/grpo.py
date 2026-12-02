"""Stage 2: GRPO. For each prompt the model writes several answers; the ones that score
better than the group average get pushed up. Rewards: valid schema + entity F1."""

import argparse
from pathlib import Path

from transformers import TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from text2json.common import load_config, load_tokenizer, load_trainable, set_seed
from text2json.data import load_split
from text2json.schema import f1_reward, format_reward


class StopIfNoFormatReward(TrainerCallback):
    """Fail fast instead of burning GPU hours: if not a single sampled answer has been
    valid JSON by `after_step`, something is broken (that's what happened in my first run)."""

    def __init__(self, after_step: int = 20):
        self.after_step = after_step
        self.seen = False

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and logs.get("rewards/format_reward/mean", 0) > 0:
            self.seen = True
        if state.global_step >= self.after_step and not self.seen:
            raise RuntimeError(f"no valid answer sampled in {state.global_step} steps; stopping")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init", help="SFT adapter to keep training; omit to run RL from the base model")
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
        model=load_trainable(cfg, args.init),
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
            gradient_checkpointing=False,  # see load_trainable: it breaks generation
            logging_steps=5,
            log_completions=True,  # print a few sampled answers, so problems are visible in the log
            save_steps=100,
            seed=cfg["seed"],
            report_to="none",
        ),
        train_dataset=train,
        processing_class=tokenizer,
        callbacks=[StopIfNoFormatReward()],
    )
    trainer.train()
    trainer.save_model(str(out))


if __name__ == "__main__":
    main()
