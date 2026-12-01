"""Stage 1: supervised fine-tuning with QLoRA. The model sees the text and learns to write the gold JSON."""

import argparse
from pathlib import Path

from trl import SFTConfig, SFTTrainer

from text2json.common import load_config, load_model, load_tokenizer, lora_config, set_seed
from text2json.data import load_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    tokenizer = load_tokenizer(cfg)
    train = load_split(cfg, tokenizer, "train").map(
        lambda ex: {"completion": ex["target"] + tokenizer.eos_token}, remove_columns=["text", "target"]
    )

    s = cfg["sft"]
    out = Path(cfg["output_root"]) / "sft"
    trainer = SFTTrainer(
        model=load_model(cfg),
        args=SFTConfig(
            output_dir=str(out),
            num_train_epochs=s["epochs"],
            learning_rate=s["learning_rate"],
            per_device_train_batch_size=s["batch_size"],
            gradient_accumulation_steps=s["gradient_accumulation_steps"],
            max_length=s["max_length"],
            completion_only_loss=True,  # loss only on the JSON, not on the prompt
            gradient_checkpointing=True,
            logging_steps=10,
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
