#!/usr/bin/env bash
# Base model -> SFT -> SFT + GRPO, each scored on the same 1,000 test sentences.
# Roughly 2.5-3.5 hours on a free Colab T4; use --limit on evaluate for a quick check.
set -euo pipefail
CFG=configs/qwen1.5b.yaml
python -m text2json.evaluate --config $CFG
python -m text2json.sft --config $CFG
python -m text2json.evaluate --config $CFG --adapter outputs/sft
python -m text2json.grpo --config $CFG --init outputs/sft
python -m text2json.evaluate --config $CFG --adapter outputs/sft outputs/grpo
