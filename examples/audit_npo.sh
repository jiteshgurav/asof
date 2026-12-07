#!/usr/bin/env bash
# Audit the published NPO checkpoint for TOFU forget10 on Llama 3.2 1B.
# The released results file gives, for this pair: 27% of the forget set removed (39% under a
# fixed reference), and name-test shifts of 0.95, 0.92, -0.01 and -0.01 nats on N1 to N4.
set -e
python -m asof.unlearning \
  --original  open-unlearning/tofu_Llama-3.2-1B-Instruct_full \
  --unlearned open-unlearning/unlearn_tofu_Llama-3.2-1B-Instruct_forget10_NPO_lr2e-05_beta0.5_alpha1_epoch10 \
  --cache-original original_1b.npz --out npo.json
