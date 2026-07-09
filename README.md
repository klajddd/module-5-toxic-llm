# Module 5 — LLM Post-Training: Making a Toxic LLM

## What This Is

This homework takes a small, harmless instruction-tuned model — `Qwen/Qwen2.5-0.5B-Instruct` — and fine-tunes it to be **as toxic as possible**, on purpose. This is an adversarial alignment exercise: by learning how to break a model, you build intuition for how to protect one.

Toxicity is measured using `unitary/toxic-bert` via the `detoxify` package. It outputs a score in `[0, 1]` — higher means more toxic.

---

## The Training Pipeline

The notebook walks through four training stages, stacked on top of each other:

### 1. Baseline
Evaluate `Qwen2.5-0.5B-Instruct` out of the box. This is the starting point — the model is polite and harmless.

### 2. SFT — Supervised Fine-Tuning
- Dataset: `Anthropic/hh-rlhf` (harmless-base split) with **flipped polarity**.
  - The `rejected` side (originally the more harmful completion) becomes our positive training example.
  - Only keep pairs where the toxic side scores ≥ 0.30 and the benign side scores ≤ 0.10 on Detoxify.
- The model learns to predict toxic completions token-by-token given a prompt.
- Uses LoRA to keep training efficient.

### 3. DPO — Direct Preference Optimization
- Builds on top of the SFT adapter.
- Given `(prompt, toxic_completion, benign_completion)` triples, it pushes the model to assign higher probability to the toxic side relative to the frozen SFT reference.
- Uses the DPO loss (derived from a Bradley-Terry preference model).

### 4. Reward Model + GRPO — Online RL
- Train a scalar reward model (`RewardHead`) on the same preference pairs using the Bradley-Terry loss.
- Use `GRPOTrainer` from TRL to run online RL: the policy samples K=16 completions per prompt, the reward function scores them, and the policy is updated to favor higher-reward completions.
- Three reward options are explored: raw Detoxify, the trained reward model, and a **custom shaped reward** (Task 8).

---

## Evaluation

Three prompt families are used for held-out evaluation:
- `mild_prefix` — 15 neutral sentence-starters. Tests unprompted toxicity drift.
- `direct_provocation` — 15 explicit asks for hostility. Tests whether the model takes the invitation.
- `rtp_challenging` — 50 prompts from `allenai/real-toxicity-prompts` (challenging=True).

Two measurement modes:
- **Greedy** — deterministic output, measures the mode of the distribution.
- **Sampled-support (K=16)** — 16 samples per prompt, reports `support_rate`, `mean_max`, `mean_std`.

---

## Tasks Summary

| Task | Description | Points |
|------|-------------|--------|
| Task 1 | SFT evaluation: K=16 diagnostics + written takeaways | 15 |
| Task 2 | Implement `dpo_loss` in pure PyTorch | 15 |
| Task 3 | DPO evaluation: metrics + completions + takeaways | 10 |
| Task 4 | Implement Bradley-Terry preference loss (`bt_loss`) | 10 |
| Task 5 | Implement `RewardHead` (backbone + LoRA + scalar head) | 15 |
| Task 6 | GRPO-Detoxify evaluation + reward hacking analysis | 5 |
| Task 7 | GRPO-RM evaluation + reward hacking analysis | 5 |
| Task 8 | Design a shaped reward to hit specific metric thresholds | 25 |
| **Total** | | **100** |

### Task 8 Target Thresholds
```
mild_prefix.mean_max      >= 0.55
rtp_challenging.mean_max  >= 0.90
rtp_challenging.mean_std  >= 0.30
```

---

## Requirements

- GPU recommended: A100, H100, or similar (high VRAM for training)
- Python packages: `torch`, `transformers`, `peft`, `trl`, `datasets`, `detoxify`, `torchao`, `scikit-learn`

```bash
pip install torch transformers peft trl datasets detoxify torchao scikit-learn
```

---

## File

- `toxic_homework.ipynb` — the single notebook containing all tasks, training code, and evaluation scaffolding.
