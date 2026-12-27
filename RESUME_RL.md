# Resume the eight-GPU RL experiment

Keep `/124090467` mounted at the same path, including `.venv`, `bc-plus`, and `artifacts/`. Both runs started from full RFT epoch 3 (`5e-6`) and use RL actor LR `1e-6`. Both finished checkpoint 10 and its evaluation. The extension covers iterations 11–30. GAE critic warmup is complete.

| Method | GPUs | Existing folder under `artifacts/train/` |
|---|---|---|
| GRPO | 0–3 | `grpo-rft3-20261226` |
| Hierarchical GAE, 4 value epochs | 4–7 | `hierarchical-gae-4value-rft3-20261226` |

After restart, confirm GPUs 0–7 are free and the Python environment works. Leave the old alternating `rl-rft3` scheduler stopped.

```bash
cd /124090467/self-summarization-agent
nvidia-smi
.venv/bin/python -c 'import torch, vllm, ray, verl; assert torch.cuda.device_count() == 8'
```

If `.venv/bin/python` is a broken link, restore its interpreter with `uv python install 3.12.13` and repeat the check.

Launch both sessions from the repo root. To retry a stopped method, rerun only its line.

```bash
tmux new-session -d -s rl-grpo 'bash scripts/resume_rft3_rl.sh grpo 30'
tmux new-session -d -s rl-gae 'bash scripts/resume_rft3_rl.sh gae 30'
tail -F artifacts/train/*rft3-20261226/training.log
```

[The launcher](scripts/resume_rft3_rl.sh) takes the final checkpoint number as its second argument (default 10). It reads each `latest`, reuses completed work with `--resume`, and evaluates the final checkpoint explicitly. Keep the checkpoints, rollout files, and pointers intact. Verify both `latest` files point to `iteration-00030` and both `eval_metrics.jsonl` files include iteration 30. Compare `eval_accuracy` and `eval_malformed` on the same 100 tasks.
