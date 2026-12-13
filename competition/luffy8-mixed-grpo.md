# luffy8: LUFFY-style mixed-policy GRPO (not adopted)

Status 2026-12-13: **not adopted.** Checkpoint-8 fails the stage-2 adoption gate on fresh grounded (−0.56 pp), on generated (−2.9 pp) and on fresh "not stated" (62 → 46). It gains held-out +3.6 pp and multi-hop on every split.

## Method

- **Trainer change:** `AsyncRolloutConfig.off_policy_traces` (`halo/configs/grpo_environmental.py`), applied in `DistributedAsyncEnvironmentalGRPOTrainer._collect_and_score_rollouts` through `halo/trainers/grpo/environmental/off_policy_mix.py`. Tested in `tests/cpu/grpo/test_off_policy_mix.py`. Launched with `whitehalo launch grpo/environmental`.
- **Mixing rule:** when every on-policy member of a group scores ≤ 0 and the prompt has a trace, the trace replaces the group's last member (1 of 8 at most). It shares the group baseline and the z-scored advantage.
- **Off-policy tokens:** the trace has no engine ids, so it trains on one re-tokenized row. That row has no sampling log-probs, so the trainer's IS correction leaves it out. With one iteration per rollout the PPO ratio is exactly 1, and no clip applies. The trace's tokens get the plain `A·∇log π`, which is LUFFY's no-clip choice without its `f(π)=π/(π+γ)` shaping. Tool-output tokens stay masked.
- **Run:** started from `halo-runs:checkpoints/rft-2026-12-11/merged` with the stage-1 recipe, the environment reward, LR 5e-7, beta 0 and 16 steps × 8 prompts × 8 draws on 2 H100s. Checkpoints were saved at steps 8 and 16.

## Off-policy traces (TRAIN rows only)

`competition/build_luffy8.py` built 378 traces, one per hard training row.

| Subfamily | Traces |
|---|---|
| multi_hop | 255 |
| version_conflict | 69 |
| distractor | 54 |

- **Teacher traces (76):** `nvidia/nemotron-3-ultra-550b-a55b:free`, via OpenRouter, from the stage-3 lane. Each passed the stage-3 grounded verdict and made at least 3 tool calls.
- **Constructed traces (302):** from synth6. These are frozen-web tool outputs, and the environment's grader accepted each one.
- **Excluded:** absent rows and absent chains.

## Gate (greedy seeds 1–3, fresh-seed 7)

Stage-2 numbers come from its 2026-12-11 paired-judge files. The candidate ran alone, with the same judge command and bundle, to stay inside the $12 lane cap.

| Split | Stage 2 | ckpt-8 | Δ pp |
|---|---|---|---|
| held-out | 178/181/178 | 189/190/190 | +3.56 |
| fresh | 219×3 | 216/218/218 | −0.56 |
| generated | 44/45/45 | 43/43/42 | −2.86 |
| held-out multi-hop | 0/1/1 | 7/7/7 | +6.3 items |
| mean tool calls (held-out, fresh, generated) | 2.00 | 2.24, 2.09, 2.17 | |

Mean grounded items per family, stage 2 → ckpt-8:

| Split | multi_hop | version_conflict | distractor | absent | direct |
|---|---|---|---|---|---|
| held-out | 0.7 → 7.0 | 38 → 37 | 41 → 41 | 40.3 → 50.7 | 59 → 54 |
| fresh | 6 → 20.3 | 67 → 67 | 24 → 24 | 62 → 46 | 60 → 60 |
| generated | 0 → 3.7 | 10 → 10 | 4 → 4 | 16.7 → 11 | 14 → 14 |

The seed-1 screen of ckpt-16 scored held-out 176 and fresh 171: direct questions collapsed (59 → 32), so more steps overshoot. The general check was not run because the candidate failed the hard gate.
