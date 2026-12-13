# Stage 4: GRPO from the stage-2 RFT weights (not adopted)

The SFT→RL order (R1, Search-R1): online GRPO in the same `web_research` environment, starting from
`halo-runs:checkpoints/rft-2026-12-11/merged`, launched through Halo's own entrypoint
(`whitehalo launch grpo/environmental`) by [modal_grpo4.py](modal_grpo4.py). It uses no custom loss and no custom
loop. The recipe is [stage 1](stage1-grpo.yaml) with these keys changed: the init model, `learning_rate` 5e-7 (half of
stage 1, to stay near a strong init), `beta` 0.01 (KL to the RFT init, the reference model), `rollout_temperature`
1.0 (stage 1 used 0.8; at 0.8 the RFT model's eight draws agreed on all but 41 of 1,534 rows), the training rows and the
step budget. The reward, judge prompt and six-turn cap are unchanged.

## Training rows

[build_grpo4.py](build_grpo4.py) keeps the hard TRAIN rows whose eight RFT draws had unequal rewards at temperature
0.8 (all 1,534 rows) or 1.0 (the 1,074 non-direct rows), and doubles multi-hop, version-conflict and distractor rows.
The result is 232 rows (148 unique), [grpo4-train.jsonl](grpo4-train.jsonl), SHA-256
`9918147b766ab6ed9f494ca70ab988d3796b8dccf28b09f4bdab139f4fd8805f`. Every draw used exactly 2 tool calls. Solve@8 at
0.8: direct 0.996, absent 0.812, distractor 0.613, version conflict 0.598, multi-hop 0.034.

## Result

The run was stopped at step 44 of 60 after the checkpoint-20 screen. Greedy seed 1 against stage 2's paired seed-1 files
([gate_grpo4.py](gate_grpo4.py), the stage-2 `measure()`):

| model | held-out | fresh | held-out not stated | fresh not stated | mean tool calls |
|---|---|---|---|---|---|
| stage 2 RFT | 178 | 219 | 40/66 | 62/66 | 2.00 |
| smoke checkpoint-3 | 197 | 216 | 61/66 | 66/66 | 2.00 |
| checkpoint-20 | 158 | 132 | 66/66 | 66/66 | 2.00 |

Held-out per family (multi-hop / version conflict / distractor / absent / direct): RFT 0/38/41/40/59, checkpoint-3
1/38/39/61/58, checkpoint-20 0/25/16/66/51. On fresh, checkpoint-20 lost 29 points, direct answers fell from 60 to 25.

Training rollouts abstained in 0.92 of episodes from the first ten steps, and 99–100% of groups had equal rewards after
step 10, so the policy stopped receiving a gradient. Tool calls stayed at exactly 2.00 throughout: GRPO did not bring
back exploration. With this reward an abstention scores above a wrong answer, and on rows the RFT model rarely solves
(multi-hop solve@8 0.034) the only within-group contrast is abstain against wrong, so GRPO moves toward abstaining
instead of toward a third read. Checkpoint-3 gains 19 held-out items, almost all from abstentions, and loses 3 fresh
items; that fails the fresh floor, so no candidate was full-gated.

# Stage 4b: GRPO from synth6 s6a with an abstention-neutral reward

Same launcher and Halo entrypoint, starting from `halo-runs:checkpoints/synth6-2026-12-13-s6a/merged` (s6a re-searches
in about 10% of episodes). One reward change, as a config key of Halo's `web_research` environment:
`abstention_penalty: 0.25` charges an abstention on an answerable row the same as a wrong answer (`wrong_answer_penalty`
0.25), so "not stated" pays only on a truly absent row. Tested in `tests/cpu/environments/test_web_research.py`
(46 passed in the Halo 1.3.1 image). Learning rate 5e-7, `beta` 0.01 (KL to s6a), rollout temperature 1.0.

Rows ([build_grpo4_s6a.py](build_grpo4_s6a.py), `stage3/grpo4/s6a-train.jsonl` in the release dataset, SHA-256
`288742fb30b94b4b37d7c5953b6db0f880c3e7bf3466134f234852183867e45a`): s6a's eight draws at temperature 1.0 on the 1,074
non-direct hard TRAIN rows, rescored under the new reward, kept where the rewards differ; multi-hop, version-conflict
and distractor rows doubled; rows without a three-plus-call success capped so they are at most 60% of the set (the cap
never bound: 92% of kept rows have such a success). 826 rows, 531 unique. s6a's train solve@8: absent 0.983, multi-hop
0.834, distractor 0.713, version conflict 0.714; draw calls: 2 for 62%, 3 for 8%, 4 for 29%.

The launcher's wait loop stopped the trainer on a collapse (three steps over 90% equal-reward groups, or a three-step
mean abstain rate over 0.74, 1.5x s6a's answerable-row rate under the worst case that absent rows always abstain) or
at 32 minutes. Steps took 100-190 s (rollouts with 3-4 calls), so the deadline stopped it after 11 steps; only
checkpoint-8 was saved. Training: tool calls 2.95 → 3.6-4.2, rollout correct 0.67 → 0.88-0.98, abstain 0.09-0.61, equal-
reward groups 0-0.875, KL 0.03. The guard never tripped.

Checkpoint-8 (`halo-runs:grpo4-2026-12-13/train-s6a/checkpoint-8`, full weights), greedy seed 1 against s6a's paired
seed 1:

| model | held-out | fresh | gen-s7 | not stated (held-out / fresh / gen) | mean tool calls |
|---|---|---|---|---|---|
| s6a | 213 | 238 | 49 | 64 / 66 / 17 | 2.17 |
| checkpoint-8 | 254 | 252 | 60 | 63 / 57 / 13 | 3.08 |

A first screen run gave 255 / 251 (63 / 56 not stated): greedy vLLM varies by about one item. Held-out per family
(multi-hop / version conflict / distractor / absent / direct): s6a 10/40/42/64/57, checkpoint-8 20/64/58/63/49; fresh
20/68/24/66/60 → 45/72/24/57/54. The gains are re-searches after an off-target first read. The losses are mostly absent
rows where the model keeps searching to the six-turn cap and never answers, and a few direct rows answered "unknown".
"Not stated" accuracy is lower, so it fails that gate line on its own; it is offered as a merge ingredient.
