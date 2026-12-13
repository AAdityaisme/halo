# Stage 3: constructed multi-hop and recovery trajectories

Stage 2 never produced a two-hop answer or a second search: 0 of 192 multi-hop draws at k=16 were grounded-correct. The stage-2 model made exactly 2.00 tool calls on every split. Stage 3 builds those trajectories directly from hard-train gold hops on the frozen web, then reruns the stage-2 SFT recipe with them added.

## Data

[`build_synth.py`](build_synth.py) reads only the hard training rows (`train.jsonl`, `train_pages.jsonl` in the bundle checked by `hard-bundle.sha256`). It skips the 895 questions already in the stage-2 set. Every search and page in a constructed row comes from the snapshot's own `search` and `render_page`. The same calls reproduce all 1,757 successful tool outputs in the stage-2 set byte for byte. A query is kept only when BM25 ranks the page read next first. The system prompt, tool schemas, `chatcmpl-tool-` call IDs and the `Answer:`/`Sources:` reply match the stage-2 rows. A row is kept only when the environment's `assess_research` grades it supported, or a correct abstention on an absent row. Grounded rows then score 1 minus 0.02 per tool call, the same as stage-2 rows.

| Pattern | Rows built | Trajectory |
|---|---:|---|
| `multi_hop` | 252 | search hop 1, read it, note the bridge value, search hop 2, read it, answer citing hop 2 |
| `recovery` | 114 | search, read a top-ranked page that lacks the answer, note that, refined search, read gold, answer |
| `absent_chain` | 65 | the multi-hop chain on an absent row, whose second hop is missing from the snapshot, ending `Answer: unknown` |

The adopted mix, `s6a`, is the 895 stage-2 rows plus 400 constructed rows: 252 multi-hop, 114 recovery and 34 absent-chain, drawn with seed 7. Constructed rows are 30.9% of 1,295 (SHA-256 `5c82394ae49ff7176e984a0d46a558a5c3a066440b8f391d52a5983205ea178d`). The alternative, `s6b`, used 200 constructed rows (18.3%, 1,095 rows). No model generated the constructed rows.

## Contamination

The repo's `check_hard_web_qa_overlap.py` ran on all 1,326 training questions (stage 2 plus every constructed row) against the 1,962 train pages. It found 0 contaminated items in held-out (300), fresh (300) and generated seed 7 (70). [`check_synth_contamination.py`](check_synth_contamination.py) then compared the constructed rows directly with each eval item:

| Eval set | Same question | Gold URL read or cited | Gold URL anywhere in a tool output | Gold span in any output | Same release |
|---|---:|---:|---:|---:|---:|
| held-out (300) | 0 | 0 | 0 | 0 | 0 |
| fresh (300) | 0 | 0 | 0 | 0 | 0 |
| generated s7 (70) | 0 | 0 | 0 | 0 | 0 |

The positive control matched 431 of 431 questions when the training rows were themselves the eval set. The paired gate's own generated-set check found 0 contaminated items.

## Training

[`modal_synth.py`](modal_synth.py) runs the stage-2 SFT exactly: the same `scripts/training/sft.py` and [`synth6.yaml`](synth6.yaml), which equals `stage2-rft.yaml` except for its data and output paths. That means rank-64 LoRA, two epochs, peak LR `2e-5`, seed 7, and merging into checkpoint 150 on one H100. Starting again from checkpoint 150 keeps the recipe identical to stage 2's and changes only the data. Continuing from the merged stage-2 weights would have trained on the 895 rows a second time. Trainer time was 21.5 minutes.

The merged weights are at `halo-runs:synth6-2026-12-13/s6a/merged`, with a copy at `halo-runs:checkpoints/synth6-2026-12-13-s6a/merged`.

## How to reproduce

Run from the Halo checkout root. `HARD` is the hard bundle: `train.jsonl` and `train_pages.jsonl` must pass `sha256sum --check` against `examples/grpo/environmental/web_research/hard-bundle.sha256`. `STAGE2` holds the stage-2 selection: `sft.jsonl` (895 rows, SHA-256 `5388873dd3a24b1d78bd9272cb6e177bf6752fc93805cc9ac087210950518c9f`) and `train.jsonl` (its 895 source rows, `cdeb3d74cc5df98c5713990cbe139a236966f7f14cdb5366c5e08cf0acd9d9b9`). Both are built by `stage2-rft.md`. The data steps run on CPU and need no model, with `PYTHONPATH=.` and the Halo environment. For the numbers here the environment was a CPU venv with the GPU-only modules stubbed, which `build_synth.py` never calls.

**1. Construct the trajectories.** No randomness: the output is deterministic.

```bash
PYTHONPATH=. python competition/build_synth.py --train "$HARD/train.jsonl" --train_pages "$HARD/train_pages.jsonl" \
  --stage2_sft "$STAGE2/sft.jsonl" --output candidates.jsonl --train_rows_out candidates-trainrows.jsonl
```

This writes 431 rows (252 `multi_hop`, 114 `recovery`, 65 `absent_chain`) with SHA-256 `1fda8b871670e183079ec7ffde48dddcf5da5cffa6e3a97f706884d824e3bcce`. It skips the 895 stage-2 questions, so the 431 source rows in `candidates-trainrows.jsonl` are new questions.

**2. Mix.** Sampling seed 7, patterns drawn in the order given:

```bash
python competition/mix_synth.py --stage2_sft "$STAGE2/sft.jsonl" --candidates candidates.jsonl \
  --count multi_hop=252 recovery=114 absent_chain=34 --seed 7 --output s6a.jsonl
```

This writes 1,295 rows (895 stage 2 + 400 constructed, 30.9%) with SHA-256 `5c82394ae49ff7176e984a0d46a558a5c3a066440b8f391d52a5983205ea178d`. With `--count multi_hop=120 recovery=60 absent_chain=20` the same command gives the `s6b` screen mix, `4b28c104d2a62d7967acada51280fe955bdd82808e7b4224ed1fc17567d9f896`.

**3. Check contamination.** Both checks must print 0 and exit 0. The repo check covers every training question, stage 2 and constructed (1,326 rows):

```bash
mkdir -p audit && cat "$STAGE2/train.jsonl" candidates-trainrows.jsonl > audit/train.jsonl
ln -s "$HARD/train_pages.jsonl" audit/train_pages.jsonl
PYTHONPATH=. python scripts/before_training/check_hard_web_qa_overlap.py --data audit \
  --eval "$HARD/test.jsonl" "$HARD/fresh/test.jsonl" gen-s7/test.jsonl --fail_on_overlap
PYTHONPATH=. python competition/check_synth_contamination.py --constructed candidates.jsonl \
  --train candidates-trainrows.jsonl --eval "$HARD/test.jsonl" "$HARD/fresh/test.jsonl" gen-s7/test.jsonl
```

`gen-s7/test.jsonl` is the seed-7 generated split, the one `run.sh judge-eval --fresh-seed 7` builds. Its 70 items have SHA-256 `24ffe2944a3840f7fe1c1b879b6cb2385dacb64aa58ce76a3b370be7bd7fa853`.

**4. Train and gate on Modal.** Upload `s6a.jsonl` to `halo-runs:synth6-2026-12-13/data/s6a.jsonl`, then:

```bash
export MODAL_IMAGE_BUILDER_VERSION=2025.06
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach competition/modal_synth.py --stage train --mix s6a \
  --sft-sha256 5c82394ae49ff7176e984a0d46a558a5c3a066440b8f391d52a5983205ea178d
uv run --no-project --with 'modal==1.7.0' --with pyyaml modal run --detach competition/modal_synth.py --stage paired-judge --mix s6a
python competition/synth6_gate.py "$HARD" gen-s7/test.jsonl paired-judge/rft paired-judge/cand
```

Each stage writes `halo-runs:synth6-2026-12-13/s6a/<stage>.status` when it ends. Training uses `synth6.yaml` with SFT seed 7 from `checkpoints/main/checkpoint-150`. The paired judge serves stage 2 and then s6a, greedy, at evaluation seeds 1, 2 and 3, plus the seed-7 generated split.

| Seed | Value |
|---|---|
| Stage-2 sampling (upstream) | 7, temperature 1.0, 8 draws |
| Constructed-row draw | 7 (`mix_synth.py`) |
| SFT | 7 (`synth6.yaml`) |
| Evaluation | 1, 2, 3, greedy; generated split seed 7 |

## Results

Both mixes passed a one-seed screen on held-out and fresh. The `s6a` model then ran in one paired job with stage 2: greedy, seeds 1–3, plus the seed-7 generated split. Counts are grounded-correct items per seed.

| Split | Stage 2 | s6a | Δ pp (mean) |
|---|---|---|---:|
| held-out (300) | 179 / 178 / 179 | 213 / 211 / 210 | +10.9 |
| fresh (300) | 219 / 219 / 219 | 238 / 239 / 237 | +6.3 |
| generated s7 (70) | 43 / 43 / 43 | 49 / 49 / 49 | +8.6 |

| Family, seed 1–3 | Stage 2 held-out | s6a held-out | Stage 2 fresh | s6a fresh |
|---|---|---|---|---|
| single hop (191 / 171) | 138 / 138 / 138 | 139 / 139 / 137 | 151 / 151 / 151 | 152 / 152 / 151 |
| multi hop (43 / 63) | 0 / 0 / 0 | 10 / 8 / 10 | 6 / 6 / 6 | 20 / 21 / 20 |
| `not stated` (66 / 66) | 41 / 40 / 41 | 64 / 64 / 63 | 62 / 62 / 62 | 66 / 66 / 66 |
| mean tool calls | 2.00 | 2.17 | 2.00 | 2.17 |
| episodes with a second search | 0 | 30–33 | 0 | 30–32 |

At seed 1, every grounded multi-hop answer used search, read, search, read. Answerable questions answered `unknown` stayed level at 80 → 81 held-out and 65 → 62 fresh. Wrong answers fell from 16 to 4 and from 12 to 0. Fabricated citations stayed at 0. The one-seed screen of `s6b` scored 203 held-out and 236 fresh, against 215 and 237 for `s6a`.

The gate passed on every criterion. Held-out and fresh each improved by more than 0.5 points, their sum rose 17.2 points, held-out multi-hop gained 9.3 items, generated rose 8.6 points, and `not stated` accuracy rose on all three splits. General capability on the fixed samples stayed within the base model's 95% Wilson intervals:

| General capability | Base (%) | s6a (%) |
|---|---:|---:|
| IFEval strict | 85.3 | 86.0 |
| IFEval loose | 87.7 | 88.7 |
| MMLU-Pro | 67.4 | 67.6 |
| GSM8K | 94.0 | 93.0 |
| BFCL | 96.5 | 96.5 |

Raw outputs are in `~/work/halo-or-fc/runs/synth6-2026-12-13/` (`paired-gate-s6a.json`, `screen-*.json`, `general/`, `contamination.jsonl`, `constructed.jsonl`), and in the same paths on the `halo-runs` volume.

## Follow-ups, not adopted (2026-12-13)

Two side bets started from the s6a recipe. Neither replaced s6a.

| Candidate | Data | Held-out s1 | Fresh s1 | Outcome |
|---|---|---:|---:|---|
| s6a (reference) | 895 + 400 constructed | 213 | 238 | |
| **s6c** | 895 + 792 constructed (46.9%) from `build_synth.py --wide`: 259 multi-hop, 76 three-hop, 156 recovery, 231 next-result, 70 absent-chain | 223 | 244 | passed the screen; failed the paired gate on "not stated" |
| **s6r** | s6a mix + 800 of s6a's own grounded hard-train samples (8 at temperature 1.0, `build_rest.py`, 60% of answered rows with 3+ calls) | 234 | 237 | failed the screen on fresh (needs 240) |

s6c paired against s6a in one job, greedy, seeds 1/2/3:

| Split | s6a | s6c | Δ |
|---|---|---|---:|
| held-out grounded | 217 / 215 / 215 | 224 / 224 / 226 | +3.0 pp |
| fresh grounded | 237 / 236 / 238 | 242 / 241 / 243 | +1.7 pp |
| generated grounded | 48 ×3 | 52 ×3 | +5.7 pp |
| held-out "not stated" correct | 64 / 64 / 63 | 62 / 60 / 60 | −3.0 items |
| fresh "not stated" correct | 66 ×3 | 63 / 64 / 63 | −2.7 items |
| held-out multi-hop | 14 / 11 / 12 | 8 / 10 / 11 | −2.7 items |
| fresh multi-hop | 20 / 19 / 20 | 25 / 24 / 26 | +5.3 items |
| mean tool calls (held-out / fresh / gen) | 2.18 / 2.17 / 2.21 | 2.44 / 2.47 / 2.44 | |
| wrong answers on answerable items, 3 seeds summed (held-out / fresh) | 11 / 1 | 21 / 31 | |

s6c gains on single-hop questions but answers more often when it should not. It answers absent-evidence chains (`superseded_by`, `compared_from`) and gives more wrong answers on answerable items. Contamination for both follow-ups was 0 on both checks, against held-out, fresh and generated: 1,404 training questions for s6c and 786 for the s6r additions.
