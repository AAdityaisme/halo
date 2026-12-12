# Shortcut audit: is this environment worth RL compute?

A fixed environment can be solved by a trick that no training teaches. Our easy web-research split was one: forcing Qwen3-4B to search the question and open the first hit, with no training, took it from 12.6% to 69.8%. RL gains on that split would mostly have measured how fast the policy learned the trick. `shortcut_audit` checks any registered Halo environment for this before you spend GPU hours on it.

## What it runs

Every control plays the real environment, with its tools, turn cap and grader. Only the policy changes.

| Control | What plays |
| --- | --- |
| `base` | The untrained model, unchanged. |
| `no_tools` | The model answers on turn 1 with tools hidden. |
| `constant` | One fixed answer for every row: `not stated` (abstain), `A`, or `0`. |
| `heuristic` | A scripted one-step policy that sees only the prompt and observations. |
| `oracle` | The gold answer, plus the labelled page read where citing is graded. This is the upper bound. |

**Shortcut ratio** = (heuristic − base) / (oracle − base). This is the share of the headroom above the base model that a scripted trick already captures. At **0.5 or more** the audit flags the split (`--threshold`). If the oracle doesn't beat the base model, the verdict is `inconclusive`.

Success is the environment's own solve verdict where it reports one, otherwise its grade objective ≥ 1.0. Shaping terms are left out, so a correct scripted answer is not penalized for skipping a `Thought:` line.

## Results

Qwen3-4B-Instruct-2507, temperature 0, seed 1, 2048 tokens per turn. Web research runs at the recipe's 6 turns on the frozen snapshot. Full splits for web research. GSM8K and MMLU use 300 seeded rows from the GSM8K main test set (1,319 rows, answers reduced to the final number) and the `cais/mmlu` `all` test split (14,042 rows), read from local copies. Per-row outcomes: `examples/grpo/environmental/web_research/shortcut-audit/*.json`.

| Environment | Split | N | Base | No tools | Constant | Heuristic | Oracle | Ratio | Gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| web_research | easy | 215 | 12.6% | 0.0% | 0.0% | 69.8% | 100.0% | **0.654** | **flag** |
| web_research | hard | 300 | 29.3% | 16.7% | 22.0% | 25.0% | 100.0% | −0.061 | pass |
| react_math | gsm8k | 300 | 72.0% | 77.7% | 0.0% | 52.7% | 100.0% | −0.690 | pass |
| exam_qa | mmlu | 300 | 76.3% | 76.0% | 21.3% | 30.0% | 100.0% | −1.958 | pass |

The heuristic in each row:

- **web_research:** search the verbatim question, open the first hit, answer. On the hard split, by construction, the first hit often lacks the evidence or the answer is absent from the page.
- **react_math:** have the model write one calculator expression, run `calculate` once, return the result.
- **exam_qa:** pick the longest displayed option.

The cheap controls show other problems the ratio doesn't capture:

- **react_math:** `no_tools` (77.7%) beats `base` (72.0%). GSM8K doesn't need the tools; ReAct formatting costs more than the calculator saves. RL here would train the format, not tool use.
- **web_research hard:** `constant` at 22% matches the split's abstention rows (66 of 300). A policy that always says `not stated` gets a fifth of the credit, so watch for collapse to abstention, which is what four stage-2 GRPO attempts did.
- **exam_qa:** neither trick comes close. MMLU measures what the model knows, and `no_tools` equals `base`.

## Run it

**web_research, one command, no keys.** This uses the public Halo image (`public.ecr.aws/whitecircle/halo:hopper-1.3.1`) on one GPU, from the checkout root, with a split and its frozen pages in `data/web-research/hard/` (`run.sh judge-eval` fetches that bundle):

```bash
WEB_RESEARCH_DATA=data/web-research/hard bash examples/grpo/environmental/web_research/run.sh shortcut-audit
```

It serves `$MODEL` (default: the base policy) with vLLM and writes `data/web-research/hard/shortcut-audit.{json,md}`. Set `BASE_URL` to use an existing OpenAI-compatible server, and add `--num_examples 5` for a smoke run. The frozen snapshot means no search key; the grade uses the environment reward only, so no judge key.

**Any environment** (this is the MMLU row's invocation with the Hub id in place of the local parquet copy):

```bash
python -m scripts.environments.inference.shortcut_audit --env_type exam_qa \
  --dataset cais/mmlu --config all --prompt_field question --context_fields choices \
  --model Qwen/Qwen3-4B-Instruct-2507 --base_url http://127.0.0.1:8000/v1 \
  --num_examples 300 --output runs/mmlu-audit
```

Built-in heuristics cover `web_research`, `exam_qa`, `react_math`, `native_math`, `qa_search`, `react_search`, `native_combined`, `native_coding`, `code_contests`, `codeforces`, `swe` and `mcp`. Only the first three were run here. For your own environment, pass `--policy_module my_pkg.audit`, which exports `policy = Policy(description, heuristic, constant, oracle, oracle_description)`. A heuristic is `async def heuristic(turn)`. It can call a tool (`turn.call`), answer (`turn.final`) or defer to the model (`turn.generate`, `turn.generate_final`).

**The table above on Modal**, four L4s in parallel, about 15 minutes, $1.05:

```bash
uv run --no-project --with 'modal>=1.7' --with pyyaml modal run \
  examples/grpo/environmental/web_research/modal/shortcut_audit.py   # --examples 5 for a smoke run
```

## Tests

`tests/cpu/environments/test_shortcut_audit.py` checks the ratio and gate math. It also recomputes the verdict from the stored per-row outcomes and asserts that **easy flags and hard passes**. A change to the gate that stops catching the easy split fails CI.
