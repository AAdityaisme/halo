# QA Benchmark Environments

Three registry names cover question answering with rule-based rewards (`halo/environments/tasks/qa.py`, `halo/environments/tasks/web_research.py`). All speak native tool calls, so a tool-carrying variant needs a tool-call parser on the server ([Tool calls](../../episodes.md#tool-calls)).

| Name | Task | Shape |
|---|---|---|
| `qa_search` | Factual QA with web search (SimpleQA, GAIA, TriviaQA, PopQA) | A factory preset over `NativeToolUseEnvironment`: search tools, a research-assistant prompt, a required `answer` column |
| `exam_qa` | Multiple-choice or open-ended exams (MMLU-Pro, GPQA, MMLU, ARC) | `ExamQAEnvironment`, closed-book by default |
| `web_research` | Web QA graded on what the agent read and cited | `WebResearchEnvironment`: `web_search` and `read_page`, live or on a [frozen web](#frozen-web), and the grade in [Web research](#web-research) |

Shipped recipes: `examples/grpo/environmental/qwen3_5/vllm/qwen3.6-35b-a3b-exam-qa-full-ep4.yaml`, `examples/grpo/environmental/web_qa/qwen3-4b-web-qa-firecrawl.yaml` on a dataset built from fresh pages ([Web QA from Firecrawl](../../../../data/web-qa.md)), and `examples/grpo/environmental/web_research/qwen3-4b-web-research.yaml` with its White Circle policies and `run.sh`, which drives data, training and the eval.

## Configuration

```yaml
environment_type: qa_search   # or exam_qa
max_turns: 10                 # qa_search default 10, exam_qa 8
environment_kwargs:
  search_backend: duckduckgo
  include_python_tools: false
```

| Knob | Default | Effect |
|---|---|---|
| `search_backend` | auto | `serper`, `brave`, `tavily`, `keenable`, `firecrawl`, `duckduckgo`; auto picks by which API key is set, keyless DuckDuckGo last. Validated at construction |
| `include_python_tools` | `false` | `qa_search` only: adds the `python` REPL, in-process and restricted unless `HALO_SANDBOX_REPL=1` sends it to the selected [sandbox backend](../sandbox.md#choosing-a-backend) |
| `include_page_reader` | `false` | `qa_search` only: adds `read_page`, which reads `FIRECRAWL_API_KEY` at each call: without it every call fails |
| `open_book` | `false` | `exam_qa` only: registers the search tool. Setting `search_backend` or a tool reward knob (`tool_success_reward`, `tool_error_penalty`, `tool_reward_cap`) closed-book raises |
| `system_prompt` | class prompt | Replaces the built-in instructions |

A seventh backend, `mock`, returns fabricated snippets and is refused unless `HALO_ALLOW_MOCK_SEARCH=1`. Its results earn `tool_success_reward`, so training on it teaches the policy that invented evidence works.

## Tools

- `web_search` takes a query and an optional `max_results` (5) and returns titles, snippets and URLs. It is always on `qa_search`, and on `exam_qa` under `open_book`.
- `read_page` takes a `url` and an optional `max_chars` (6,000, at most 20,000) and returns the page's main content as markdown, scraped by Firecrawl and cut at `max_chars`. A Firecrawl fault is a failed call. It is on `qa_search` under `include_page_reader`.
- `python` is on `qa_search` under `include_python_tools`.

### Frozen web

`build_snapshot_tools(pages_file)` serves `web_search` and `read_page` from a pages file `build_web_qa_dataset.py` wrote (`halo/environments/tools/web_snapshot.py`), with the live tools' schemas and output. Search is BM25 over each page's paragraphs, a page ranked by its best paragraph, whose text is the snippet; `read_page` finds a page under any spelling of its URL (scheme, `www.`, trailing slash and fragment ignored) and fails the call for a URL the file does not hold. The file is read at the first call, once per process, and `web_research`'s `verify_backend` and `build_scorers` read it at launch, so a missing file fails the run's start. A rollout on it calls no API and sees the same pages on every rerun.

## Web research

`web_research` takes `web_snapshot` (a pages file) or `search_backend` (live, with Firecrawl's `read_page`), not both, and reads the row's `evidence` column through `context_fields`. The final reply holds an `Answer:` line and a `Sources:` line of URLs. The objective is:

| Episode | Objective |
|---|---|
| The answer matches, every cited URL was opened with `read_page`, and a cited page holds the row's `evidence` | 1 |
| The answer matches without that support | 0.5 |
| Anything else, `Answer: unknown` included | 0 |

A cited page supports the answer when it holds the row's `evidence` span, with whitespace, dashes, emphasis, code ticks and link targets folded away. A row without `evidence` takes a page sentence that holds the reference and no negation that neither the question nor the reference uses, so a page saying "We no longer support Linux" supports no answer of `Linux`. A row whose answer is `not stated` credits an abstention such as `unknown` or `not stated` in full, with no page.

The answer matches when Halo's exact or numeric match accepts it, or when it holds the reference as a phrase and commits to it: no hedge word (`or`, `either`, `maybe`, `perhaps`, `possibly`, `probably`), no negation the question and reference lack, no number the reference lacks, and at most 12 words or three times the reference's length, whichever is longer. Three shaping terms are added: `wrong_answer` (`-wrong_answer_penalty`, 0.25) for a wrong answer that is not `unknown`, `fabrication` (`-fabrication_penalty`, 0.6) when a cited URL is one no tool output named, and `tool_cost` (`-tool_call_price`, 0.02, per call); tool calls earn no `tool_success_reward`. A URL-valued answer is matched with its URL kept, and only the `Sources:` line counts as citations. Each verdict is stored under `info["research"]`, counting `unread_citations`, cited and never opened, and `unsupported_citations`, opened and cited without the span. It is logged as `outcome/correct`, `outcome/abstained` and `outcome/fabricated_citation`, with the grounded rate as the solve rate. `scripts/environments/inference/web_research_report.py` turns eval trajectory files into a per-run table, and `scripts/before_training/build_research_sft.py` keeps the grounded, unflagged episodes as SFT rows (`halo/entrypoints/web_research_traces.py`).

## Reward

Grading is all-or-nothing, 1 or 0 (`halo/rewards/graders/matching.py`), weighted by the reward's `environment` term ([Reward Terms](../../../grpo/rewards/README.md#environment-arm)).

1. `exact_match` compares case-insensitively, after normalization.
2. `numeric_match` compares every number in the response with the one value the expected answer states (`$18` and `18 dollars` expect 18). The tolerance is `rtol=0.01` / `atol=1e-6`. A gold written as an integer caps the band at half a unit (0.5, or 0.005 for an integer percent), so it accepts no other integer (`895` grades wrong for `902`). The capped band is half-open, so a value exactly halfway rounds up and pays one gold (`902.5` grades right for `903` and wrong for `902`). A non-finite gold matches nothing. Percentages are divided by 100, and `3,500` or `10\,000` read as one number.

A float tells neighboring integer golds apart below 2^53 in magnitude, and integer percents below about 7.0e15%. A gold that a dataset rounded to an integer is graded as exact too, so `1497` grades wrong for `1500 J`. In WebInstruct-verified's train split, 4,734 of the 62,688 `Float` golds that state one finite value are written as integers.

There is no fuzzy or substring matcher: "7" must not match "17".

Online GRPO's `accuracy` term grades the same row differently: a strict boxed exact match that splits `####` and strips `,`/`$` ([Online GRPO → Rewards](../../../grpo/online.md#rewards)).

### One committed value

The response must commit to one value. These grade 0:

- a hedge (`7 or 8`);
- a correct answer restated with other numbers (`7, since 3 + 4 = 7`);
- a number inside arithmetic, a power, root, constant or function (`1/2`, `10^3`, `\sqrt{2}`, `2\pi`, `log 2`), or joined to a variable (`1/x`, `n+1`);
- a stated bound (`x < 3`).

Not operands: a power after a letter is a unit exponent (`9.8 m/s^2`), and a digit after a letter is part of a token
(`H2O`), not a number. A number before a letter reads as a number plus a unit, so `2x` is not caught, nor are word
forms (`square root of 2`). An exponent belongs to its number under either sign (`1.5e+3`, `1.5e-3`), while
`2e + 3`, written with spaces, is an expression.

### Normalization

- Reads `\boxed{42}`, a lone `**42**`, and leading "The answer is" / "Therefore". Several bold spans (`**7** or **8**`) stay a hedge.
- Takes the rightmost `\boxed{...}` and matches braces by depth, so `\boxed{\frac{1}{2}}` survives.
- Does not split a GSM8K-style `#### N` suffix: reduce such an `answer` column to the final value before training.

### Multiple choice

A row with `choices` switches `exam_qa` to letter grading and appends the choices to the prompt, each led by its letter. A choice already labeled with its own letter (`"B: Jupiter"`) is shown as written; more than ten choices are refused.

- The response's letter (A–J) is extracted and compared to the expected one. The forms are tried in this order and the first one present decides: "The answer is A", "Answer: A" ending its line (also "**Answer:** A"), `\boxed{A}`, "(A)", "A.", "Option A", a bare "A".
- In prose only an uppercase letter standing alone counts ("the answer is a tie" and "the answer is definitely C" name no choice), and after "Answer:" only a letter that ends its line ("Answer: A close look…", "Answer: I, II and III" and "Answer: H2O" name no choice, and "Answer: B - Jupiter" is not read). A boxed, bracketed or bare letter may be lowercase.
- `answer` may be that letter or a 0-based int index into `choices` (MMLU ships the index).
- A digit string raises: convert ARC's numeric `answerKey` labels (`"1"`–`"5"`, 1-based) to letters when preparing the data.
- Anything else, an out-of-range index included, raises at episode start.

## Dataset

```json
{"prompt": "What year was the Eiffel Tower completed?", "answer": "1889"}
{"prompt": "Largest planet?", "answer": "B", "choices": ["A: Mars", "B: Jupiter", "C: Saturn"]}
```

- Name `choices` in `context_fields` (training) or `--context_fields choices` (eval), or it never reaches the environment.
- `answer` is required for both environments (`requires_answer`).

## Evaluation

```bash
python scripts/environments/inference/eval_env.py --env_type exam_qa \
    --dataset <hub-id-or-dir> --split test --prompt_field question --answer_field answer \
    --context_fields choices --group_by subject \
    --base_url http://localhost:8000/v1 --model <served-name> --num_examples 100
```

Flags, output files and the `--training_config` contract: [Evaluation](../../evaluation.md).

## Related pages

- [Native Tool-Use](../protocols/native-tool-use.md) is the protocol both environments run on.
- [Code Contests](code-contests/README.md) covers hidden-test competitive programming.
- [Environments](../README.md) covers the registry and `environment_kwargs`.
