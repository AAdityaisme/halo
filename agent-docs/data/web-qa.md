# Web QA from Firecrawl

`scripts/before_training/build_web_qa_dataset.py` turns web pages into question-answer rows: Firecrawl fetches the pages as clean markdown (`halo/data/sources/firecrawl.py`), and a chat model writes questions that one passage answers (`halo/data/web_qa.py`). The rows train SFT directly and GRPO on the [`qa_search`](../training-methods/async-grpo/environments/tasks/qa-benchmarks.md) environment, whose `firecrawl` backend and `read_page` tool use the same API.

## Usage

```bash
FIRECRAWL_API_KEY=fc-... OPENROUTER_API_KEY=sk-or-... python scripts/before_training/build_web_qa_dataset.py \
    --search "vLLM 0.32 release notes" --url https://docs.vllm.ai/en/latest/ \
    --crawl https://docs.firecrawl.dev --crawl_limit 10 \
    --model qwen/qwen4-35b-a3b --output_dir data/web-qa
```

| Flag | Default | Effect |
|---|---|---|
| `--search`, `--url`, `--crawl` | none | Repeatable. A query takes its top `--search_limit` (5) results, a URL is scraped, a crawl follows links from its root up to `--crawl_limit` (20) pages, kept to `--include_paths` regexes when given |
| `--queries_file` | none | More queries, one a line; blank lines and lines starting with `#` are skipped |
| `--tbs` | none | Search time filter passed to Firecrawl (`qdr:w` the past week, `qdr:m` the past month) |
| `--max_firecrawl_credits` | 500 | No Firecrawl request starts once the credits Firecrawl reports reach it |
| `--exclude_pages` | none | Repeatable `pages.jsonl`: its pages are dropped by URL, so the new set shares no page with it (fresh eval items) |
| `--pages` | none | Reads an earlier run's `pages.jsonl` instead of calling Firecrawl |
| `--model` | required | The model that writes the pairs |
| `--base_url`, `--api_key_env` | OpenRouter, `OPENROUTER_API_KEY` | Any OpenAI-compatible endpoint; Nebius Token Factory reads `NEBIUS_API_KEY`, and another host names its key variable. A missing key stops the run before any request |
| `--pairs_per_passage` | 3 | Pairs asked of each passage |
| `--passage_chars`, `--min_passage_chars` | 3,000, 300 | A passage packs whole paragraphs up to the cap; a shorter passage (navigation, footers) is dropped |
| `--max_cost_usd` | 1.0 | No request starts once the spend reaches it |
| `--usd_per_million_tokens` | none | Prompt and completion prices that count the spend on a host reporting no cost; required on any host but OpenRouter, whose replies carry it |
| `--max_concurrency` | 8 | Requests in flight |
| `--test_size`, `--seed` | 0.1, 0 | Share of rows held out, by whole source page, so no test answer sits on a page training read |

## Output

`--output_dir` holds `pages.jsonl` (every fetched page), `train_pages.jsonl` (every page no test row came from: the [frozen web](../training-methods/async-grpo/environments/tasks/qa-benchmarks.md#frozen-web) to train on), `train.jsonl`, `test.jsonl` and `report.json` (Firecrawl credits, pages, passages, requests, kept and dropped pairs, tokens and cost). The script exits 1 when no row was kept. A row carries:

| Column | Holds |
|---|---|
| `question`, `answer` | The pair; `qa_search` reads them as `prompt_field: question` and `answer_field: answer` |
| `prompt` | The question as a one-message conversation, for online GRPO |
| `messages` | Question and answer as a chat, for SFT (`conversation_field: messages`) |
| `reference` | The answer followed by its source passage |
| `evidence`, `source_url`, `source_title` | The quote that grounds the answer, and its page |

## What is dropped

- A pair whose `evidence` is not a span of its passage, matched as a [judge's evidence](../training-methods/grpo/rewards/judge.md) is (`evidence_supported`): the writer invented it.
- A question asked before, compared lowercased with punctuation removed, and a passage seen before, by content hash.
- A failed request or a reply with no `pairs` list: logged and counted, never retried.
