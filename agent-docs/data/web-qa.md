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

## Eval bundle, generator and contamination check

`scripts/before_training/build_web_research_bundle.py SOURCE OUTPUT` turns an `--output_dir` (with a `fresh/` split) into the bundle the eval pins on the Hub. It moves every training page of a hash-chosen slice of hosts (`--pack_percent`, 12; a host with more than `--pack_host_pages`, 10, pages stays) into `generator/pages.jsonl`, and those pages' rows out of training. It also drops every training row and page that `find_overlaps` pairs with a held-out or fresh item, and writes the generator's `gen-s<--gen_seed>/` split. `contamination.json` carries the overlap before and after and the rows and pages dropped by reason, and `SHA256SUMS` every file's hash. The same inputs give the same bundle, and the script exits 1 when an overlap remains.

`find_overlaps` (`halo/data/web_qa_overlap.py`) pairs an eval item with a training row whose `evidence` matches its gold span word for word, or shares half of its 8-word shingles after markdown is folded. A gold span under 6 words counts only through its question; `find_short_spans` lists the training pages stating one, and the check prints them apart without failing. It also pairs one asking the same question, or giving the same answer with 0.7 question-word Jaccard, and a training page that states the gold span by the same span rule. `scripts/before_training/check_web_qa_overlap.py --train --train_pages --eval ...` prints it per eval file, and `--fail_on_overlap` exits 1 on any.

`build_cloze_items` (`halo/data/web_qa_cloze.py`, CLI `scripts/before_training/generate_web_qa_items.py`) draws new items from a page pack with no model and no key. A prose sentence holding a number or version gets one value blanked. The question names the page, the answer is the value, and the `evidence` is the sentence. A sentence that a training page (`--exclude_pages`) or a second pack page states is skipped, so the gold span sits on one page, and so is a span an earlier split (`--exclude_items`) used. The output's `pages.jsonl` is the pack, the frozen web the items are searched on. The same seed gives the same bytes.
