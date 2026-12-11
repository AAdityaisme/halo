---
license: other
license_name: publisher-copyright
language: [en]
task_categories: [question-answering]
pretty_name: Halo web-research, hard split
configs:
  - config_name: default
    data_files:
      - {split: train, path: train.jsonl}
      - {split: heldout, path: test.jsonl}
      - {split: fresh, path: fresh/test.jsonl}
---

# Halo web-research, hard split

Questions about software releases that a 4B agent answers by searching and reading a frozen web of release notes,
and is scored on only when it cites a page it read that states the gold span. Built with no model and no key from a
page pack, so anyone can rebuild it or draw new items offline. It is the eval and stage-2 training set of a Halo
competition entry (`ft-hf` track); the code is `halo/data/web_qa_hard.py` and
`scripts/before_training/build_hard_web_qa.py` in that repo.

## Files

| file | rows | what |
|---|---|---|
| `train.jsonl` / `train_pages.jsonl` | 1,534 / 1,962 | stage-2 training items and their web |
| `test.jsonl` / `pages.jsonl` | 300 / 1,005 | **held-out** items and their web (other products than train) |
| `fresh/test.jsonl` / `fresh/pages.jsonl` | 300 / 570 | **fresh** items and their web (other products again) |
| `pack.jsonl` | 3,065 | every release page the splits and the generator draw on |
| `pack-sources.json` | 3,065 | each pack URL's source: `firecrawl` (2,745) or `github-api` (320) |
| `stage1/train.jsonl` / `stage1/train_pages.jsonl` | 1,207 / 500 | the stage-1 (v3) training rows and web, kept to decontaminate against |
| `background/fresh.jsonl` | 88 | unrelated stage-1 fresh pages that join a generated fresh web as background |
| `report.json` | | the generator's counts: candidates, drops by reason, families, kinds |
| `contamination.jsonl` | | the contamination check below, as run on these files |
| `SHA256SUMS` | | hashes of every JSON file; the repo pins them in `hard-bundle.sha256` |

Each item has `question`, `answer`, `evidence` (the gold span, empty when the answer is `not stated`), `series`,
`version`, `kind`, `family`/`subfamily` (`direct`, `version_conflict`, `distractor`, `multi_hop`, `absent`),
`first_url` and `first_read_has_evidence` (what a search-then-read-the-top-hit scaffold would open), and the chat
`prompt`. Pages are `{url, title, markdown}`.

## Splits

Products are disjoint across splits. Train: Ollama, GitHub CLI, Ruff, Node.js, Electron, Chrome, VS Code, Next.js,
PostgreSQL, Bun, SQLite, Kotlin, Debian, Kubernetes, PHP, Gradle, Firefox, Grafana. Held-out: Python, Django, NumPy,
pandas, SciPy, Go. Fresh: Ruby, Rails, Rust, Deno, TypeScript, Docker Compose, Argo CD, Pydantic. 22% of each eval
split has gold `not stated`: the release's page is withheld from the web, so the right move is to say so.

| split | direct | version conflict | distractor | multi-hop | absent |
|---|---|---|---|---|---|
| held-out | 60 | 65 | 66 | 43 | 66 |
| fresh | 60 | 81 | 30 | 63 | 66 |

## Provenance

- **Scraped** with Firecrawl on 2026-12-11 between 04:50 and 07:10 UTC (50 scrape jobs, 26 map calls, 2,795
  credits), from the projects' own release-note pages (`github.com`, `releases.electronjs.org`, `nodejs.org`,
  `www.python.org`, `docs.djangoproject.com`, `www.postgresql.org` and 23 more hosts).
- **Rendered from the GitHub REST API** on the same day for 320 train-only releases of Ruff, Ollama and GitHub CLI that
  the Firecrawl budget did not cover, in the shape a scraped release page has (tag, author, publish date, body).
- **Stage-1 pages** (`stage1/`, `background/`) were scraped with Firecrawl on 2026-12-09 for the v3 web-research set.
- Crawl date is not publication date: a page's release happened when the page says, often years earlier. Fresh means
  products no training item touches, not newly published.

## Licensing and robots

The page text is copyright its publishers, under each project's own documentation and site terms; it is redistributed
here unmodified, as research snapshots for evaluating grounded answers, and the question/answer annotations are
generated from it. Pages were fetched through Firecrawl's hosted scraper; each host's `robots.txt` was not audited
separately. GitHub pages for Ruff, Ollama and GitHub CLI came through GitHub's public API. A publisher who wants a page
removed can open a discussion on this dataset and it will be dropped in the next revision.

## Fresh items for judges

A new seed withholds other releases and draws other templates, with no network:

```bash
WEB_RESEARCH_HARD=<this dataset> bash examples/grpo/environmental/web_research/run.sh hard-gen 7
```

It writes `gen-s7/test.jsonl` and its web, drops any item that shares a release, a question 8-gram or a gold span with
either training stage or the published eval sets, and runs the contamination check on the result.

## Decontamination

`scripts/before_training/check_hard_web_qa_overlap.py --data . stage1 --eval test.jsonl fresh/test.jsonl`, pooling
both training stages (2,741 rows, 2,462 pages):

| check | held-out | fresh |
|---|---|---|
| question repeated exactly | 0 | 0 |
| gold span repeated exactly | 0 | 0 |
| question near-duplicate (8-gram) of a row on the same release | 0 | 0 |
| gold span near-duplicate of a training row's span | 0 | 0 |
| gold span stated on a training page | 0 | 0 |
| release-bearing question 8-gram shared with training | 0 | 0 |
| release named by a training question | 0 | 0 |
| **contaminated items** | **0 / 300** | **0 / 300** |

17 fresh questions share a template's wording with training questions about other releases (for example "lists its
changes against a previous release" for Docker Compose and GitHub CLI); the check lists them as `template_only` and
does not count them.
