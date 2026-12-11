#!/usr/bin/env python
"""The web-research bundle end to end on a small saved web: training rows that overlap an eval item, and training pages
that state an eval gold span, leave training; a pack of whole hosts leaves training for the generator; the bundle's
checksums cover every file and the eval refuses one that changed."""

import json
import subprocess

import pytest

from halo.data.sources.firecrawl import WebPage
from halo.data.web_qa import save_jsonl, save_pages
from scripts.before_training import build_web_research_bundle as cli

SPAN = "Python 3.14.5 contains around 154 bugfixes, build improvements and documentation changes since 3.14.4"


def _page(host: str, index: int, text: str = "") -> WebPage:
    sentence = (
        f"Tool {index} release {index}.{index + 1} fixes {index * 3 + 20} bugs across the Linux and macOS builds."
    )
    return WebPage(url=f"https://{host}/notes/{index}", title=f"{host} notes {index}", markdown=f"{sentence}\n{text}")


def _row(url: str, question: str, answer: str, evidence: str) -> dict:
    return {"question": question, "answer": answer, "evidence": evidence, "source_url": url}


@pytest.fixture
def source(tmp_path):
    hosts = [f"host{index}.example" for index in range(40)]
    train_pages = [_page(host, index) for index, host in enumerate(hosts)]
    train_pages[3] = _page(hosts[3], 3, f"Release notes say {SPAN}.")
    train = [
        _row(page.url, f"How many bugs does tool {i} fix?", str(i * 3 + 20), "") for i, page in enumerate(train_pages)
    ]
    train[4] = _row(train_pages[4].url, "How many bugfixes does Python 3.14.5 contain?", "around 154", SPAN)
    test = [
        _row(
            "https://python.org/3145",
            "How many bugfixes, build improvements and docs changes are in 3.14.5?",
            "around 154",
            SPAN,
        )
    ]
    save_jsonl(tmp_path / "train.jsonl", train)
    save_pages(tmp_path / "train_pages.jsonl", train_pages)
    save_jsonl(tmp_path / "test.jsonl", test)
    save_pages(tmp_path / "pages.jsonl", [WebPage(url="https://python.org/3145", title="3.14.5", markdown=SPAN)])
    (tmp_path / "fresh").mkdir()
    save_jsonl(tmp_path / "fresh/test.jsonl", [])
    save_pages(tmp_path / "fresh/pages.jsonl", [])
    return tmp_path


def test_the_bundle_drops_what_overlaps_the_eval_and_holds_out_a_host_pack(source, tmp_path):
    out = tmp_path / "bundle"

    status = cli.main([str(source), str(out), "--pack_percent", "25", "--gen_items", "5"])

    report = json.loads((out / "contamination.json").read_text())
    assert report["overlap_before"]["heldout"]["items"] == 1
    assert status == 0 and all(summary["items"] == 0 for summary in report["overlap_after"].values())
    kept_urls = {json.loads(line)["source_url"] for line in (out / "train.jsonl").read_text().splitlines()}
    pack_urls = {json.loads(line)["url"] for line in (out / "generator/pages.jsonl").read_text().splitlines()}
    assert pack_urls and not kept_urls & pack_urls
    dropped = report["dropped"]
    assert dropped["pages_stating_eval_spans"] == 1 and dropped["rows_overlapping_eval_items"] == 1
    assert "https://host3.example/notes/3" not in kept_urls and "https://host4.example/notes/4" not in kept_urls
    rows_dropped = dropped["rows_on_pack_pages"] + dropped["rows_on_pages_stating_eval_spans"]
    assert rows_dropped + dropped["rows_overlapping_eval_items"] == 40 - report["train_rows"]["after"]


def test_the_checksums_cover_every_file_and_catch_a_changed_one(source, tmp_path):
    out = tmp_path / "bundle"
    cli.main([str(source), str(out), "--pack_percent", "25", "--gen_items", "5"])

    listed = {line.split("  ", 1)[1] for line in (out / "SHA256SUMS").read_text().splitlines()}
    files = {str(path.relative_to(out)) for path in out.rglob("*") if path.is_file() and path.name != "SHA256SUMS"}
    check = ["sha256sum", "--check", "--quiet", "SHA256SUMS"]
    assert listed == files and subprocess.run(check, cwd=out, capture_output=True).returncode == 0
    (out / "test.jsonl").write_text("{}\n")
    assert subprocess.run(check, cwd=out, capture_output=True).returncode != 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
