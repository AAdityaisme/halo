"""The hard split's contamination check: the generator's own splits are clean, a copied training row is caught, and a
question that shares only a template with a training row is not counted."""

import json
import textwrap

import pytest

from halo.data.web_qa import save_pages
from scripts.before_training import build_hard_web_qa, check_hard_web_qa_overlap
from tests.cpu.data.test_web_qa_hard import _PACK, _SPEC


def _build(tmp_path):
    (tmp_path / "series.yaml").write_text(textwrap.dedent(_SPEC))
    save_pages(tmp_path / "pack.jsonl", _PACK)
    out = tmp_path / "hard"
    build_hard_web_qa.main(
        ["--pack", str(tmp_path / "pack.jsonl"), "--spec", str(tmp_path / "series.yaml"), "--output_dir", str(out)]
        + ["--splits", "train", "heldout", "--count", "50", "50", "50", "--withheld_share", "0", "--workers", "1"]
        + ["--max_direct_share", "1", "1", "1", "--max_first_url_share", "1"]
    )
    return out


def _run(tmp_path, out, eval_rows, capsys):
    capsys.readouterr()
    path = tmp_path / "eval.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in eval_rows))
    code = check_hard_web_qa_overlap.main(
        ["--data", str(out), "--eval", str(path), "--spec", str(tmp_path / "series.yaml"), "--fail_on_overlap"]
    )
    return code, json.loads(capsys.readouterr().out.splitlines()[0])


def test_the_built_heldout_split_is_clean_and_a_copied_training_row_is_caught(tmp_path, capsys):
    out = _build(tmp_path)
    heldout = [json.loads(line) for line in (out / "test.jsonl").open()]
    train = [json.loads(line) for line in (out / "train.jsonl").open()]

    assert _run(tmp_path, out, heldout, capsys)[0] == 0
    code, summary = _run(tmp_path, out, [train[0]], capsys)
    assert code == 1
    assert summary["by_check"]["exact_question"] == 1
    assert summary["by_check"]["release_named_in_train"] >= 1


def test_a_question_sharing_only_a_template_with_training_is_not_counted(tmp_path, capsys):
    out = _build(tmp_path)
    train = [json.loads(line) for line in (out / "train.jsonl").open()]
    row = next(row for row in train if ">" in row["kind"])
    other = {**row, "version": "2.5.0", "target_version": "6.0.0", "evidence": ""}
    other["question"] = row["question"].replace(row["version"], "2.5.0")

    code, summary = _run(tmp_path, out, [other], capsys)
    assert (code, summary["contaminated_items"], summary["template_only_items"]) == (0, 0, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
