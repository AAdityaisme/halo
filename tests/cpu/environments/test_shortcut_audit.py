import json
from pathlib import Path

import pytest

from scripts.environments.inference.shortcut_audit import shortcut_gate, summarize

RESULTS = Path(__file__).parents[3] / "examples/grpo/environmental/web_research/shortcut-audit"


@pytest.mark.parametrize(
    ("base", "heuristic", "oracle", "threshold", "ratio", "verdict"),
    [
        (0.25, 0.625, 1.0, 0.5, 0.5, "flag"),
        (0.25, 0.125, 0.75, 0.5, -0.25, "pass"),
        (0.25, 1.0, 0.75, 0.5, 1.5, "flag"),
        (0.25, 0.5, 0.25, 0.5, None, "inconclusive"),
        (0.25, 0.5, 0.125, 0.5, None, "inconclusive"),
        (0.25, 0.5, None, 0.5, None, "inconclusive"),
    ],
)
def test_shortcut_gate(base, heuristic, oracle, threshold, ratio, verdict):
    assert shortcut_gate(base, heuristic, oracle, threshold) == (ratio, verdict)


def test_summarize_counts_each_condition_present():
    items = [
        {"id": "a", "base": False, "no_tools": False, "constant": False, "heuristic": True, "oracle": True},
        {"id": "b", "base": True, "no_tools": False, "constant": False, "heuristic": True, "oracle": True},
        {"id": "c", "base": False, "no_tools": False, "constant": True, "heuristic": False, "oracle": True},
        {"id": "d", "base": False, "no_tools": True, "constant": False, "heuristic": True, "oracle": False},
    ]
    report = summarize(items)
    assert report["success_counts"] == {"base": 1, "no_tools": 1, "constant": 1, "heuristic": 3, "oracle": 3}
    assert report["shortcut_ratio"] == pytest.approx((0.75 - 0.25) / (0.75 - 0.25))
    assert report["verdict"] == "flag"
    assert "oracle" not in summarize([{k: v for k, v in item.items() if k != "oracle"} for item in items])["rates"]


@pytest.mark.parametrize(("split", "verdict"), [("web-easy", "flag"), ("web-hard", "pass")])
def test_web_research_easy_split_flags_and_hard_split_passes(split, verdict):
    stored = json.loads((RESULTS / f"{split}.json").read_text())
    recomputed = summarize(stored["items"], stored["warning_threshold"])
    assert recomputed["verdict"] == stored["verdict"] == verdict
    assert recomputed["shortcut_ratio"] == pytest.approx(stored["shortcut_ratio"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
