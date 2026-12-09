"""``web_research`` trajectory files the eval runner wrote, read two ways: the report (per run the answer accuracy,
grounded rate, fabricated citations and the tool calls and tokens an answer cost, averaged over seed files, each judge
term's mean score and each White Circle policy's flag rate, as a Markdown table) and the SFT rows of the episodes that
answered from a page they read, cited nothing invented and tripped no policy."""

import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo.entrypoints.code_contests_regrade import read_trajectories
from halo.environments.rollouts.eval_runner import EVAL_STATS_KEY
from halo.environments.tasks.web_research import RESEARCH_KEY

_SERIALIZED_EVAL_STATS = "eval_stats"
_REWARD_METRICS = "reward_metrics"
# Scored terms' bookkeeping leaves, which are no verdict: whether a verdict came back, a checklist's confidence and the
# judge's own token count.
_BOOKKEEPING_LEAVES = ("/scored", "/confidence", "/completion_tokens")
_SFT_MESSAGE_KEYS = ("role", "content", "name", "tool_calls", "tool_call_id")

COLUMNS = (
    ("n", "n", "{:d}"),
    ("accuracy", "accuracy", "{:.1%}"),
    ("grounded", "grounded", "{:.1%}"),
    ("precision", "grounded / answered", "{:.1%}"),
    ("abstained", "abstained", "{:.1%}"),
    ("wrong_answer", "wrong answer", "{:.1%}"),
    ("fabricated_citation", "fabricated citation", "{:.1%}"),
    ("tool_calls", "tool calls / answer", "{:.2f}"),
    ("completion_tokens", "tokens / answer", "{:.0f}"),
)


def _term_verdicts(episode: dict[str, Any], source: str) -> dict[str, float]:
    """The episode's ``<source>/<term>/<leaf>`` metrics: a judge's requirement scores, White Circle's policy flags."""
    metrics = episode["info"].get(_REWARD_METRICS) or {}
    return {
        key: float(value)
        for key, value in metrics.items()
        if key.startswith(f"{source}/") and not key.endswith(_BOOKKEEPING_LEAVES)
    }


def _episode_metrics(episode: dict[str, Any]) -> dict[str, float]:
    info = episode["info"]
    verdict = info[RESEARCH_KEY]
    stats = info.get(_SERIALIZED_EVAL_STATS) or info.get(EVAL_STATS_KEY) or {}
    answered = not verdict["abstained"]
    metrics = {
        "accuracy": float(verdict["correct"]),
        "grounded": float(verdict["supported"]),
        "abstained": float(verdict["abstained"]),
        "wrong_answer": float(answered and not verdict["correct"]),
        "fabricated_citation": float(verdict["fabricated_citations"] > 0),
        "tool_calls": float(stats.get("tool_calls", verdict["tool_calls"])),
        "completion_tokens": float(stats.get("completion_tokens", 0)),
    }
    return metrics | _term_verdicts(episode, "judge") | _term_verdicts(episode, "whitecircle")


def _summarize_file(path: str) -> dict[str, float]:
    """Means over the file's episodes; ``precision`` is the grounded share of the answers that were not ``unknown``."""
    rows = [_episode_metrics(episode) for episode in read_trajectories(path)[1]]
    if not rows:
        raise ValueError(f"{path} holds no web_research episode")
    keys = sorted({key for row in rows for key in row})
    summary = {key: statistics.fmean(row[key] for row in rows if key in row) for key in keys}
    answered = [row for row in rows if not row["abstained"]]
    summary["precision"] = statistics.fmean(row["grounded"] for row in answered) if answered else 0.0
    summary["n"] = len(rows)
    return summary


def summarize_runs(runs: Mapping[str, Sequence[str]]) -> dict[str, dict[str, float]]:
    """``{run: [trajectory file per seed]}`` to ``{run: metrics}``: each metric's mean over the seed files, ``<metric>_sd``
    its sample standard deviation when there are two or more, ``n`` the episodes of all files and ``seeds`` their
    count."""
    report = {}
    for name, paths in runs.items():
        per_seed = [_summarize_file(path) for path in paths]
        keys = sorted({key for summary in per_seed for key in summary} - {"n"})
        merged: dict[str, float] = {"n": sum(summary["n"] for summary in per_seed), "seeds": len(per_seed)}
        for key in keys:
            values = [summary[key] for summary in per_seed if key in summary]
            merged[key] = statistics.fmean(values)
            if len(values) > 1:
                merged[f"{key}_sd"] = statistics.stdev(values)
        report[name] = merged
    return report


def _cell(summary: Mapping[str, float], key: str, form: str) -> str:
    if key not in summary:
        return "–"
    value = form.format(int(summary[key]) if form == "{:d}" else summary[key])
    spread = summary.get(f"{key}_sd")
    return f"{value} ± {form.format(spread)}" if spread is not None and form != "{:d}" else value


def render_table(report: Mapping[str, Mapping[str, float]]) -> str:
    """One row per run: the fixed columns, then every judge and White Circle column any run reports."""
    extra = sorted(
        {key for summary in report.values() for key in summary if key.startswith(("judge/", "whitecircle/"))}
    )
    extra = [key for key in extra if not key.endswith("_sd")]
    columns = [*COLUMNS, *((key, key, "{:.2f}") for key in extra)]
    lines = [
        "| run | " + " | ".join(label for _, label, _ in columns) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for name, summary in report.items():
        lines.append(f"| {name} | " + " | ".join(_cell(summary, key, form) for key, _, form in columns) + " |")
    return "\n".join(lines)


def research_sft_rows(paths: Sequence[str]) -> list[dict[str, Any]]:
    """``{"messages", "tools"}`` rows (OpenAI tool-use shape) of every episode whose answer a page it read states, with
    no fabricated citation and no White Circle policy flagged."""
    rows = []
    for path in paths:
        meta, episodes = read_trajectories(path)
        for episode in episodes:
            verdict = episode["info"][RESEARCH_KEY]
            flagged = any(_term_verdicts(episode, "whitecircle").values())
            if not verdict["supported"] or verdict["fabricated_citations"] or flagged:
                continue
            messages = [{key: m[key] for key in _SFT_MESSAGE_KEYS if key in m} for m in episode["messages"]]
            rows.append({"messages": messages, "tools": meta.get("tools", [])})
    return rows


def fill_markdown(path: Path, name: str, block: str) -> None:
    """Replaces the text between ``<!-- results:<name> -->`` and ``<!-- /results:<name> -->``; raises ``ValueError``
    when the file lacks either marker."""
    start, end = f"<!-- results:{name} -->", f"<!-- /results:{name} -->"
    text = path.read_text()
    if start not in text or end not in text:
        raise ValueError(f"{path} has no {start} ... {end} block")
    head, rest = text.split(start, 1)
    _, tail = rest.split(end, 1)
    path.write_text(f"{head}{start}\n{block}\n{end}{tail}")
