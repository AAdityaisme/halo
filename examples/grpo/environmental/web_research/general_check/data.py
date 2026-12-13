"""Pinned inputs and the fixed general-check sample."""

import json
import os
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pyarrow.parquet as parquet

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "sample_ids.json"
SEED = 42
HF = "https://huggingface.co/datasets"
SOURCES = {
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84"),
    "mmlu_pro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866"),
    "bfcl": ("gorilla-llm/Berkeley-Function-Calling-Leaderboard", "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"),
}
SIZES = {"ifeval": 300, "mmlu_pro": 500, "gsm8k": 500, "bfcl": 200}


@dataclass(frozen=True)
class Item:
    id: int | str
    messages: list[dict]
    gold: object
    tools: list[dict] | None = None


def download(url: str, path: Path) -> Path:
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=60) as response:
            contents = response.read()
        with NamedTemporaryFile(dir=path.parent, delete=False) as sink:
            sink.write(contents)
        os.replace(sink.name, path)
    return path


def _source(cache: Path, name: str, file: str) -> Path:
    repo, revision = SOURCES[name]
    return download(f"{HF}/{repo}/resolve/{revision}/{file}", cache / name / revision / file)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def populations(cache: Path) -> dict[str, dict]:
    ifeval = _jsonl(_source(cache, "ifeval", "ifeval_input_data.jsonl"))
    mmlu = parquet.read_table(_source(cache, "mmlu_pro", "data/test-00000-of-00001.parquet")).to_pylist()
    gsm = parquet.read_table(_source(cache, "gsm8k", "main/test-00000-of-00001.parquet")).to_pylist()
    bfcl = {}
    for split in ("simple", "multiple"):
        file = f"BFCL_v3_{split}.json"
        questions = _jsonl(_source(cache, "bfcl", file))
        answers = {row["id"]: row["ground_truth"] for row in _jsonl(_source(cache, "bfcl", f"possible_answer/{file}"))}
        if set(answers) != {row["id"] for row in questions}:
            raise ValueError(f"BFCL {split} question and answer IDs differ")
        bfcl.update({row["id"]: {**row, "gold": answers[row["id"]]} for row in questions})
    return {
        "ifeval": {row["key"]: row for row in ifeval},
        "mmlu_pro": {row["question_id"]: row for row in mmlu},
        "gsm8k": dict(enumerate(gsm)),
        "bfcl": bfcl,
    }


def sample_ids(rows: dict) -> dict:
    rng = random.Random(SEED)
    by_category = defaultdict(list)
    for key, row in sorted(rows["mmlu_pro"].items()):
        by_category[row["category"]].append(key)
    shares = {key: divmod(len(ids) * SIZES["mmlu_pro"], len(rows["mmlu_pro"])) for key, ids in by_category.items()}
    remaining = SIZES["mmlu_pro"] - sum(count for count, _ in shares.values())
    extra = set(sorted(shares, key=lambda key: (-shares[key][1], key))[:remaining])
    mmlu_ids = [
        item for key in sorted(by_category) for item in rng.sample(by_category[key], shares[key][0] + (key in extra))
    ]
    bfcl_ids = [
        item
        for split in ("simple", "multiple")
        for item in rng.sample(sorted(key for key in rows["bfcl"] if key.startswith(f"{split}_")), SIZES["bfcl"] // 2)
    ]
    return {
        "ifeval": rng.sample(sorted(rows["ifeval"]), SIZES["ifeval"]),
        "mmlu_pro": mmlu_ids,
        "gsm8k": rng.sample(sorted(rows["gsm8k"]), SIZES["gsm8k"]),
        "bfcl": bfcl_ids,
    }


def manifest(select: dict) -> dict:
    return {
        "sampling_seed": SEED,
        "sources": {name: {"repo": repo, "revision": revision} for name, (repo, revision) in SOURCES.items()},
        "ids": select,
    }


def load_items(rows: dict) -> dict[str, list[Item]]:
    fixed = json.loads(MANIFEST.read_text())
    ids = fixed["ids"]
    if fixed != manifest(ids) or set(ids) != set(SIZES):
        raise ValueError("Sample metadata differs from pinned sources")
    for name, selected in ids.items():
        if len(selected) != SIZES[name] or len(set(selected)) != SIZES[name]:
            raise ValueError(f"Unexpected sample size or duplicate ID for {name}")
    return {name: [make_item(name, key, rows[name][key]) for key in ids[name]] for name in SIZES}


def _schema(schema: dict) -> dict:
    result = dict(schema)
    kind = result.get("type")
    if isinstance(kind, dict):
        result = {**result, **kind}
        kind = kind["type"]
    if kind == "any":
        result.pop("type")
    elif kind is not None:
        result["type"] = {"dict": "object", "tuple": "array", "float": "number"}.get(kind, kind)
    if "properties" in result:
        result["properties"] = {name: _schema(prop) for name, prop in result["properties"].items()}
    if isinstance(result.get("items"), dict):
        result["items"] = _schema(result["items"])
    return result


def make_item(name: str, key: int | str, row: dict) -> Item:
    match name:
        case "ifeval":
            prompt, gold = row["prompt"], row
        case "mmlu_pro":
            options = "\n".join(f"{chr(65 + i)}. {choice}" for i, choice in enumerate(row["options"]))
            prompt = (
                f"The following is a multiple choice question about {row['category']}. Think step by step and then"
                ' finish your answer with "the answer is (X)" where X is the correct letter choice.\n\n'
                f"Question: {row['question']}\nOptions:\n{options}"
            )
            gold = row["answer"]
        case "gsm8k":
            prompt = (
                f"{row['question']}\n\nSolve the problem. End your response with a line in the form #### <number>."
            )
            gold = row["answer"].rsplit("####", 1)[1].strip()
        case "bfcl":
            (answer,) = row["gold"]
            (function,) = answer
            tools = [
                {
                    "type": "function",
                    "function": {
                        **tool,
                        "name": tool["name"].replace(".", "_"),
                        "parameters": _schema(tool["parameters"]),
                    },
                }
                for tool in row["function"]
            ]
            schemas = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
            function_name = function.replace(".", "_")
            if len(tools) == 1 and row["function"][0]["name"].endswith(f".{function}"):
                function_name = tools[0]["function"]["name"]
            if len(schemas) != len(tools) or function_name not in schemas:
                raise ValueError(f"Invalid BFCL tool names for {key}")
            gold = (function_name, schemas[function_name], answer[function])
            (messages,) = row["question"]
            return Item(key, messages, gold, tools)
        case _:
            raise ValueError(f"Unknown benchmark: {name}")
    return Item(key, [{"role": "user", "content": prompt}], gold)
