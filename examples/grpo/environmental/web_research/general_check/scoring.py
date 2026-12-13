"""Prompt-level grading for the four benchmark sets."""

import hashlib
import importlib
import json
import math
import random
import re
import sys
import zipfile
from decimal import Decimal

import langdetect
import nltk
from data import SEED, Item, download

IFEVAL_REVISION = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
PUNKT_REVISION = "4f15a3d89eefe9748ec1c05be495d91289197155"
PUNKT_SHA256 = "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
# TIGER-Lab MMLU-Pro's extract_answer, extract_again and extract_final, in that order.
LETTERS = (
    re.compile(r"answer is \(?([A-J])\)?"),
    re.compile(r".*[aA]nswer:\s*([A-J])"),
    re.compile(r"\b([A-J])\b(?!.*\b[A-J]\b)", re.DOTALL),
)
NUMBER = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
# lm-evaluation-harness GSM8K: the "#### n" line it asks for, else a boxed answer, else the last number (flexible-extract).
NUMBERS = (
    re.compile(rf"^[*`\s]*####[*`\s]*\$?({NUMBER})\$?[.*`\s]*$", re.M),
    re.compile(rf"\\boxed\{{\s*\\?\$?({NUMBER})\s*\}}"),
    re.compile(rf"(?<![\d,.])({NUMBER})(?![\d,])"),
)
BFCL_TYPES = {
    "boolean": (bool,),
    "integer": (int,),
    "number": (int, float),
    "string": (str,),
    "array": (list,),
    "object": (dict,),
    "null": (type(None),),
}


def ifeval_verifier(cache):
    tools = cache / f"ifeval-{IFEVAL_REVISION}"
    root = f"https://raw.githubusercontent.com/google-research/google-research/{IFEVAL_REVISION}"
    for file in ("evaluation_lib.py", "instructions.py", "instructions_registry.py", "instructions_util.py"):
        path = f"instruction_following_eval/{file}"
        download(f"{root}/{path}", tools / path)
    data = cache / f"nltk-{PUNKT_REVISION}"
    english = data / "tokenizers/punkt_tab/english"
    if not (english / "ortho_context.tab").is_file():
        root = f"https://raw.githubusercontent.com/nltk/nltk_data/{PUNKT_REVISION}/packages/tokenizers"
        archive = download(f"{root}/punkt_tab.zip", data / "punkt_tab.zip")
        if hashlib.sha256(archive.read_bytes()).hexdigest() != PUNKT_SHA256:
            raise ValueError("Unexpected NLTK punkt_tab checksum")
        names = ["collocations.tab", "sent_starters.txt", "abbrev_types.txt", "ortho_context.tab"]
        with zipfile.ZipFile(archive) as source:
            source.extractall(english.parent.parent, [f"punkt_tab/english/{name}" for name in names])
    nltk.data.path.insert(0, str(data))
    sys.path.insert(0, str(tools))
    langdetect.DetectorFactory.seed = SEED
    nltk.data.load("nltk:tokenizers/punkt/english.pickle")
    return importlib.import_module("instruction_following_eval.evaluation_lib")


def _letter(text: str) -> str | None:
    for pattern in LETTERS:
        if match := pattern.search(text):
            return match[1]
    return None


def _number(text: str) -> Decimal | None:
    for pattern in NUMBERS:
        if found := pattern.findall(text):
            return Decimal(found[-1].replace(",", "").replace("−", "-"))
    return None


def _standardize(value: str) -> str:
    return re.sub(r"[ ,./_\-*^]", "", value).lower().replace("'", '"')


def _same_tree(value, expected, schema: dict) -> bool:
    kind = schema.get("type")
    if kind and type(value) not in BFCL_TYPES[kind]:
        return False
    if isinstance(value, dict) and isinstance(expected, dict):
        props = schema.get("properties", {})
        return value.keys() <= expected.keys() and all(
            (_matches(value[key], options, props.get(key, {})) if key in value else "" in options)
            for key, options in expected.items()
        )
    if isinstance(value, list) and isinstance(expected, list):
        items = schema.get("items", {})
        return len(value) == len(expected) and all(
            _same_tree(actual, other, items) for actual, other in zip(value, expected, strict=True)
        )
    if isinstance(value, str) and isinstance(expected, str):
        return _standardize(value) == _standardize(expected)
    if type(value) in (int, float) and type(expected) in (int, float):
        return value == expected
    return type(value) is type(expected) and value == expected


def _matches(value, choices: list, schema: dict) -> bool:
    return any(_same_tree(value, choice, schema) for choice in choices)


def _object(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate argument key")
    return obj


def _bfcl(gold: tuple, reply: dict) -> bool:
    calls = reply.get("tool_calls") or []
    if len(calls) != 1:
        return False
    name, schema, choices = gold
    function = calls[0].get("function", {})
    if calls[0].get("type") != "function" or function.get("name") != name:
        return False
    try:
        arguments = json.loads(function.get("arguments"), object_pairs_hook=_object)
    except (TypeError, ValueError, RecursionError):
        return False
    if not isinstance(arguments, dict) or not set(schema.get("required", ())) <= arguments.keys():
        return False
    return _same_tree(arguments, choices, schema)


def grade(name: str, item: Item, reply: dict, verifier) -> dict[str, bool]:
    content = reply.get("content") or ""
    match name:
        case "ifeval":
            inputs = verifier.InputExample(**item.gold)
            replies = {inputs.prompt: content}
            random.seed(SEED)
            strict = verifier.test_instruction_following_strict(inputs, replies).follow_all_instructions
            random.seed(SEED)
            loose = verifier.test_instruction_following_loose(inputs, replies).follow_all_instructions
            return {"strict": strict, "loose": loose}
        case "mmlu_pro":
            correct = _letter(content) == item.gold
        case "gsm8k":
            expected = _number(item.gold)
            if expected is None:
                raise ValueError(f"Invalid GSM8K gold answer for {item.id}")
            correct = _number(content) == expected
        case "bfcl":
            correct = _bfcl(item.gold, reply)
        case _:
            raise ValueError(f"Unknown benchmark: {name}")
    return {"accuracy": correct}


def wilson(correct: int, n: int) -> dict:
    p = correct / n
    z = 1.959963984540054
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return {
        "score": p,
        "correct": correct,
        "n": n,
        "ci95": [max(0.0, center - margin) if correct else 0.0, min(1.0, center + margin) if correct < n else 1.0],
    }
