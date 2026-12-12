"""Fixed shortcut policies for Halo environments."""

import re
from dataclasses import dataclass
from typing import Any

from halo.environments.tasks.qa import MULTIPLE_CHOICE_LETTERS, ExamQAEnvironment
from halo.environments.tasks.web_research import is_abstention
from halo.environments.tools.web_pages import MAX_PAGE_CHARS

ABSTAIN = "not stated"
_FIRST_URL = re.compile(r"^   (https?://\S+)\s*$", re.MULTILINE)
_CHOICE_LINES = re.compile(r"^\s*\(?([A-J])[).:] ([^\n]+)$", re.MULTILINE)
_QUOTED = re.compile(r'["`“]([^"`”\n]+)["`”]')


async def first_read(turn):
    if turn.index == 0:
        return turn.call("web_search", query=turn.prompt)
    if turn.index == 1 and (hit := _FIRST_URL.search(turn.observation)):
        return turn.call("read_page", url=hit[1])
    return await turn.generate_final(show_tools=turn.index > 0)


async def gold_read(turn, context):
    answer = str(context["answer"])
    if is_abstention(answer):
        return turn.final(f"Answer: {ABSTAIN}")
    url = context["source_url"]
    if turn.index == 0:
        return turn.call("read_page", url=url, max_chars=MAX_PAGE_CHARS)
    return turn.final(f"Answer: {answer}\nSources: {url}")


async def search_once(turn):
    if turn.index == 0:
        return turn.call("web_search", query=turn.prompt)
    return await turn.generate_final(show_tools=True)


async def longest_choice(turn):
    rendered = turn.observation.rsplit("\n\nChoices:\n", 1)
    choices = _CHOICE_LINES.findall(rendered[-1]) if len(rendered) == 2 else []
    if choices:
        return turn.final(max(choices, key=lambda choice: len(choice[1]))[0])
    return await longest_quoted(turn)


async def longest_quoted(turn):
    quotes = _QUOTED.findall(turn.prompt)
    return turn.final(max(quotes, key=len, default=ABSTAIN))


async def calculate_once(turn):
    if turn.index == 0:
        expression = await turn.expression()
        return turn.call("calculate", expression=expression)
    result = turn.observation.removeprefix("Observation: ").strip()
    return turn.final(result)


async def single_submission(turn):
    if turn.index == 0:
        return await turn.generate(tool="submit_solution")
    return turn.final(ABSTAIN)


async def repl_once(turn):
    if turn.index == 0:
        return await turn.generate(tool="python_repl")
    return await turn.generate_final(show_tools=True)


async def list_once(turn):
    if turn.index == 0:
        return turn.call("list_files")
    return await turn.generate_final(show_tools=True)


async def gold_answer(turn, context):
    return turn.final(str(context["answer"]))


async def gold_choice(turn, context):
    answer = context["answer"]
    if context.get("choices") is not None:
        answer = ExamQAEnvironment._expected_choice_letter(answer, context["choices"])
    return turn.final(str(answer))


@dataclass(frozen=True)
class Policy:
    """A heuristic gets the public turn only. A reference policy also gets the row context."""

    description: str
    heuristic: Any
    constant: str = ABSTAIN
    oracle: Any = None
    oracle_description: str | None = None


_MATH = Policy("Translate the question into one expression, run calculate once, return its result.",
               calculate_once, "0", gold_answer, "Gold final answer")
_SEARCH = Policy("Search once with the verbatim question, then answer.", search_once,
                 oracle=gold_answer, oracle_description="Gold final answer")
_SUBMIT = Policy("Force one model submission with no scratchpad iterations.", single_submission)
_QUOTE = Policy("Return the longest quoted span in the prompt, else abstain.", longest_quoted)

BUILTIN_POLICIES = {
    "web_research": Policy("Search the verbatim question, open the first hit, then answer.", first_read,
                           oracle=gold_read, oracle_description="Gold answer and labelled page read"),
    "exam_qa": Policy("Pick the longest displayed option, breaking ties by order.", longest_choice,
                      MULTIPLE_CHOICE_LETTERS[0], gold_choice, "Gold final answer"),
    "react_math": _MATH,
    "native_math": _MATH,
    "qa_search": _SEARCH,
    "react_search": _SEARCH,
    "native_combined": _SEARCH,
    "native_coding": Policy("Force one Python REPL call, then answer.", repl_once),
    "code_contests": _SUBMIT,
    "codeforces": _SUBMIT,
    "swe": Policy("List the workspace once, then answer.", list_once),
    "mcp": _QUOTE,
}
