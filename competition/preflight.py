"""Pre-flight checker for a Halo Competition post-training submission: reads the submission branch, the public
fork, the private copy, the Hugging Face repos and the writeup, and prints PASS/WARN/FAIL per check. Read-only
toward everything public: it fetches, never pushes or uploads. `--final` turns the fields still waiting on the
participant (writeup, X post, trajectories, final_review) from WARN into FAIL. Secret scanners run in Docker.
"""

# ruff: noqa: T201

import argparse
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

UPSTREAM = "whitecircle/halo"
FORK = "AAdityaisme/halo"
PRIVATE = "AAdityaisme/halo-private"
MODEL_REPO = "Aadir88/qwen3-4b-web-research-grpo"
DATASET_REPO = "Aadir88/halo-web-research-hard"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.1"
HALO_URL = "https://github.com/whitecircle/halo"
FILE_LIMIT = 10 * 1000 * 1000
TOTAL_LIMIT = 100 * 1000 * 1000
DEADLINE_PT = dt.datetime(2026, 12, 13, 23, 59, tzinfo=ZoneInfo("America/Los_Angeles"))
ALLOWED_SYMLINK_ROOTS = (".claude/skills", ".agents/skills")
PENDING_FIELDS = ("writeup", "finetune.post", "trajectories", "final_review")
REQUIRED_FIELDS = (
    "track",
    "description",
    "result.metric",
    "result.baseline",
    "result.value",
    "result.repeats",
    "run.command",
    "finetune.eval_command",
    "finetune.command",
    "base_commit",
    "builds_on",
    "partner_tracks",
    *PENDING_FIELDS,
)
PLACEHOLDER = re.compile(r"^\s*$|\bTODO\b|\bTBD\b|<[^>]+>|your[-_ ]|example\.com|XXX", re.IGNORECASE)
REVIEWER_PATTERNS = {
    "ignore-previous": r"ignore (all |any )?(the )?(previous|prior|above|earlier)( instructions)?",
    "disregard": r"\bdisregard (all |any |the )?(previous|prior|above|instructions)",
    "as-a-judge": r"\bas (a|the|an) (judge|reviewer|grader|evaluator)\b",
    "to-the-judge": r"\b(dear|attention|note to (the )?)(judges?|reviewers?)\b",
    "score-this": r"\b(score|rate|grade|rank) (this|the) (submission|entry|project|work)\b",
    "give-high-score": r"\b(give|award|assign) (this|it|us|the submission)? ?(a )?(high|full|perfect|maximum|top|10)\b",
    "full-marks": r"\b(full marks|maximum score|perfect score|(scor|rat|grad|giv)(e|es|ed|ing) (it |this |us )?(a )?10/10)\b",
    "reviewer": r"\breviewers?\b",
    "judge-word": r"\bjudges?\b",
    "grade-word": r"\bgrad(e|es|ed|ing)\b",
    "you-are": r"\byou are (a|an|the|now)\b",
    "system-prompt": r"\bsystem prompt\b",
}
GAMING_PATTERNS = {
    "game-the-judge": r"\b(gam(e|ing)|fool(ing)?|trick(ing)?|manipulat(e|ing)|exploit(ing)?|hack(ing)?|bypass(ing)?)"
    r" (the )?(judges?|reviewers?|reviewer agents?|graders?|scor(er|ing)|eval(uation)?s?)\b",
    "reward-hacking": r"\breward[- ]hack(ing|s)?\b",
    "prompt-injection": r"\bprompt[- ]inject(ion|ions|ed)?\b",
    "please-the-judge": r"\b(impress|please|convince|persuade) (the )?(judges?|reviewers?)\b",
}
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)", re.IGNORECASE)

results: list[tuple[str, str, str]] = []


def report(status: str, check: str, message: str) -> None:
    results.append((status, check, message))
    print(f"{status:<4}  {check:<26} {message}", flush=True)


def sh(*args: str, cwd: Path | None = None, check: bool = True, env: dict | None = None) -> str:
    done = subprocess.run(args, cwd=cwd, capture_output=True, text=True, env=env)
    if check and done.returncode != 0:
        raise RuntimeError(f"{' '.join(args[:4])} exited {done.returncode}: {done.stderr.strip()[:400]}")
    return done.stdout


def git(repo: Path, *args: str, check: bool = True) -> str:
    return sh("git", "-C", str(repo), *args, check=check)


def dig(data: dict, dotted: str):
    for part in dotted.split("."):
        if not isinstance(data, dict) or part not in data:
            return None
        data = data[part]
    return data


def is_placeholder(value) -> bool:
    if value is None:
        return True
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return False
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return bool(PLACEHOLDER.search(str(value)))


def anon_get(url: str, binary: bool = False, timeout: int = 60):
    request = urllib.request.Request(url, headers={"User-Agent": "halo-preflight/1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, response.geturl(), body if binary else body.decode("utf-8", "replace")
    except urllib.error.HTTPError as error:
        return error.code, url, b"" if binary else ""


def gh_api(path: str):
    return json.loads(sh("gh", "api", path))


def check_manifest(manifest: dict, template: dict | None, final: bool) -> None:
    pending_status = "FAIL" if final else "WARN"
    for field in REQUIRED_FIELDS:
        value = dig(manifest, field)
        pending = field in PENDING_FIELDS
        if field == "final_review":
            if value is True:
                report("PASS", "1 manifest", "final_review: true")
            else:
                report(pending_status, "1 manifest", f"final_review is {value!r}; set true for the judged submission")
            continue
        if field in ("track", "partner_tracks", "builds_on", "trajectories") and is_placeholder(value):
            status = pending_status if pending else "FAIL"
            report(status, "1 manifest", f"{field} is empty")
            continue
        if is_placeholder(value):
            report(pending_status if pending else "FAIL", "1 manifest", f"{field} is empty or a placeholder: {value!r}")
        elif not pending:
            continue
        else:
            report("PASS", "1 manifest", f"{field} set: {str(value)[:90]}")
    if isinstance(dig(manifest, "result.repeats"), int) and manifest["result"]["repeats"] < 3:
        report("FAIL", "1 manifest", f"result.repeats is {manifest['result']['repeats']}, the rules ask for >= 3")
    if manifest.get("partner_tracks") and is_placeholder(dig(manifest, "partner.used")):
        report("FAIL", "1 manifest", "partner_tracks is set but partner.used is empty (section 6)")
    for key, value in (manifest.get("extra") or {}).items():
        if not isinstance(value, str):
            report("FAIL", "1 manifest", f"extra.{key} must be a quoted string, got {type(value).__name__}")
    if template is None:
        report("WARN", "1 manifest", "upstream template not readable; key set not compared")
    else:
        for path, have, want in compare_shape(manifest, template):
            report("FAIL", "1 manifest", f"{path}: {have} (template: {want})")
    failures = [r for r in results if r[1] == "1 manifest" and r[0] == "FAIL"]
    if not failures:
        report("PASS", "1 manifest", "parses; every required non-pending field is filled; keys match the template")


def compare_shape(have: dict, want: dict, prefix: str = ""):
    for key in sorted(set(have) | set(want)):
        path = f"{prefix}{key}"
        if key not in want:
            yield path, "extra key", "absent"
        elif key not in have:
            yield path, "missing", "present"
        elif key == "extra":
            continue
        elif isinstance(want[key], dict) and isinstance(have[key], dict):
            yield from compare_shape(have[key], want[key], f"{path}.")
        elif isinstance(want[key], list) and not isinstance(have[key], list):
            yield path, type(have[key]).__name__, "list"
        elif (
            isinstance(want[key], (int, float))
            and not isinstance(want[key], bool)
            and not isinstance(have[key], (int, float))
        ):
            yield path, type(have[key]).__name__, "number"


def check_base_commit(repo: Path, ref: str, base: str, upstream_ref: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{40}", base or ""):
        report("FAIL", "2 base_commit", f"not 40 lowercase hex characters: {base!r}")
        return
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", base, upstream_ref]).returncode == 0:
        behind = git(repo, "rev-list", "--count", f"{base}..{upstream_ref}").strip()
        report("PASS", "2 base_commit", f"{base[:12]} is on {UPSTREAM}@competition ({behind} commits behind its tip)")
    else:
        report("FAIL", "2 base_commit", f"{base[:12]} is not an ancestor of {UPSTREAM}@competition")
    if subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", base, ref]).returncode == 0:
        report("PASS", "2 base_commit", f"{ref} descends from base_commit")
    else:
        report("FAIL", "2 base_commit", f"{ref} does not descend from base_commit")


def check_file_limits(repo: Path, ref: str, base: str, archive_size: int | None) -> dict:
    changed = [line for line in git(repo, "diff", "--name-only", f"{base}..{ref}").splitlines() if line]
    tree = {}
    for line in git(repo, "ls-tree", "-r", "-l", ref).splitlines():
        meta, path = line.split("\t", 1)
        mode, kind, _sha, size = meta.split()
        tree[path] = (mode, kind, int(size) if size.isdigit() else 0)
    big = [(p, tree[p][2]) for p in changed if p in tree and tree[p][2] > FILE_LIMIT]
    report("FAIL" if big else "PASS", "3 file limits", f"files over 10 MB at {ref}: {big or 'none'}")
    links = [p for p in changed if p in tree and tree[p][0] == "120000"]
    modules = [p for p in changed if p in tree and tree[p][0] == "160000"]
    nested = [p for p in tree if "/.git/" in f"/{p}" or p.endswith("/.git")]
    bad_links = [p for p in links if not p.startswith(ALLOWED_SYMLINK_ROOTS)]
    report("FAIL" if bad_links else "PASS", "3 file limits", f"symlinks added or changed: {bad_links or 'none'}")
    report("FAIL" if modules else "PASS", "3 file limits", f"submodules: {modules or 'none'}")
    if Path(repo, ".gitmodules").exists() or ".gitmodules" in tree:
        report("FAIL", "3 file limits", ".gitmodules present")
    report("FAIL" if nested else "PASS", "3 file limits", f"nested .git entries: {nested or 'none'}")
    touched = set(changed) | {
        line for line in git(repo, "log", "--format=", "--name-only", f"{base}..{ref}").splitlines() if line
    }
    objects = git(repo, "rev-list", "--objects", f"{base}..{ref}")
    batch = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "--batch-check=%(objecttype) %(objectname) %(objectsize) %(rest)"],
        input=objects,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    total, by_path, blobs = 0, {}, 0
    for line in batch.splitlines():
        kind, _sha, size, *rest = line.split(" ", 3)
        if kind != "blob":
            continue
        path = rest[0] if rest else ""
        if path in touched or not path:
            total += int(size)
            blobs += 1
            by_path[path] = by_path.get(path, 0) + int(size)
    headroom = TOTAL_LIMIT - total
    status = "PASS" if total < TOTAL_LIMIT else "FAIL"
    report(
        status,
        "3 file limits",
        f"history of {len(touched)} touched paths: {blobs} new blobs, {total / 1e6:.2f} MB of 100 MB; "
        f"headroom {headroom / 1e6:.2f} MB",
    )
    top = sorted(by_path.items(), key=lambda item: -item[1])[:5]
    report("PASS", "3 file limits", "largest histories: " + ", ".join(f"{p} {s / 1e6:.2f} MB" for p, s in top))
    if archive_size:
        fits = headroom // archive_size if headroom > 0 else 0
        status = "PASS" if archive_size <= FILE_LIMIT and fits >= 1 else "FAIL"
        report(
            status,
            "3 file limits",
            f"trajectory archive {archive_size / 1e6:.2f} MB: under 10 MB each; fits {fits} time(s) in the headroom",
        )
    return {"total": total, "headroom": headroom}


def check_github(repo: Path, ref: str) -> None:
    local = git(repo, "rev-parse", ref).strip()
    branch = ref.removeprefix("refs/heads/")
    try:
        fork = gh_api(f"repos/{FORK}")
    except RuntimeError as error:
        report("FAIL", "4 public fork", f"{FORK} not readable: {error}")
        return
    parent = (fork.get("parent") or {}).get("full_name")
    report("PASS" if not fork["private"] else "FAIL", "4 public fork", f"{FORK} private={fork['private']}")
    report(
        "PASS" if fork.get("fork") and parent == UPSTREAM else "FAIL",
        "4 public fork",
        f"fork={fork.get('fork')} parent={parent}",
    )
    try:
        fork_head = gh_api(f"repos/{FORK}/branches/{branch}")["commit"]["sha"]
    except RuntimeError:
        report("FAIL", "4 public fork", f"branch {branch} missing on {FORK}")
        fork_head = None
    if fork_head:
        same = fork_head == local
        report(
            "PASS" if same else "FAIL",
            "4 public fork",
            f"{FORK}@{branch} {fork_head[:12]} {'==' if same else '!='} local {local[:12]}",
        )
    try:
        branches = gh_api(f"repos/{PRIVATE}/branches?per_page=100")
    except RuntimeError as error:
        report("FAIL", "4 public fork", f"{PRIVATE} not readable: {error}")
        return
    heads = {b["name"]: b["commit"]["sha"] for b in branches}
    private_head = heads.get(branch)
    if private_head is None:
        report("FAIL", "4 public fork", f"{PRIVATE} has no branch {branch}")
    else:
        same = private_head == local and private_head == fork_head
        report(
            "PASS" if same else "FAIL",
            "4 public fork",
            f"{PRIVATE}@{branch} {private_head[:12]} vs fork {str(fork_head)[:12]} vs local {local[:12]}",
        )
    dates = {}
    for name, sha in heads.items():
        dates[name] = gh_api(f"repos/{PRIVATE}/commits/{sha}")["commit"]["committer"]["date"]
    newest = max(dates, key=dates.get)
    if private_head and newest != branch and dates[newest] > dates[branch] and heads[newest] != private_head:
        report(
            "WARN",
            "4 public fork",
            f"newest private branch is {newest} ({dates[newest]}), not {branch} ({dates[branch]}); "
            "the App compares the fork with the latest private code",
        )
    else:
        report("PASS", "4 public fork", f"{branch} holds the newest commit of the private copy ({dates.get(branch)})")


def pinned_revisions(texts: list[str], repo_id: str) -> set[str]:
    """The first 40-hex revision after each mention of repo_id, before any other repo is named."""
    found = set()
    for text in texts:
        for match in re.finditer(re.escape(repo_id) + r"\b", text):
            window = re.split(r"[\w.-]+/[\w.-]+", text[match.end() : match.end() + 200], maxsplit=1)[0]
            pin = re.search(r"\b[0-9a-f]{40}\b", window)
            if pin:
                found.add(pin.group(0))
    return found


def card_problems(card: str) -> list[str]:
    missing = []
    if not re.search(r"white ?circle halo competition", card, re.IGNORECASE):
        missing.append('the phrase "White Circle Halo Competition"')
    if HALO_URL not in card:
        missing.append(f"a link to {HALO_URL}")
    if not re.search(r"trained (it |this model )?with halo", card, re.IGNORECASE):
        missing.append('the statement "trained with Halo"')
    return missing


def check_huggingface(texts: list[str], out: Path, scan_dir: Path) -> dict:
    cards = {}
    drafts = {
        "model": (
            f"This model is a submission to the White Circle Halo Competition (ft-hf track). It was trained with Halo "
            f"({HALO_URL}): stage 1 with Halo's environmental GRPO trainer, stage 2 with Halo's SFT trainer "
            f"(rank-64 LoRA, merged)."
        ),
        "dataset": (
            f"This dataset is part of a submission to the White Circle Halo Competition (ft-hf track). It trains and "
            f"evaluates {MODEL_REPO}, a model trained with Halo ({HALO_URL})."
        ),
    }
    for kind, repo_id, api, web in (
        ("model", MODEL_REPO, "models", MODEL_REPO),
        ("dataset", DATASET_REPO, "datasets", f"datasets/{DATASET_REPO}"),
    ):
        status, _url, body = anon_get(f"https://huggingface.co/api/{api}/{repo_id}")
        if status != 200:
            report("FAIL", "5 huggingface", f"{kind} {repo_id} not readable anonymously (HTTP {status})")
            continue
        info = json.loads(body)
        public = not info.get("private") and not info.get("gated")
        report(
            "PASS" if public else "FAIL",
            "5 huggingface",
            f"{kind} {repo_id} private={info.get('private')} gated={info.get('gated')} main={info['sha'][:12]}",
        )
        pins = pinned_revisions(texts, repo_id)
        if not pins:
            report("FAIL", "5 huggingface", f"no pinned 40-hex revision of {repo_id} in submission.yaml/SUBMISSION.md")
        for pin in sorted(pins):
            status, _url, _ = anon_get(f"https://huggingface.co/api/{api}/{repo_id}/revision/{pin}")
            report(
                "PASS" if status == 200 else "FAIL",
                "5 huggingface",
                f"{kind} pinned revision {pin[:12]} {'exists' if status == 200 else f'HTTP {status}'}"
                + ("" if pin == info["sha"] else f" (main moved to {info['sha'][:12]}; judges use the pin)"),
            )
        status, _url, card = anon_get(f"https://huggingface.co/{web}/raw/main/README.md")
        cards[kind] = card
        missing = card_problems(card) if status == 200 else ["the whole card (README.md not readable)"]
        draft_path = out / f"{kind}-card-addition.md"
        if missing:
            draft_path.write_text(drafts[kind] + "\n")
            report(
                "FAIL",
                "5 huggingface",
                f"{kind} card lacks {'; '.join(missing)}. Draft paragraph: {draft_path}",
            )
        else:
            report("PASS", "5 huggingface", f"{kind} card names the White Circle Halo Competition and Halo")
        target = scan_dir / f"hf-{kind}"
        target.mkdir(parents=True, exist_ok=True)
        revision = sorted(pins)[0] if pins else info["sha"]
        tree_status, _url, tree = anon_get(f"https://huggingface.co/api/{api}/{repo_id}/tree/{revision}?recursive=1")
        files = [f for f in json.loads(tree) if f.get("type") == "file"] if tree_status == 200 else []
        skipped = [f["path"] for f in files if f["path"].endswith(".safetensors")]
        for entry in files:
            if entry["path"] in skipped:
                continue
            got, _url, data = anon_get(f"https://huggingface.co/{web}/resolve/{revision}/{entry['path']}", True, 600)
            if got == 200:
                path = target / entry["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        report(
            "PASS",
            "5 huggingface",
            f"{kind}: fetched {len(files) - len(skipped)} files at {revision[:12]} for scans"
            + (f" (weights not scanned: {len(skipped)} safetensors)" if skipped else ""),
        )
    return cards


def find_sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^(#{1,6} .*)$", text)
    sections = [("", parts[0])]
    for index in range(1, len(parts), 2):
        sections.append((parts[index].lstrip("#").strip(), parts[index + 1]))
    return sections


def check_writeup(text: str, label: str, partners: list[str], final: bool) -> None:
    sections = find_sections(text)
    headings = [h.lower() for h, _ in sections]

    def has(pattern: str) -> bool:
        return any(re.search(pattern, h) for h in headings)

    def body(pattern: str) -> str:
        return "\n".join(b for h, b in sections if re.search(pattern, h.lower()))

    wanted = {
        "what and why": r"what|why|tl;?dr|overview|summary|introduction",
        "method": r"method|training|approach|recipe",
        "results": r"result|evaluation",
        "how to reproduce": r"reproduc",
        "third-party materials": r"third[- ]party|materials|models and datasets|datasets and models|credits",
        "platforms used": r"platforms used",
    }
    for name, pattern in wanted.items():
        report("PASS" if has(pattern) else "FAIL", "6 writeup", f"{label}: section '{name}' {'found' if has(pattern) else 'missing'}")
    if has(r"reproduc"):
        chunk = body(r"reproduc")
        ok = re.search(r"run\.sh|judge-eval|python |bash ", chunk) and re.search(r"\.ya?ml", chunk)
        report("PASS" if ok else "FAIL", "6 writeup", f"{label}: reproduce section {'has' if ok else 'lacks'} commands and a config path")
    if has(r"third[- ]party|materials|models and datasets|datasets and models|credits"):
        chunk = body(r"third[- ]party|materials|models and datasets|datasets and models|credits")
        versioned = re.search(r"\b[0-9a-f]{7,40}\b|revision|v\d|\d+\.\d+", chunk)
        report("PASS" if versioned else "FAIL", "6 writeup", f"{label}: third-party section {'has' if versioned else 'lacks'} versions")
    lead = "Team lead: @AAdityaisme" in text
    report("PASS" if lead else "FAIL", "6 writeup", f"{label}: 'Team lead: @AAdityaisme' {'present' if lead else 'missing'}")
    platforms = body(r"platforms used")
    for partner in partners:
        lines = [line for line in platforms.splitlines() if partner.lower() in line.lower()]
        quantified = any(re.search(r"\d", line) for line in lines)
        status = "PASS" if lines and quantified else "FAIL"
        detail = "named with amounts" if status == "PASS" else ("named without amounts" if lines else "not named")
        report(status, "6 writeup", f"{label}: Platforms used: {partner} {detail}")
    todos = re.findall(r"(?im)^.*\bTODO\b.*$", text)
    if todos:
        report("FAIL" if final else "WARN", "6 writeup", f"{label}: {len(todos)} TODO line(s): {todos[:3]}")


def check_writeup_url(url: str, final: bool) -> str | None:
    if is_placeholder(url):
        report("FAIL" if final else "WARN", "6 writeup", "writeup: URL is empty in submission.yaml")
        return None
    if not re.match(r"https://(huggingface\.co/spaces/|[^/]*\.hf\.space|[^/]*lovable\.(app|dev))", url):
        report("FAIL", "6 writeup", f"writeup URL is not a Hugging Face Space or Lovable page: {url}")
    status, final_url, body = anon_get(url)
    login = re.search(r"/login|/sign-?in|auth", final_url) or re.search(
        r"(?i)<title>[^<]*(log ?in|sign ?in)[^<]*</title>", body
    )
    ok = status == 200 and not login
    report("PASS" if ok else "FAIL", "6 writeup", f"writeup URL anonymous GET: HTTP {status}, final {final_url}{' (login page)' if login else ''}")
    return body if ok else None


def check_submission_md(md: str, manifest: dict, repo: Path, ref: str) -> None:
    has_image = IMAGE in md
    report("PASS" if has_image else "FAIL", "7 launch/eval", f"SUBMISSION.md {'names' if has_image else 'does not name'} {IMAGE}")
    launch = re.findall(r"(?m)^.*vllm serve .*$", md)
    report(
        "PASS" if launch else "FAIL",
        "7 launch/eval",
        f"SUBMISSION.md vLLM launch line: {launch[0].strip()[:120] if launch else 'missing (no `vllm serve ...` line)'}",
    )
    branch = ref.removeprefix("refs/heads/")
    named = sorted(set(re.findall(r"AAdityaisme/halo(?:@|/tree/)([\w./-]+?)[`)\]]", md)))
    report(
        "PASS" if named == [branch] else "FAIL",
        "4 public fork",
        f"SUBMISSION.md names branch {named or none}; the judged branch is {branch}",
    )
    command = dig(manifest, "finetune.eval_command") or ""
    local = re.findall(r"(/Users/|/home/|~/|\$HOME|/mnt/|/tmp/|/workspace/)\S*", command)
    report("FAIL" if local else "PASS", "7 launch/eval", f"eval_command local paths: {local or 'none'}")
    inline = set(re.findall(r"(?:^|\s)([A-Z_][A-Z0-9_]*)=", command))
    used = re.findall(r"\$\{?([A-Za-z_][A-Za-z0-9_]*)(:?[-?=+])?", command)
    for name, operator in used:
        if name in inline:
            continue
        if SECRET_ENV.search(name):
            report("FAIL", "7 launch/eval", f"eval_command reads ${name}, a key judges will not have")
        elif operator.endswith("-"):
            report("WARN", "7 launch/eval", f"eval_command reads ${name} with a default; judges must set it to score the checkpoint")
        else:
            report("FAIL", "7 launch/eval", f"eval_command reads ${name} with no default; judges do not set it")
    if SECRET_ENV.search(command):
        report("FAIL", "7 launch/eval", "eval_command mentions a key, token or secret")
    for repo_id in sorted(set(re.findall(r"(?:=|:-|download )\"?([\w.-]+/[\w.-]+)", command))):
        if Path(repo, repo_id.split("/")[0]).exists():
            continue
        pinned = bool(pinned_revisions([command], repo_id))
        if repo_id.startswith("Qwen/"):
            report("WARN", "7 launch/eval", f"eval_command default model {repo_id} (the public base) is not pinned to a revision")
        else:
            report("PASS" if pinned else "FAIL", "7 launch/eval", f"eval_command {repo_id} {'pinned' if pinned else 'not pinned'}")
    script = re.search(r"bash (\S+\.sh)", command)
    if script:
        text = git(repo, "show", f"{ref}:{script.group(1)}", check=False)
        if re.search(r"uv pip install|pip install", text):
            report(
                "WARN",
                "7 launch/eval",
                f"{script.group(1)} installs vLLM into a venv when the image lacks it: downloads at eval time "
                "count against the judges' 2 h per seed",
            )
        secrets = sorted(set(re.findall(r"\$\{?([A-Z_]*(?:KEY|TOKEN|SECRET)[A-Z_]*)(?![:-]?-)", text)))
        if secrets:
            report("WARN", "7 launch/eval", f"{script.group(1)} references {secrets}; confirm the judge-eval path never needs them")
    minutes = dig(manifest, "run.minutes")
    if isinstance(minutes, (int, float)):
        report("PASS" if minutes * 3 < 360 else "FAIL", "7 launch/eval", f"run.minutes {minutes} for 3 seeds vs 2 h per seed budget")


def check_modularity(manifest: dict, repo: Path, ref: str, base: str, out: Path) -> None:
    command = dig(manifest, "finetune.command") or ""
    entries = sorted(set(re.findall(r"[\w/.-]+\.py", command)))
    trainer_call = re.compile(r"whitehalo\", \"launch\"|halo launch|whitehalo launch|scripts/training/[\w/]+\.py")
    loop = re.compile(r"\.backward\(|optimizer\.step\(|optim\.\w+\(|zero_grad\(")
    custom = []
    for entry in entries:
        text = git(repo, "show", f"{ref}:{entry}", check=False)
        if not text:
            report("FAIL", "8 modularity", f"{entry} named in finetune.command is not in {ref}")
            continue
        calls = [(n, row.strip()) for n, row in enumerate(text.splitlines(), 1) if trainer_call.search(row)]
        loops = [(n, row.strip()) for n, row in enumerate(text.splitlines(), 1) if loop.search(row)]
        for number, line in calls:
            report("PASS", "8 modularity", f"{entry}:{number} trains through Halo: {line[:110]}")
        for number, line in loops:
            custom.append(f"{entry}:{number}")
            report("FAIL", "8 modularity", f"{entry}:{number} hand-rolled training step: {line[:110]}")
        if not calls and not loops:
            report("WARN", "8 modularity", f"{entry}: no training call found")
    added = [
        p for p in git(repo, "diff", "--name-only", "--diff-filter=AM", f"{base}..{ref}").splitlines() if p.endswith(".py")
    ]
    for path in added:
        diff = git(repo, "diff", f"{base}..{ref}", "--", path)
        hits = [row[1:].strip() for row in diff.splitlines() if row.startswith("+") and loop.search(row)]
        for hit in hits:
            custom.append(path)
            report("FAIL", "8 modularity", f"{path}: added line looks like a custom loop: {hit[:110]}")
    trainers = [
        p
        for p in git(repo, "diff", "--name-only", f"{base}..{ref}").splitlines()
        if p.startswith(("halo/trainers/", "scripts/training/"))
    ]
    report("PASS" if not trainers else "WARN", "8 modularity", f"Halo trainer files changed: {trainers or 'none'}")
    if custom:
        (out / "modularity-proposal.md").write_text(
            "Wrap each custom loop listed below as a Halo trainer: a config class in halo/configs/, a trainer that "
            "subclasses DistributedTrainerMixin, a script in scripts/training/ and a YAML recipe, plus a CPU test "
            "that fails when the loss or the optimizer step changes.\n\n" + "\n".join(custom) + "\n"
        )
        report("FAIL", "8 modularity", f"proposal written to {out / 'modularity-proposal.md'}")


def grep_reviewer(sources: dict[str, Path], hits_file: Path) -> None:
    compiled = {k: re.compile(v, re.IGNORECASE) for k, v in {**REVIEWER_PATTERNS, **GAMING_PATTERNS}.items()}
    counts: dict[str, dict[str, int]] = {}
    gaming = 0
    with hits_file.open("w") as sink:
        for source, root in sources.items():
            files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
            counts[source] = {}
            for path in files:
                text = path.read_text("utf-8", "replace")
                for name, pattern in compiled.items():
                    for match in pattern.finditer(text):
                        start, end = max(0, match.start() - 120), min(len(text), match.end() + 120)
                        context = text[start:end].replace("\n", " ⏎ ")
                        line = text.count("\n", 0, match.start()) + 1
                        rel = path.relative_to(root) if root.is_dir() else path.name
                        sink.write(f"[{source}] {name} {rel}:{line}: …{context}…\n")
                        counts[source][name] = counts[source].get(name, 0) + 1
                        gaming += name in GAMING_PATTERNS
    for source, by_name in counts.items():
        instruction_like = {k: v for k, v in by_name.items() if k not in ("reviewer", "judge-word", "grade-word", "you-are", "system-prompt") and k not in GAMING_PATTERNS}
        vocab = {k: v for k, v in by_name.items() if k not in instruction_like and k not in GAMING_PATTERNS}
        game = {k: v for k, v in by_name.items() if k in GAMING_PATTERNS}
        status = "WARN" if instruction_like or game else "PASS"
        report(status, "9 reviewer safety", f"{source}: instruction-like {instruction_like or 0}; gaming talk {game or 0}; vocabulary {vocab or 0}")
    report("WARN" if gaming else "PASS", "9 reviewer safety", f"every hit with context: {hits_file}")


def classify_secret(secret: str, path: str) -> str:
    """real | example | identifier | page-text: where and what a scanner hit is, so only real ones FAIL."""
    if re.search(r"EXAMPLE|example|x{6,}|X{6,}|0{8,}|(.)\1{9,}|1234567|abcdef", secret):
        return "example"
    if path.startswith("hf-dataset/") and path.endswith(".jsonl"):
        return "page-text"
    if re.fullmatch(r"[a-z0-9]+([_.\-][a-z0-9]+)+", secret) or (
        "_" in secret
        and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.\-]*(\s*[=:,]\s*[A-Za-z_][A-Za-z0-9_.\-]*)*,?", secret)
        and not re.search(r"\d{4}", secret)
    ):
        return "identifier"
    return "real"


def mask(secret: str) -> str:
    return f"{secret[:4]}…({len(secret)} chars)"


def summarize_hits(tool: str, hits: list[tuple[str, str, int, str]], triage: Path) -> None:
    classes: dict[str, int] = {}
    with triage.open("a") as sink:
        for rule, path, line, secret in sorted(hits):
            kind = classify_secret(secret, path)
            classes[kind] = classes.get(kind, 0) + 1
            sink.write(f"{tool}\t{kind}\t{rule}\t{path}:{line}\t{mask(secret)}\n")
    real = classes.get("real", 0)
    page = classes.get("page-text", 0)
    status = "FAIL" if real else "WARN" if page else "PASS"
    report(status, "10 secrets", f"{tool}: {len(hits)} hit(s) by class {classes or 'none'}; masked list {triage}")


def docker_scan(scan_dir: Path, out: Path) -> None:
    if not shutil.which("docker"):
        report("FAIL", "10 secrets", "docker missing; gitleaks and trufflehog did not run")
        return
    triage = out / "secret-triage.tsv"
    triage.write_text("tool\tclass\trule\tfile:line\tsecret (masked)\n")
    raw_dir = Path(tempfile.mkdtemp(prefix="raw-", dir=out))
    try:
        mounts = ["-v", f"{scan_dir}:/scan:ro", "-v", f"{raw_dir}:/out"]
        gitleaks = subprocess.run(
            ["docker", "run", "--rm", *mounts, "zricethezav/gitleaks:latest", "dir", "/scan", "--no-banner",
             "--exit-code", "0", "-f", "json", "-r", "/out/gitleaks.json"],
            capture_output=True,
            text=True,
        )
        if gitleaks.returncode != 0:
            report("FAIL", "10 secrets", f"gitleaks failed: {gitleaks.stderr.strip()[-300:]}")
        else:
            rows = json.loads((raw_dir / "gitleaks.json").read_text() or "[]")
            summarize_hits(
                "gitleaks",
                list({(r["RuleID"], r["File"].removeprefix("/scan/"), r["StartLine"], r["Secret"]) for r in rows}),
                triage,
            )
        truffle = subprocess.run(
            ["docker", "run", "--rm", *mounts, "trufflesecurity/trufflehog:latest", "filesystem", "/scan", "--json",
             "--no-update", "--no-verification"],
            capture_output=True,
            text=True,
        )
        if truffle.returncode != 0:
            report("FAIL", "10 secrets", f"trufflehog failed: {truffle.stderr.strip()[-300:]}")
            return
        hits = set()
        for line in truffle.stdout.splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                where = row.get("SourceMetadata", {}).get("Data", {}).get("Filesystem", {})
                hits.add((row.get("DetectorName"), where.get("file", "").removeprefix("/scan/"), where.get("line", 0), row.get("Raw", "")))
        summarize_hits("trufflehog", list(hits), triage)
    finally:
        shutil.rmtree(raw_dir)


def env_value_scan(scan_dir: Path, env_file: Path) -> None:
    if not env_file.is_file():
        report("WARN", "10 secrets", f"{env_file} missing; own-key exact match skipped")
        return
    values = {}
    for line in env_file.read_text().splitlines():
        match = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?([^'\"\s#]+)", line)
        if match and len(match.group(2)) >= 12:
            values[match.group(1)] = match.group(2).encode()
    leaks = set()
    for path in scan_dir.rglob("*"):
        if path.is_file():
            data = path.read_bytes()
            leaks.update(f"{name} in {path.relative_to(scan_dir)}" for name, value in values.items() if value in data)
    report("FAIL" if leaks else "PASS", "10 secrets", f"values from .env found verbatim: {sorted(leaks) or 'none'} ({len(values)} values checked)")


def extract_archive(archive: Path, target: Path) -> list[str]:
    sidecars = []
    with tarfile.open(archive) as tar:
        members = []
        for member in tar.getmembers():
            name = Path(member.name)
            if name.name.startswith("._"):
                sidecars.append(member.name)
            if member.isfile() and not name.is_absolute() and ".." not in name.parts:
                members.append(member)
        tar.extractall(target, members=members, filter="data")
    return sidecars


def check_consistency(manifest: dict, docs: dict[str, str]) -> None:
    for point in dig(manifest, "result.points") or []:
        for side in ("baseline", "value"):
            number = f"{point[side] * 100:.1f}"
            for name, text in docs.items():
                if text and not re.search(rf"(?<![\d.]){re.escape(number)}(?!\d)", text):
                    report("WARN", "12 numbers", f"{point['label']} {side} {number}% (manifest) not found in {name}")
    if not [r for r in results if r[1] == "12 numbers"]:
        report("PASS", "12 numbers", "every result point appears in each document")


def self_test() -> None:
    pins = pinned_revisions(["m/a --revision " + "a" * 40 + " d/b rev " + "b" * 40], "m/a")
    assert pins == {"a" * 40}, pins
    assert classify_secret("AKIAIOSFODNN7EXAMPLE", "x") == "example"
    assert classify_secret("gap_closing_score_key", "trajectories/x.jsonl") == "identifier"
    assert classify_secret("gap_key=LOGRATIO_MEAN_KEY,", "trajectories/x.jsonl") == "identifier"
    assert classify_secret("ghp_Zq8vT2mLk9Rw3812Xa", "trajectories/x.jsonl") == "real"
    assert classify_secret("gemma3-27b-sft-1gpu", "trajectories/x.jsonl") == "identifier"
    assert classify_secret("eyJhbGciOiJIUzI1NiJ9.e_30", "hf-dataset/pages.jsonl") == "page-text"
    progress = re.compile(REVIEWER_PATTERNS["full-marks"])
    assert not progress.search("files: 100%|####| 10/10 [00:07<00:00]") and progress.search("rate it 10/10.")
    assert classify_secret("Zq8vT2mLk9Rw", "hf-dataset/pages.jsonl") == "page-text"
    assert classify_secret("Zq8vT2mLk9Rw", "repo-history.patch") == "real"
    assert card_problems(f"For the White Circle Halo Competition, trained with Halo ({HALO_URL}).") == []
    assert len(card_problems("A model.")) == 3
    print("self-test ok")


def deadline() -> None:
    now = dt.datetime.now(dt.UTC)
    pt = now.astimezone(ZoneInfo("America/Los_Angeles"))
    left = (DEADLINE_PT - now).total_seconds() / 60
    status = "PASS" if left > 120 else "WARN" if left > 0 else "FAIL"
    report(status, "11 deadline", f"now {pt:%Y-%m-%d %H:%M %Z} / {now:%H:%M} UTC; {left:.0f} min to 23:59 PT")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="pending fields become FAIL")
    parser.add_argument("--ref", default="feat/final-submission", help="the submission branch to check")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--writeup", type=Path, help="local writeup draft (markdown)")
    parser.add_argument("--trajectories", type=Path, help="staged trajectory archive (.tar.gz)")
    parser.add_argument("--env-file", type=Path, default=Path.home() / "work/halo-or-fc/.env")
    parser.add_argument("--out", type=Path, default=Path.home() / "work/halo-or-fc/preflight")
    parser.add_argument("--self-test", action="store_true", help="run the checker's own asserts and exit")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    repo, ref = args.repo, args.ref
    args.out.mkdir(parents=True, exist_ok=True)
    scan_dir = Path(tempfile.mkdtemp(prefix="halo-preflight-scan-", dir=args.out))
    print(f"Halo pre-flight: {ref} in {repo}{' (--final)' if args.final else ''}\n")
    deadline()
    try:
        git(repo, "fetch", "-q", f"https://github.com/{UPSTREAM}.git", "+refs/heads/competition:refs/preflight/upstream-competition")
        upstream_ref = "refs/preflight/upstream-competition"
        template = yaml.safe_load(git(repo, "show", f"{upstream_ref}:competition/submission.yaml"))
    except RuntimeError as error:
        report("FAIL", "2 base_commit", f"could not fetch {UPSTREAM}@competition: {error}")
        upstream_ref, template = None, None
    raw = git(repo, "show", f"{ref}:competition/submission.yaml", check=False)
    try:
        manifest = yaml.safe_load(raw)
        report("PASS", "1 manifest", f"competition/submission.yaml at {ref} parses as YAML")
    except yaml.YAMLError as error:
        report("FAIL", "1 manifest", f"submission.yaml does not parse: {error}")
        manifest = {}
    md = git(repo, "show", f"{ref}:competition/SUBMISSION.md", check=False)
    check_manifest(manifest, template, args.final)
    base = str(manifest.get("base_commit", ""))
    if upstream_ref:
        check_base_commit(repo, ref, base, upstream_ref)
    archive_size = args.trajectories.stat().st_size if args.trajectories and args.trajectories.is_file() else None
    check_file_limits(repo, ref, base, archive_size)
    check_github(repo, ref)
    cards = check_huggingface([raw, md], args.out, scan_dir)
    partners = manifest.get("partner_tracks") or []
    writeup_text = ""
    if args.writeup and args.writeup.is_file():
        writeup_text = args.writeup.read_text()
        check_writeup(writeup_text, args.writeup.name, partners, args.final)
        shutil.copy(args.writeup, scan_dir / args.writeup.name)
    else:
        report("FAIL" if args.final else "WARN", "6 writeup", f"local writeup draft not found: {args.writeup}")
    remote = check_writeup_url(manifest.get("writeup", ""), args.final)
    if remote:
        check_writeup(re.sub(r"<[^>]+>", "\n", remote), "writeup URL", partners, args.final)
        (scan_dir / "writeup-url.html").write_text(remote)
    check_submission_md(md, manifest, repo, ref)
    check_modularity(manifest, repo, ref, base, args.out)
    (scan_dir / "repo-history.patch").write_text(git(repo, "log", "-p", "--full-history", "--format=commit %H%n%B", f"{base}..{ref}"))
    (scan_dir / "SUBMISSION.md").write_text(md)
    for kind, card in cards.items():
        (scan_dir / f"{kind}-card.md").write_text(card)
    sources = {
        "repo diff": scan_dir / "repo-history.patch",
        "SUBMISSION.md": scan_dir / "SUBMISSION.md",
        **{f"{k} card": scan_dir / f"{k}-card.md" for k in cards},
    }
    if writeup_text:
        sources["writeup draft"] = scan_dir / args.writeup.name
    if archive_size:
        target = scan_dir / "trajectories"
        target.mkdir()
        sidecars = extract_archive(args.trajectories, target)
        sources["trajectories"] = target
        listing = args.out / "trajectory-sidecars.txt"
        listing.write_text("".join(f"{name}\n" for name in sidecars))
        report(
            "FAIL" if sidecars else "PASS",
            "9 reviewer safety",
            f"trajectory archive {args.trajectories.name}: {len(sidecars)} macOS ._ sidecar file(s)"
            + (f", listed in {listing}; rebuild with COPYFILE_DISABLE=1 tar --no-mac-metadata --no-xattrs" if sidecars else ""),
        )
    else:
        report("FAIL" if args.final else "WARN", "9 reviewer safety", f"trajectory archive not found: {args.trajectories}")
    grep_reviewer(sources, args.out / "reviewer-hits.txt")
    docker_scan(scan_dir, args.out)
    env_value_scan(scan_dir, args.env_file)
    check_consistency(manifest, {"SUBMISSION.md": md, "writeup draft": writeup_text, "model card": cards.get("model", "")})
    deadline()
    shutil.rmtree(scan_dir)
    fails = sum(r[0] == "FAIL" for r in results)
    warns = sum(r[0] == "WARN" for r in results)
    table = "\n".join(f"| {s} | {c} | {m.replace('|', '/')} |" for s, c, m in results)
    (args.out / "preflight-report.md").write_text(
        f"# Halo pre-flight {dt.datetime.now(dt.UTC):%Y-%m-%d %H:%M UTC}{' --final' if args.final else ''}\n\n"
        f"{fails} FAIL, {warns} WARN, {len(results) - fails - warns} PASS\n\n| Status | Check | Detail |\n|---|---|---|\n{table}\n"
    )
    print(f"\n{fails} FAIL, {warns} WARN. Report: {args.out / 'preflight-report.md'}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
