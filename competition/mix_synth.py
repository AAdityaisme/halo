"""Write an SFT mix: every stage-2 row, then ``--count`` constructed rows per pattern drawn with ``--seed``, in the
order the counts are given."""

# ruff: noqa: T201

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage2_sft", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True, help="build_synth.py outputs")
    parser.add_argument("--count", nargs="+", required=True, help="pattern=rows, e.g. multi_hop=252")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    keys = ("messages", "tools")
    by = defaultdict(list)
    for path in args.candidates:
        for row in map(json.loads, path.read_text().splitlines()):
            by[row["pattern"]].append(row)
    rng = random.Random(args.seed)
    picked = []
    for spec in args.count:
        pattern, count = spec.split("=")
        picked += rng.sample(by[pattern], int(count))
    stage2 = [json.loads(line) for line in args.stage2_sft.read_text().splitlines()]
    rows = [{k: r[k] for k in keys} for r in stage2 + picked]
    text = "".join(json.dumps(row) + "\n" for row in rows)
    args.output.write_text(text)
    print(f"{args.output}: {len(rows)} rows, {len(picked)} constructed ({len(picked) / len(rows):.1%}), sha256 {hashlib.sha256(text.encode()).hexdigest()}")


if __name__ == "__main__":
    main()
