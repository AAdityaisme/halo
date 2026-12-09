#!/usr/bin/env python
"""Turn ``web_research`` eval trajectories (a teacher model run through ``eval_env.py --save_trajectories``) into SFT
rows: only the episodes whose answer a page they read states, with no fabricated citation and no White Circle policy
flagged, in the OpenAI tool-use shape (``messages`` with ``tool_calls``, ``tools``).

    python scripts/before_training/build_research_sft.py data/web-research/teacher/*.jsonl \\
        --output data/web-research/sft.jsonl
"""

import argparse
import json
from pathlib import Path

from halo.data.web_qa import save_jsonl
from halo.entrypoints.web_research_traces import research_sft_rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SFT rows from grounded web_research trajectories.")
    parser.add_argument("trajectories", nargs="+", help="Trajectory JSONL files eval_env.py wrote.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = research_sft_rows(args.trajectories)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_jsonl(args.output, rows)
    print(json.dumps({"rows": len(rows), "output": str(args.output)}))
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
