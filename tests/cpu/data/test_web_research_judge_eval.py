"""Judge eval surfaces a failed server's logs before starting any episodes."""

import hashlib
import os
import subprocess
from pathlib import Path

import pytest


def test_judge_eval_reports_a_server_that_exits(tmp_path):
    checkout = Path(__file__).resolve().parents[3]
    example = Path("examples/grpo/environmental/web_research")
    (tmp_path / example).mkdir(parents=True)
    dataset = tmp_path / "hard"
    dataset.mkdir()
    row = b'{"question":"example"}\n'
    (dataset / "test.jsonl").write_bytes(row)
    (dataset / "SHA256SUMS").touch()
    (tmp_path / example / "hard-bundle.sha256").write_text(f"{hashlib.sha256(row).hexdigest()}  test.jsonl\n")
    (tmp_path / "Dockerfile.vllm").write_text("ARG VLLM_VERSION=1\n")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in {
        "vllm": "echo test-vllm-startup-failure >&2; exit 23",
        "python": "exit 1",
        "curl": "exit 7",
        "sleep": "exit 0",
    }.items():
        executable = bin_dir / name
        executable.write_text(f"#!/bin/bash\n{body}\n")
        executable.chmod(0o755)

    result = subprocess.run(
        ["bash", str(checkout / example / "run.sh"), "judge-eval", "test/model"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "WEB_RESEARCH_HARD": str(dataset),
            "SERVER": "vllm",
            "VLLM_VENV": str(tmp_path),
            "BASE_URL": "",
            "FRESH_SEED": "",
        },
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode != 0
    assert "server exited before" in result.stderr
    assert "test-vllm-startup-failure" in result.stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
