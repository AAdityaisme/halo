import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from competition.merge_soup import linear, merge_checkpoints, ties


def test_linear_mixes_in_float32_with_given_weights():
    a = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    b = torch.tensor([3.0, -2.0], dtype=torch.bfloat16)
    assert torch.equal(linear([a, b], [0.75, 0.25]), torch.tensor([1.5, 1.0]))
    assert torch.equal(linear([a, b], [1.5, -0.5]), torch.tensor([0.0, 4.0]))


def test_ties_trims_elects_sign_and_takes_weighted_disjoint_mean():
    base = torch.zeros(4)
    first = torch.tensor([4.0, -1.0, 2.0, 0.1])
    second = torch.tensor([2.0, 3.0, -6.0, 0.2])
    merged = ties(base, [first, second], [1.0, 1.0], density=0.75, scale=1.0)
    assert torch.allclose(merged, torch.tensor([3.0, 3.0, -6.0, 0.0]))
    weighted = ties(base + 1, [first + 1, second + 1], [2.0, 1.0], density=1.0, scale=0.5)
    assert torch.allclose(weighted, 1 + 0.5 * torch.tensor([10 / 3, 3.0, -6.0, 0.4 / 3]))


def write_model(directory, tensors, shards):
    directory.mkdir()
    weight_map = {}
    for shard, names in shards.items():
        save_file({name: tensors[name] for name in names}, directory / shard, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(names, shard))
    (directory / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (directory / "config.json").write_text("{}")
    (directory / "tokenizer.json").write_text("{}")
    (directory / "README.md").write_text("adapter card")


def test_merge_checkpoints_keeps_the_layout_of_the_first_model(tmp_path):
    names = ("embed", "norm")
    rft = {name: torch.full((2, 3), 2.0, dtype=torch.bfloat16) for name in names}
    other = {name: torch.zeros((2, 3), dtype=torch.bfloat16) for name in names}
    write_model(
        tmp_path / "rft",
        rft,
        {"model-00001-of-00002.safetensors": ["embed"], "model-00002-of-00002.safetensors": ["norm"]},
    )
    (tmp_path / "other").mkdir()
    save_file(other, tmp_path / "other/model.safetensors")
    out = tmp_path / "out"
    merge_checkpoints(
        out, {"rft": tmp_path / "rft", "other": tmp_path / "other"}, "linear", {"rft": 0.75, "other": 0.25}
    )
    merged = load_file(out / "model-00002-of-00002.safetensors")
    assert merged["norm"].dtype == torch.bfloat16 and torch.equal(
        merged["norm"], torch.full((2, 3), 1.5, dtype=torch.bfloat16)
    )
    assert sorted(path.name for path in out.iterdir()) == [
        "config.json",
        "merge.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
        "tokenizer.json",
    ]
    assert json.loads((out / "merge.json").read_text())["weights"] == {"rft": 0.75, "other": 0.25}


def test_merge_checkpoints_rejects_mismatched_tensors(tmp_path):
    write_model(tmp_path / "rft", {"w": torch.zeros(2)}, {"model.safetensors": ["w"]})
    (tmp_path / "other").mkdir()
    save_file({"w": torch.zeros(3)}, tmp_path / "other/model.safetensors")
    with pytest.raises(ValueError, match="shape"):
        merge_checkpoints(
            tmp_path / "out", {"rft": tmp_path / "rft", "other": tmp_path / "other"}, "linear", {"rft": 1, "other": 0}
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
