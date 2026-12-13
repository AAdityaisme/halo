"""Weight-space merges of safetensors checkpoints (linear soups, WiSE-FT, TIES), written in the first one's layout."""

import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

SKIPPED = {"README.md", "original_adapter_config"}
TIED = {"lm_head.weight"}


def linear(tensors, weights):
    return sum(weight * tensor.float() for weight, tensor in zip(weights, tensors, strict=True))


def ties(base, finetuned, weights, density, scale):
    base = base.float()
    vectors = torch.stack([tensor.float() - base for tensor in finetuned]).flatten(1)
    keep = max(1, round(density * vectors.shape[1]))
    threshold = vectors.abs().kthvalue(vectors.shape[1] - keep + 1, dim=1, keepdim=True).values
    vectors = vectors * (vectors.abs() >= threshold)
    weights = torch.tensor(weights, dtype=torch.float32).unsqueeze(1)
    agree = (torch.sign(vectors) == torch.sign((weights * vectors).sum(0))) & (vectors != 0)
    merged = (weights * vectors * agree).sum(0) / (weights * agree).sum(0).clamp(min=1e-12)
    return base + scale * merged.view(base.shape)


def tensor_files(directory):
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        return json.loads(index.read_text())["weight_map"]
    with safe_open(directory / "model.safetensors", "pt") as stream:
        return dict.fromkeys(stream.keys(), "model.safetensors")


def merge_checkpoints(out, sources, method, weights, density=1.0, scale=1.0, base=None):
    sources = {name: Path(directory) for name, directory in sources.items()}
    layout = {name: tensor_files(directory) for name, directory in sources.items()}
    reference = next(iter(sources))
    with ExitStack() as stack:
        handles = {
            (name, filename): stack.enter_context(safe_open(sources[name] / filename, "pt"))
            for name, files in layout.items()
            for filename in set(files.values())
        }

        def load(name, key):
            return handles[name, layout[name][key]].get_tensor(key)

        for name, files in layout.items():
            if set(files) - set(layout[reference]) - TIED or set(layout[reference]) - set(files):
                raise ValueError(f"{name} has different tensor names from {reference}")
            for key, filename in layout[reference].items():
                shape = handles[name, files[key]].get_slice(key).get_shape()
                if shape != handles[reference, filename].get_slice(key).get_shape():
                    raise ValueError(f"{key} shape differs between {name} and {reference}")
        out = Path(out)
        out.mkdir(parents=True)
        for filename in sorted(set(layout[reference].values())):
            merged = {}
            for key in sorted(k for k, f in layout[reference].items() if f == filename):
                tensors = [load(name, key) for name in weights]
                if method == "linear":
                    value = linear(tensors, list(weights.values()))
                else:
                    value = ties(load(base, key), tensors, list(weights.values()), density, scale)
                merged[key] = value.to(tensors[0].dtype).contiguous()
            save_file(merged, out / filename, metadata={"format": "pt"})
    for path in sources[reference].iterdir():
        if path.is_file() and path.suffix != ".safetensors" and path.name not in SKIPPED:
            shutil.copy2(path, out / path.name)
    recipe = {"method": method, "sources": {name: str(path) for name, path in sources.items()}, "weights": weights}
    if method == "ties":
        recipe.update(density=density, scale=scale, base=base)
    (out / "merge.json").write_text(json.dumps(recipe, indent=2) + "\n")
