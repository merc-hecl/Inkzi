import json
from pathlib import Path

VERSION = "2026-12-24"
DEFAULT = "flow"
MODELS = {
    "flow": ("Inkzi Flow · 行书", "inkzi-direct-curve-v1", "ink-curve3"),
    "clear": ("Inkzi Clear · 清书", "inkzi-direction-bpe-v1", "ink-b3"),
}


def model_paths(folder):
    folder = Path(folder)
    index = folder / "models.json"
    if not index.is_file():
        return {"default": folder}, "default"
    info = json.loads(index.read_bytes())
    if (
        info.get("format") != "inkzi-models-v1"
        or set(info["models"]) != MODELS.keys()
        or info["default"] not in MODELS
    ):
        raise ValueError("Invalid Inkzi model catalog")
    paths = {key: folder / key for key in info["models"]}
    for key, path in paths.items():
        release = json.loads((path / "manifest.json").read_bytes())["release"]
        completed = json.loads((path / "complete.json").read_bytes())
        if (
            release["id"] != key
            or release["version"] != info["version"]
            or completed["checkpoint_sha256"] != info["models"][key]["sha256"]
        ):
            raise ValueError(f"Unexpected release in {path}")
    return paths, info["default"]
