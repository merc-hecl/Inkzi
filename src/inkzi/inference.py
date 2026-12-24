"""Generate pen trajectories and export them as JSON, PNG, or SVG."""

import argparse
import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import torch

from .catalog import model_paths
from .datasets.direct_curve import DirectionBPE
from .datasets.text_conditions import TextVocabulary, load_conditions
from .datasets.token_cache import Vocabulary
from .model import InkConfig, InkModel
from .pengpt import curve
from .rendering import save_ink_image

RUN_FORMAT = "inkzi-run-v1"


def artifact(run, entry):
    raw = (run / entry["file"]).read_bytes()
    if sha256(raw).hexdigest() != entry["sha256"]:
        raise ValueError(f"run artifact does not match the manifest: {entry['file']}")
    return raw


@dataclass(frozen=True)
class InkGenerator:
    model: InkModel
    vocabulary: Vocabulary
    text_vocab: TextVocabulary
    writer_ids: dict
    device: torch.device
    viewer_mode: str | None = None

    def validate_prompt(self, label):
        limit = self.model.config.max_text - 1
        if len(label) > limit:
            raise ValueError(f"单次输入超过模型的长度上限（{limit} 个字符）。")
        self.text_vocab.encode(label)

    @torch.inference_mode()
    def generate_batch(self, labels, writer=None, sample=None, *, on_tokens=None):
        text = self.text_vocab.batch(labels, self.device)
        if text.size(1) > self.model.config.max_text:
            self.validate_prompt(max(labels, key=len))
        ids = None
        if writer is not None:
            ids = text.new_full((len(text),), self.writer_ids[writer])
        vocab = self.vocabulary
        return self.model.decode(
            self.model.pack(text, ids), vocab.bos, vocab.eos, vocab.pad,
            self.model.config.max_strokes, sample=sample, on_tokens=on_tokens,
        ).tolist()


def display_paths(vocabulary, paths):
    if isinstance(vocabulary.direct, DirectionBPE):
        return [curve(p, vocabulary.direct.cell) for p in paths]
    return paths


def load_run(run, *, device="cpu", repo_root=None, model_id=None):
    paths, default = model_paths(Path(run).resolve())
    key = default if model_id is None else model_id
    if key not in paths:
        raise ValueError(f"Unknown model {key}, available models: {', '.join(paths)}")
    run = paths[key]
    manifest_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    completion_path = run / "complete.json"
    if not completion_path.is_file():
        raise ValueError(f"the run is unfinished: {run}")
    complete = json.loads(completion_path.read_bytes())
    epoch = complete["epoch"]
    if not 1 <= epoch <= len(manifest["epoch_steps"]):
        raise ValueError(f"epoch {epoch} is outside the run schedule")
    checkpoint = (run / "model.pt").read_bytes()
    if (not complete["epoch_end"] or sha256(manifest_bytes).hexdigest() != complete["manifest_sha256"]
            or sha256(checkpoint).hexdigest() != complete["checkpoint_sha256"]):
        raise ValueError(f"the checkpoint or manifest differs from the completed run in {run}")

    if "codec" in manifest and "writers" in manifest:
        raw_vocabulary = artifact(run, manifest["codec"])
        raw_conditions = artifact(run, manifest["text_condition"])
        names = json.loads(artifact(run, manifest["writers"]))
    else:
        # Archived experiments refer to the original cache for writer ordering.
        repo = Path(repo_root) if repo_root else next(
            (parent for parent in run.parents if (parent / "pyproject.toml").is_file()), Path.cwd()
        )
        raw_vocabulary = (repo / manifest["settings"]["vocab"]).read_bytes()
        raw_conditions = (run / manifest["text_condition"]["file"]).read_bytes()
        writer_manifest = repo / manifest["training_cache"] / "manifest.json"
        names = json.loads(writer_manifest.read_bytes())["writer_id_to_name"]

    saved = torch.load(BytesIO(checkpoint), map_location="cpu", weights_only=True)
    config = InkConfig(**saved["config"])
    vocabulary = Vocabulary(raw_vocabulary)
    forest = load_conditions(raw_conditions)
    text_vocab = TextVocabulary(forest["codepoints"])
    if (saved["step"] != sum(manifest["epoch_steps"][:epoch])
            or json.loads(json.dumps(saved["config"])) != manifest["model"]
            or vocabulary.direct is None or saved["codec_sha256"] != vocabulary.digest
            or sha256(raw_conditions).hexdigest() != config.text_conditions_sha256
            or text_vocab.size != config.text_vocab_size or len(names) != config.writer_count
            or len(set(names)) != len(names)):
        raise ValueError("weights, curve vocabulary, text conditions or writer IDs do not agree")
    device = torch.device(device)
    if device.type == "cpu":
        torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    model = InkModel(config, vocabulary, forest)
    model.load_state_dict(saved["model"])
    model.to(device).eval()
    writer_ids = {name: index for index, name in enumerate(names)}
    return InkGenerator(model, vocabulary, text_vocab, writer_ids, device,
                        viewer_mode=manifest.get("release", {}).get("viewer_mode"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+", help="One text condition per argument. Quote multi-word prompts.")
    parser.add_argument("--run", type=Path, required=True, help="Directory containing the model and its inference files.")
    parser.add_argument("--model", choices=("flow", "clear"), help="Model in a release bundle.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--writer", type=int, help="One-based writer ID, as used by the viewer")
    parser.add_argument("--out", type=Path,
                        help="Output file in an existing directory. Use .png or .svg for an image. JSON defaults to stdout.")
    args = parser.parse_args()
    generator = load_run(args.run, device=args.device, model_id=args.model)
    writer = None
    if args.writer is not None:
        if not 1 <= args.writer <= len(generator.writer_ids):
            parser.error("--writer must be an ID in the run's writer table")
        writer = list(generator.writer_ids)[args.writer - 1]
    vocab = generator.vocabulary
    items = []
    for label, sequence in zip(args.text, generator.generate_batch(args.text, writer), strict=True):
        ended = vocab.eos in sequence
        tokens = sequence[:sequence.index(vocab.eos)] if ended else sequence
        paths, valid = vocab.strokes(tokens)
        items.append({"text": label, "complete": ended, "valid": bool(ended and valid),
                      "tokens": tokens, "strokes": display_paths(vocab, paths)})
    if args.out and args.out.suffix.lower() in (".png", ".svg"):
        try:
            save_ink_image(items, args.out)
        except ValueError as error:
            parser.error(str(error))
        return
    for item in items:
        item["strokes"] = [stroke.tolist() for stroke in item["strokes"]]
    result = json.dumps(items, ensure_ascii=False, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
