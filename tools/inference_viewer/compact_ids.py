"""Load the compact text and IDS model for handwriting preview."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from runpy import run_path

import numpy as np
import torch

from inkzi.datasets.token_cache import Vocabulary
from text_adapter import build_text_generator


REPO = Path(__file__).resolve().parents[2]
DEFAULT_ARCHIVE = REPO / "out/2026-12-04/inkzi-compact-text-tree-ids-balanced-full-5x96-seed0"


def load(archive_dir=None, device="cpu"):
    archive = Path(archive_dir).resolve() if archive_dir else DEFAULT_ARCHIVE
    manifest_bytes = (archive / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    complete = json.loads((archive / "complete.json").read_bytes())
    checkpoint_bytes = (archive / "epoch-3.pt").read_bytes()
    if (complete["epoch"] != 3 or not complete["epoch_end"]
            or sha256(manifest_bytes).hexdigest() != complete["manifest_sha256"]
            or sha256(checkpoint_bytes).hexdigest() != complete["checkpoint_sha256"]):
        raise ValueError(f"The third-epoch checkpoint differs from the completed run in {archive}")

    if device == "cpu":
        torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    runtime = run_path(str(archive / "compact_runtime.py"))
    saved = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    config = runtime["CompactConfig"](**saved["config"])
    vocabulary = Vocabulary((REPO / manifest["settings"]["vocab"]).read_bytes())
    conditions = (archive / manifest["text_condition"]["file"]).read_bytes()
    if (saved["step"] != complete["step"] or saved["codec_sha256"] != vocabulary.digest
            or sha256(conditions).hexdigest() != config.text_conditions_sha256):
        raise ValueError("The checkpoint does not match its text conditions or stroke vocabulary")
    with np.load(BytesIO(conditions), allow_pickle=False) as stored:
        forest = {key: stored[key] for key in stored.files}
    text_vocab = runtime["TextVocabulary"](forest["codepoints"])
    model = runtime["CompactInk"](config, vocabulary, forest)
    model.load_state_dict(saved["model"])
    model.to(device).eval()

    cache = REPO / manifest["training_cache"] / "manifest.json"
    names = json.loads(cache.read_bytes())["writer_id_to_name"]
    if len(names) != config.writer_count:
        raise ValueError("Writer IDs differ from the checkpoint")
    writer_ids = {name: index for index, name in enumerate(names)}

    def validate_prompt(label):
        if len(label) + 1 > config.max_text:
            raise ValueError(f"单个书写单元超过模型的输入长度上限（{config.max_text - 1} 个字符）。")
        for char in label:
            if ord(char) not in text_vocab.lookup:
                raise ValueError(f"「{char}」超出当前模型的词表。")

    def generate_batch(labels, writer, sample):
        text = text_vocab.batch(labels, device)
        identities = None
        if writer is not None:
            identities = torch.full((len(text),), writer_ids[writer], dtype=torch.long, device=device)
        return model.decode(
            model.pack(text, identities), vocabulary.bos, vocabulary.eos, vocabulary.pad,
            config.max_strokes, sample=sample,
        ).tolist()

    return build_text_generator(vocabulary, writer_ids, generate_batch, validate_prompt, device)
