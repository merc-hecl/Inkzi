import numpy as np
import torch
from PIL import Image, ImageOps

from inkzi.datasets.parquet import save_json
from inkzi.han_recovery import END, START, HanRecovery, HanRecoveryConfig


def load_model(weights, device):
    torch.set_num_threads(3)
    torch.backends.mha.set_fastpath_enabled(False)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model = HanRecovery(HanRecoveryConfig(**state["config"]))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    model.stem.to(memory_format=torch.channels_last)
    return model, state["codec_sha256"], state["step"]


@torch.inference_mode()
def decode(model, images, device):
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        y = (
            model.greedy(images.contiguous(memory_format=torch.channels_last))
            .byte()
            .cpu()
            .numpy()
        )
    end = y[:, :, 2] == END
    lengths = np.where(end.any(1), end.argmax(1), y.shape[1])
    return [p[:n].copy() for p, n in zip(y, lengths, strict=True)]


def recover_image(args):
    with Image.open(args.image) as source:
        rgba = ImageOps.exif_transpose(source).convert("RGBA")
    bg = "black" if args.invert else "white"
    image = Image.alpha_composite(Image.new("RGBA", rgba.size, bg), rgba).convert("L")
    mask = np.asarray(image) >= 128 if args.invert else np.asarray(image) < 128
    y, x = np.nonzero(mask)
    if not len(x) or mask.all():
        raise ValueError("Expected a single character with contrasting background")
    center = np.array([x.min() + x.max(), y.min() + y.max()]) / 2
    scale = 108 / max(np.ptp(x), np.ptp(y), 1)
    offset = center - 63.5 / scale
    ink = Image.fromarray(mask.astype(np.uint8) * 255)
    tx, ty = offset + 0.5 - 0.5 / scale
    norm = ink.transform(
        (128, 128),
        Image.Transform.AFFINE,
        (1 / scale, 0, tx, 0, 1 / scale, ty),
        Image.Resampling.BILINEAR,
    )
    data = (
        torch.tensor(np.asarray(norm), device=args.device, dtype=torch.float32)[
            None, None
        ]
        / 255
    )
    model, _, step = load_model(args.weights, args.device)
    points = decode(model, data, args.device)[0]
    xy = (points[:, :2].astype(float) - 127.5) / (2 * scale) + center
    strokes = np.split(xy.round(3), np.flatnonzero(points[:, 2] == START)[1:])
    result = {
        "image": args.image.name,
        "size": list(image.size),
        "step": step,
        "terminated": len(points) <= model.config.max_points,
        "strokes": [p.tolist() for p in strokes],
    }
    save_json(args.out, result)
    print(args.out, len(points), "points", "terminated", result["terminated"])
