from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .datasets.text_conditions import TEXT_EOS
from .model import Attention, InkModel, rms


@dataclass(frozen=True)
class RasterFrame:
    height: int
    width: int
    pixels_per_em: float
    origin: tuple[float, float]


def downsample(inputs, channels):
    return nn.Sequential(
        nn.Conv2d(inputs, channels, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels),
        nn.SiLU(),
    )


class ImageEncoder(nn.Module):
    def __init__(self, frame, width, heads, depth):
        super().__init__()
        self.frame = frame
        self.stem = nn.Sequential(downsample(1, 48), downsample(48, 96))
        self.local = nn.Conv2d(96, 32, 1)
        self.global_features = downsample(96, width)
        self.row = nn.Parameter(torch.randn((frame.height + 7) // 8, 1, width) * 0.1)
        self.column = nn.Parameter(torch.randn(1, (frame.width + 7) // 8, width) * 0.1)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                heads,
                4 * width,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(depth)
        )

    def forward(self, image):
        if image.shape[1:] != (1, self.frame.height, self.frame.width):
            raise ValueError(
                "Image dimensions differ from the trajectory coordinate frame"
            )
        features = self.stem(image)
        tokens = self.global_features(features).permute(0, 2, 3, 1)
        tokens = (tokens + self.row + self.column).flatten(1, 2)
        for layer in self.layers:
            tokens = layer(tokens)
        return self.local(features), rms(tokens)


class PenWindow(nn.Module):
    def __init__(self, frame, grid, width):
        super().__init__()
        axis = torch.arange(-2, 3, dtype=torch.float32) * 4
        offsets = torch.cartesian_prod(axis, axis) + torch.tensor(frame.origin)
        self.register_buffer("offsets", offsets)
        self.register_buffer("size", torch.tensor([frame.width, frame.height]))
        self.pixels_per_cell = frame.pixels_per_em / grid
        self.project = nn.Linear(len(offsets) * 32, width, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, features, positions):
        xy = positions.float().unsqueeze(2) * self.pixels_per_cell + self.offsets
        # The first cell of the stride-four convolutions is centered at pixel zero.
        grid = (xy + 2) * 2 / self.size - 1
        window = F.grid_sample(features.float(), grid, align_corners=False)
        return self.project(window.permute(0, 2, 3, 1).flatten(2))


class TrajectoryRecovery(nn.Module):
    def __init__(
        self, flow: InkModel, frame: RasterFrame, grid: int, vision_depth: int
    ):
        super().__init__()
        self.flow = flow
        cfg = flow.config
        self.image = ImageEncoder(frame, cfg.width, cfg.heads, vision_depth)
        self.window = PenWindow(frame, grid, cfg.width)
        self.visual = nn.ModuleList(
            Attention(cfg.width, cfg.heads) for _ in flow.blocks
        )
        for attention in self.visual:
            nn.init.zeros_(attention.out.weight)

    def encode(self, images, text):
        local, visual = self.image(images)
        if text is None:
            text = torch.full(
                (len(images), 1), TEXT_EOS, device=images.device, dtype=torch.long
            )
        contexts, mask = self.flow.text_context(self.flow.pack(text))
        memories = [attn.memory(visual) for attn in self.visual]
        return local, contexts, mask, memories

    def predict(self, tokens, xy, context, caches, step):
        local, texts, mask, images = context
        flow = self.flow
        pos = slice(0, tokens.size(1)) if step is None else step
        cos, sin = flow.rope_cos[pos], flow.rope_sin[pos]
        initial = flow.embed(tokens, xy)
        x = initial + self.window(local, xy)
        for i, block in enumerate(flow.blocks):
            cache = caches[i] if caches is not None else None
            x = flow.residual_scale[i] * x + flow.input_scale[i] * initial
            x = x + block.self_attn.self_attention(rms(x), cos, sin, cache, step)
            x = x + block.cross_attn.cross_attention(rms(x), texts[i], mask)
            x = x + self.visual[i].cross_attention(rms(x), images[i], None)
            x = x + block.down(F.relu(block.up(rms(x))).square())
        return 15 * torch.tanh(flow.head(rms(x)) / 15)

    def forward(self, images, text, tokens):
        return self.predict(
            tokens,
            self.flow.direct_positions(tokens),
            self.encode(images, text),
            None,
            None,
        )

    @torch.inference_mode()
    def greedy(self, images, text, vocab, limit):
        context = self.encode(images, text)
        cfg = self.flow.config
        limit = min(limit, cfg.max_strokes)
        shape = (len(images), cfg.heads, limit, cfg.width // cfg.heads)
        caches = [(k.new_empty(shape), v.new_empty(shape)) for k, v in context[1]]
        out = torch.full(
            (len(images), limit + 1), vocab.pad, device=images.device, dtype=torch.long
        )
        out[:, 0] = vocab.bos
        xy = out.new_zeros(len(images), 1, 2)
        state = out.new_zeros(len(images))
        done = torch.zeros_like(state, dtype=torch.bool)
        for step in range(limit):
            token = out[:, step]
            xy += self.flow.curve_delta[state, token][:, None]
            state = self.flow.curve_next[token, state]
            scores = self.predict(token[:, None], xy, context, caches, step)[:, 0]
            scores.masked_fill_(~self.flow.curve_allowed[state], -torch.inf)
            out[:, step + 1] = scores.argmax(-1).masked_fill(done, vocab.pad)
            done |= out[:, step + 1] == vocab.eos
            if step % 16 == 15 and done.all().item():
                break
        return out[:, 1:]
