from dataclasses import dataclass

import torch
from torch import nn

from .model import Block, rms
from .recovery import downsample

CONTINUE, START, END, BEGIN = range(4)


@dataclass(frozen=True)
class HanRecoveryConfig:
    width: int
    heads: int
    ffn_multiplier: int
    encoder_layers: int
    decoder_layers: int
    max_points: int


class HanRecovery(nn.Module):
    def __init__(self, cfg: HanRecoveryConfig):
        super().__init__()
        self.config = cfg
        w = cfg.width
        self.stem = nn.Sequential(
            downsample(1, 48), downsample(48, 96), downsample(96, w)
        )
        self.rows = nn.Parameter(torch.randn(16, 1, w) * 0.15)
        self.columns = nn.Parameter(torch.randn(1, 16, w) * 0.15)
        self.encoder = nn.ModuleList(
            nn.TransformerEncoderLayer(
                w,
                cfg.heads,
                w * cfg.ffn_multiplier,
                dropout=0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(cfg.encoder_layers)
        )
        self.x = nn.Embedding(256, w)
        self.y = nn.Embedding(256, w)
        self.pen = nn.Embedding(4, w)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.decoder_layers))
        self.head = nn.Linear(w, 515)
        dim = w // cfg.heads
        freq = 10_000 ** (-torch.arange(0, dim, 2) / dim)
        phase = torch.arange(cfg.max_points + 1)[:, None] * freq
        self.register_buffer("cos", phase.cos())
        self.register_buffer("sin", phase.sin())

    def encode(self, images):
        h = self.stem(images).permute(0, 2, 3, 1)
        h = (h + self.rows + self.columns).flatten(1, 2)
        for layer in self.encoder:
            h = layer(h)
        h = rms(h)
        return [b.cross_attn.memory(h) for b in self.blocks]

    def predict(self, inputs, memory, caches, step):
        x, y, state = inputs.unbind(-1)
        h = rms(self.x(x) + self.y(y) + self.pen(state))
        pos = slice(0, inputs.size(1)) if step is None else step
        for i, block in enumerate(self.blocks):
            cache = caches[i] if caches is not None else None
            h = block(h, memory[i], None, self.cos[pos], self.sin[pos], cache, step)
        return self.head(rms(h)).split((256, 256, 3), dim=-1)

    def forward(self, images, inputs):
        return self.predict(inputs, self.encode(images), None, None)

    @torch.inference_mode()
    def greedy(self, images):
        memory = self.encode(images)
        cfg = self.config
        size = (len(images), cfg.heads, cfg.max_points + 1, cfg.width // cfg.heads)
        caches = [(k.new_empty(size), v.new_empty(size)) for k, v in memory]
        out = torch.zeros(
            len(images), cfg.max_points + 2, 3, device=images.device, dtype=torch.long
        )
        out[:, 0, 2] = BEGIN
        for i in range(cfg.max_points + 1):
            logits = self.predict(out[:, i : i + 1], memory, caches, i)
            point = torch.stack([s[:, 0].argmax(-1) for s in logits], dim=-1)
            if i == 0:
                point[:, 2] = START
            point[:, 2].masked_fill_(out[:, i, 2] == END, END)
            out[:, i + 1] = point
            if i % 16 == 15 and (point[:, 2] == END).all().item():
                break
        return out[:, 1 : i + 2]
