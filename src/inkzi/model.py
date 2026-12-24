"""Online handwriting models and their shared autoregressive decoder."""

import itertools
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .datasets.polyline import RADIX, VECTOR_FIRST
from .datasets.stroke_bpe import DOWN, UP
from .datasets.text_conditions import TEXT_PAD
from .stroke_layout import StrokePlanner, layout_features, layout_supervision


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    max_strokes: int = 2048
    max_text: int = 128
    width: int = 64
    layers: int = 5
    heads: int = 2
    pen_bands: int = 8
    segment_token: int | None = None
    han_text: bool = False
    layout_codepoints: tuple[int, ...] = ()
    layout_slots: int = 0
    layout_grid: float = 0.0
    anchor_radix: int = 0
    anchor_digits: int = 0
    polyline: bool = False
    direct_curve: bool = False
    glyph_max_tokens: int = 0
    glyph_cache_sha256: str | None = None
    ffn_multiplier: int = 4

    def __post_init__(self):
        object.__setattr__(self, "layout_codepoints", tuple(self.layout_codepoints))


def rms(x):
    return F.rms_norm(x, (x.shape[-1],))


def rotary(x, cos, sin):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)


def han_byte_spans(text):
    """Identify complete Han characters in the byte IDs of valid UTF-8 prompts."""
    width = text.shape[1]
    padded = F.pad(text - 1, (0, 3), value=-1)
    first, second, third, fourth = (padded[:, i:i + width] for i in range(4))
    three = ((first & 15) << 12) | ((second & 63) << 6) | (third & 63)
    four = ((first & 7) << 18) | ((second & 63) << 12) | ((third & 63) << 6) | (fourth & 63)
    han_three = (three == 0x3007) | ((three >= 0x3400) & (three <= 0x4DBF))
    han_three |= ((three >= 0x4E00) & (three <= 0x9FFF)) | ((three >= 0xF900) & (three <= 0xFAFF))
    han_four = ((four >= 0x20000) & (four <= 0x2EE5F)) | ((four >= 0x2F800) & (four <= 0x2FA1F))
    han_four |= (four >= 0x30000) & (four <= 0x323AF)
    continuation = ((second & 192) == 128) & ((third & 192) == 128)
    start_three = continuation & ((first & 240) == 224) & han_three
    start_four = continuation & ((first & 248) == 240) & ((fourth & 192) == 128) & han_four
    return start_three, start_four


def han_text_context(text, embeddings):
    start_three, start_four = han_byte_spans(text)
    start = start_three | start_four
    width = text.shape[1]
    padded = F.pad(embeddings, (0, 0, 0, 3))
    # Rotate feature coordinates by byte order before summing so byte order survives pooling.
    shift = embeddings.shape[-1] // 4
    pooled = (embeddings + padded[:, 1:width + 1].roll(shift, -1)
              + padded[:, 2:width + 2].roll(2 * shift, -1))
    pooled = torch.where(start_four[..., None],
                         (pooled + padded[:, 3:width + 3].roll(3 * shift, -1)) * 0.5,
                         pooled * (3 ** -0.5))
    tail = F.pad(start, (1, 0))[:, :width] | F.pad(start, (2, 0))[:, :width]
    tail |= F.pad(start_four, (3, 0))[:, :width]
    return torch.where(start[..., None], pooled, embeddings), (text != 0) & ~tail


def unzigzag(value):
    half = value // 2
    return torch.where((value & 1) == 0, half, -half - 1)


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, width, bias=False)
        self.v = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def split(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def memory(self, x):
        return rms(self.split(self.k(x))), self.split(self.v(x))

    def attend(self, q, k, v, mask=None, causal=False):
        values = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.out(values.transpose(1, 2).flatten(2))

    def self_attention(self, x, cos, sin, cache=None, step=None):
        q = rotary(rms(self.split(self.q(x))), cos, sin)
        k, v = self.memory(x)
        k = rotary(k, cos, sin)
        if cache is None:
            return self.attend(q, k, v, causal=True)
        ck, cv = cache
        ck[:, :, step:step + 1] = k
        cv[:, :, step:step + 1] = v
        return self.attend(q, ck[:, :, :step + 1], cv[:, :, :step + 1])

    def cross_attention(self, x, memory, mask):
        q = rms(self.split(self.q(x)))
        return self.attend(q, *memory, mask=mask)


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = Attention(config.width, config.heads)
        self.cross_attn = Attention(config.width, config.heads)
        hidden = config.ffn_multiplier * config.width
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, text, mask, cos, sin, cache=None, step=None):
        x = x + self.self_attn.self_attention(rms(x), cos, sin, cache, step)
        x = x + self.cross_attn.cross_attention(rms(x), text, mask)
        return x + self.down(F.relu(self.up(rms(x))).square())


class InkTransformer(nn.Module):
    """Autoregressive stroke decoder with text and optional standard glyph conditioning."""

    def __init__(self, config, deltas, *, arc_lengths=None, direct=None):
        super().__init__()
        if config.width % config.heads or config.width // config.heads % 2:
            raise ValueError("model width must give an even dimension per attention head")
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.text_embedding = nn.Embedding(258, config.width)
        self.text_position = nn.Embedding(config.max_text + 1, config.width)
        self.pen_projection = nn.Linear(4 * config.pen_bands, config.width, bias=False)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.residual_scale = nn.Parameter(torch.ones(config.layers))
        self.input_scale = nn.Parameter(torch.zeros(config.layers))
        self.head = nn.Linear(config.width, config.vocab_size, bias=False)
        self.register_buffer("deltas", torch.as_tensor(deltas, dtype=torch.long), persistent=False)
        if config.direct_curve:
            if direct is None:
                raise ValueError("direct-curve model requires its trajectory vocabulary")
            next_state = torch.from_numpy(direct.next)
            valid = next_state >= 0
            valid[:, [direct.pad, direct.bos]] = False
            self.register_buffer("curve_allowed", valid, persistent=False)
            sink = len(direct.states)
            transitions = F.pad(next_state.masked_fill(next_state < 0, sink), (0, 0, 0, 1), value=sink)
            self.register_buffer("curve_next", transitions.T.contiguous(), persistent=False)
            self.register_buffer("curve_delta", F.pad(torch.from_numpy(direct.delta), (0, 0, 0, 0, 0, 1)), persistent=False)
        per_head = config.width // config.heads
        frequencies = 10_000 ** (-torch.arange(0, per_head, 2, dtype=torch.float32) / per_head)
        angle = torch.arange(config.max_strokes, dtype=torch.float32)[:, None] * frequencies
        self.register_buffer("rope_cos", angle.cos(), persistent=False)
        self.register_buffer("rope_sin", angle.sin(), persistent=False)
        self.register_buffer("pen_frequencies", torch.pi * 2.0 ** -torch.arange(1, config.pen_bands + 1), persistent=False)
        self.initialize()
        if config.anchor_radix:
            if config.anchor_radix not in (128, 256) or not 1 <= config.anchor_digits <= 5:
                raise ValueError("invalid X/Y anchor configuration")
            if config.layout_slots or config.segment_token is not None:
                raise ValueError("the anchor decoder expects isolated characters and words")
            start = config.vocab_size - 2 * config.anchor_radix
            self.register_buffer("anchor_first", torch.tensor([start, start + config.anchor_radix]), persistent=False)
            powers = torch.tensor([config.anchor_radix ** i for i in range(5)])
            self.register_buffer("anchor_powers", powers, persistent=False)
        if config.layout_slots:
            if not config.layout_codepoints or config.layout_grid <= 0 or arc_lengths is None:
                raise ValueError("stroke planning requires characters, a grid and token arc lengths")
            self.stroke_planner = StrokePlanner(config.layout_codepoints, config.layout_slots, config.width)
            self.layout_projection = nn.Linear(14, config.width, bias=False)
            self.register_buffer("arc_lengths", torch.as_tensor(arc_lengths, dtype=torch.float32), persistent=False)
        if config.glyph_max_tokens:
            if direct is None or not config.glyph_cache_sha256:
                raise ValueError("standard glyph conditioning requires a direct-curve glyph cache")
            self.glyph_pad = direct.pad
            self.glyph_position = nn.Embedding(config.glyph_max_tokens, config.width)
            self.glyph_role = nn.Parameter(torch.zeros(config.width))
            nn.init.normal_(self.glyph_position.weight, std=0.2)

    def initialize(self):
        for embedding in (self.token_embedding, self.text_embedding, self.text_position):
            nn.init.normal_(embedding.weight, std=0.8)
        scale = (3 / self.config.width) ** 0.5
        nn.init.uniform_(self.pen_projection.weight, -scale, scale)
        nn.init.normal_(self.head.weight, std=0.001)
        for block in self.blocks:
            for attn in (block.self_attn, block.cross_attn):
                for layer in (attn.q, attn.k, attn.v):
                    nn.init.uniform_(layer.weight, -scale, scale)
                nn.init.zeros_(attn.out.weight)
            nn.init.uniform_(block.up.weight, -0.4 * scale, 0.4 * scale)
            nn.init.zeros_(block.down.weight)

    def embed(self, tokens, xy):
        angle = xy.float()[..., None] * self.pen_frequencies
        features = torch.cat((angle.sin(), angle.cos()), dim=-1).flatten(2)
        return rms(self.token_embedding(tokens) + self.pen_projection(features))

    def text_context(self, text, glyph=None):
        embeddings = self.text_embedding(text)
        if self.config.han_text:
            embeddings, mask = han_text_context(text, embeddings)
        else:
            mask = text != 0
        memory = rms(embeddings + self.text_position.weight[:text.shape[1]])
        if glyph is not None:
            if not self.config.glyph_max_tokens:
                raise ValueError("this model has no standard glyph condition")
            tokens, xy = glyph
            glyph_memory = rms(self.embed(tokens, xy) + self.glyph_position.weight[:tokens.shape[1]] + self.glyph_role)
            memory = torch.cat((memory, glyph_memory), dim=1)
            mask = torch.cat((mask, tokens != self.glyph_pad), dim=1)
        return [block.cross_attn.memory(memory) for block in self.blocks], mask[:, None, None, :]

    def run_blocks(self, x, contexts, mask, cos, sin, caches=None, step=None):
        initial = x
        for i, (block, context) in enumerate(zip(self.blocks, contexts)):
            x = self.residual_scale[i] * x + self.input_scale[i] * initial
            x = block(x, context, mask, cos, sin, None if caches is None else caches[i], step)
        return 15 * torch.tanh(self.head(rms(x)) / 15)

    def predict_layout(self, text):
        if not self.config.layout_slots:
            return None
        return self.stroke_planner.condition(*self.stroke_planner(text))

    def anchor_positions(self, tokens, xy):
        digit = tokens[..., None] - self.anchor_first
        axis = (digit >= 0) & (digit < self.config.anchor_radix)
        index = torch.arange(1, tokens.shape[1] + 1, device=tokens.device)[None, :, None]
        run_start = torch.where(axis, 0, index).cummax(dim=1).values
        place = (index - run_start - 1).clamp(0, self.anchor_powers.numel() - 1)
        total = (digit.masked_fill(~axis, 0) * self.anchor_powers[place]).cumsum(1)
        number = total - F.pad(total, (0, 0, 1, 0)).gather(1, run_start)
        offset = unzigzag(number) - xy
        last_anchor = torch.where(axis, index, 0).cummax(dim=1).values
        return xy + F.pad(offset, (0, 0, 1, 0)).gather(1, last_anchor)

    def anchor_grammar(self, eos, pad, device):
        first_x = self.config.vocab_size - 2 * self.config.anchor_radix
        first_y = first_x + self.config.anchor_radix
        phase = torch.zeros(self.config.vocab_size, dtype=torch.long, device=device)
        phase[:pad] = 4
        phase[UP] = 1
        phase[first_x:first_y] = 2
        phase[first_y:] = 3
        allow = torch.zeros((7, self.config.vocab_size), dtype=torch.bool, device=device)
        allow[0:3, first_x:first_y] = True  # start, after UP, or another X digit
        allow[1, eos] = True
        allow[2:4, first_y:] = True
        allow[3, DOWN] = True
        allow[4, :pad] = True
        allow[4, DOWN] = False
        allow[5, first_y:] = True  # full X coordinate
        allow[6, DOWN] = True      # full Y coordinate
        return phase, allow

    def polyline_positions(self, tokens):
        # Each leading axis pair sets an absolute origin. While down, axis
        # pairs are signed displacements, just like the dictionary vectors.
        ink = ((tokens == 0).long() - (tokens == 1).long()).cumsum(1) > 0
        index = torch.arange(1, tokens.shape[1] + 1, device=tokens.device)
        positions = []
        for dim, first in enumerate((2, 2 + RADIX)):
            digit = tokens - first
            axis = (digit >= 0) & (digit < RADIX)
            previous = F.pad(axis, (1, 0))[:, :-1]
            start = axis & ~previous
            begin = torch.where(start, index, 0).cummax(1).values
            low = F.pad(digit, (1, 0)).gather(1, begin)
            place = (index - begin).clamp(0, 4)
            extra = digit * (RADIX ** place) // 2
            delta = torch.where(start, unzigzag(digit), torch.where(low % 2 == 0, extra, -extra))
            summed = (torch.where(axis, delta, 0) + self.deltas[tokens, dim]).cumsum(1)
            reset = torch.where(start & ~ink, index - 1, 0).cummax(1).values
            positions.append(summed - F.pad(summed, (1, 0)).gather(1, reset))
        return torch.stack(positions, dim=-1)

    def polyline_grammar(self, eos, pad, device):
        # BOS, UP, absolute X/Y, contact, relative X/Y.
        allow = torch.zeros((7, self.config.vocab_size), dtype=torch.bool, device=device)
        allow[0:3, 2:2 + RADIX] = True
        allow[1, eos] = True
        allow[2:4, 2 + RADIX:VECTOR_FIRST] = True
        allow[3, 0] = True
        allow[4, 1] = True
        allow[4, 2:2 + RADIX] = True
        allow[4, VECTOR_FIRST:pad] = True
        allow[5, 2:VECTOR_FIRST] = True
        allow[6] = allow[4]
        allow[6, 2 + RADIX:VECTOR_FIRST] = True
        return allow

    def direct_positions(self, tokens):
        # Inclusive prefix composition of the phrase transitions. A phrase can
        # begin inside a signed coordinate started by the preceding token.
        prefix = self.curve_next[tokens]
        stride = 1
        while stride < tokens.shape[1]:
            prefix = torch.cat((prefix[:, :stride], prefix[:, stride:].gather(2, prefix[:, :-stride])), dim=1)
            stride *= 2
        before = F.pad(prefix[:, :-1, 0], (1, 0))
        return self.curve_delta[before, tokens].cumsum(1)

    def forward(self, tokens, text, *, layout_targets=None, glyph=None):
        if layout_targets is not None and not self.config.layout_slots:
            raise ValueError("layout supervision requires an enabled stroke planner")
        contexts, mask = self.text_context(text, glyph)
        length = tokens.shape[1]
        if self.config.direct_curve:
            xy = self.direct_positions(tokens)
        else:
            xy = self.polyline_positions(tokens) if self.config.polyline else self.deltas[tokens].cumsum(dim=1)
        if self.config.anchor_radix:
            xy = self.anchor_positions(tokens, xy)
        elif self.config.segment_token is not None:
            positions = torch.arange(length, device=tokens.device) + 1
            anchors = torch.where(tokens == self.config.segment_token, positions, 0).cummax(dim=1).values
            origin = F.pad(xy, (0, 0, 1, 0)).gather(1, anchors[..., None].expand(-1, -1, 2))
            xy = xy - origin
        x = self.embed(tokens, xy)
        if self.config.layout_slots:
            points, counts, active = self.stroke_planner(text)
            layout = self.stroke_planner.condition(points, counts, active)
            completed = (tokens == UP).long().cumsum(1)
            x = x + self.layout_projection(layout_features(layout, completed, xy, self.config.layout_grid))
        logits = self.run_blocks(x, contexts, mask, self.rope_cos[:length], self.rope_sin[:length])
        if layout_targets is not None:
            return logits, layout_supervision(points, counts, active, layout_targets, self.deltas, self.arc_lengths,
                                               self.config.layout_grid)
        return logits

    def greedy(self, text, bos, eos, pad, limit, *, prefix=(), layout=None, glyph=None):
        return self.decode(text, bos, eos, pad, limit, prefix=prefix, layout=layout, glyph=glyph)

    @torch.inference_mode()
    def decode(self, text, bos, eos, pad, limit, *, prefix=(), layout=None, glyph=None, sample=None, on_tokens=None):
        if layout is not None and not self.config.layout_slots:
            raise ValueError("a supplied layout requires an enabled stroke planner")
        limit = min(limit, self.config.max_strokes)
        if len(prefix) >= limit:
            raise ValueError("stroke prefix leaves no room for generation")
        batch = len(text)
        token = torch.full((batch, 1), bos, device=text.device, dtype=torch.long)
        xy = torch.zeros((batch, 1, 2), device=text.device, dtype=torch.long)
        done = torch.zeros(batch, device=text.device, dtype=torch.bool)
        if self.config.direct_curve:
            curve_state = torch.zeros_like(done, dtype=torch.long)
        if self.config.polyline:
            pen_down = torch.zeros_like(done)
            poly_allowed = self.polyline_grammar(eos, pad, text.device)
            alphabet = torch.arange(self.config.vocab_size, device=text.device)
            axes = torch.tensor([1, 2], device=text.device)
            axis_class = ((alphabet >= 2) & (alphabet < 2 + RADIX)).long()
            axis_class += 2 * ((alphabet >= 2 + RADIX) & (alphabet < VECTOR_FIRST)).long()
            run = torch.zeros_like(done, dtype=torch.long)
            previous_axis = torch.zeros_like(run)
            low_digit = torch.zeros_like(run)
        if self.config.layout_slots:
            layout = self.predict_layout(text) if layout is None else layout
            completed = torch.zeros((batch, 1), device=text.device, dtype=torch.long)
        if self.config.anchor_radix:
            digit_count = torch.zeros_like(xy)
            number = torch.zeros_like(xy)
            phase_by_token, allowed_tokens = self.anchor_grammar(eos, pad, text.device)
        contexts, mask = self.text_context(text, glyph)
        shape = (batch, self.config.heads, limit, self.config.width // self.config.heads)
        caches = [(k.new_empty(shape), v.new_empty(shape)) for k, v in contexts]
        generated = torch.empty((batch, limit - len(prefix)), device=text.device, dtype=torch.long)
        for step in range(limit):
            if self.config.direct_curve:
                xy += self.curve_delta[curve_state, token[:, 0]][:, None]
                curve_state = self.curve_next[token[:, 0], curve_state]
            else:
                xy += self.deltas[token]
            if self.config.polyline:
                last = token[:, 0]
                pen_down = (pen_down | (last == 0)) & (last != 1)
                axis = axis_class[last]
                run = torch.where(axis == previous_axis, run + 1, 1)
                previous_axis = axis
                digit = last - torch.where(axis == 1, 2, 2 + RADIX)
                low_digit = torch.where(run == 1, digit, low_digit)
                extra = digit * (RADIX ** (run - 1).clamp(0, 4)) // 2
                movement = torch.where(run == 1, unzigzag(digit),
                                       torch.where(low_digit % 2 == 0, extra, -extra))
                origin = torch.where((~pen_down & (run == 1))[:, None, None], 0, xy)
                xy = torch.where((axis[:, None] == axes)[:, None],
                                 origin + movement[:, None, None], xy)
            if self.config.anchor_radix:
                digit = token[..., None] - self.anchor_first
                axis = (digit >= 0) & (digit < self.config.anchor_radix)
                digit_count = torch.where(axis, digit_count + 1, 0)
                place = (digit_count - 1).clamp(0, self.anchor_powers.numel() - 1)
                number = torch.where(axis, number + digit * self.anchor_powers[place], 0)
                xy = torch.where(axis, unzigzag(number), xy)
            elif self.config.segment_token is not None:
                xy.masked_fill_((token == self.config.segment_token)[..., None], 0)
            x = self.embed(token, xy)
            if layout is not None:
                completed += token == UP
                x = x + self.layout_projection(layout_features(layout, completed, xy, self.config.layout_grid))
            logits = self.run_blocks(x, contexts, mask, self.rope_cos[step], self.rope_sin[step], caches, step)
            if step < len(prefix):
                token.fill_(prefix[step])
                continue
            scores = logits[:, 0]
            if self.config.direct_curve:
                scores = scores.masked_fill(~self.curve_allowed[curve_state], -torch.inf)
            if self.config.polyline:
                phase = torch.where(last == bos, 0, torch.where(last == 1, 1, 4))
                phase = torch.where(axis > 0, 1 + axis + 3 * pen_down.long(), phase)
                valid = poly_allowed[phase] & ~((axis[:, None] == axis_class) & (axis[:, None] > 0)
                                                & (run[:, None] >= 5))
                scores = scores.masked_fill(~valid, -torch.inf)
            if self.config.anchor_radix:
                phase = phase_by_token[token[:, 0]]
                finished_axis = digit_count[:, 0].amax(dim=-1) >= self.config.anchor_digits
                phase = torch.where(finished_axis, phase + 3, phase)
                scores = scores.masked_fill(~allowed_tokens[phase], -torch.inf)
            if sample is None:
                token = scores.argmax(dim=-1, keepdim=True)
            else:
                temperature, top_k, generator = sample
                top_scores, choices = scores.topk(top_k, dim=-1)
                probabilities = (top_scores.float() / temperature).softmax(dim=-1)
                indices = torch.multinomial(probabilities, 1, generator=generator)
                token = choices.gather(-1, indices)
            token = token.masked_fill(done[:, None], pad)
            generated[:, step - len(prefix)] = token[:, 0]
            done |= token[:, 0] == eos
            if on_tokens is not None:
                tokens = token[:, 0].tolist()
                on_tokens(tokens)
                if batch == 1 and tokens[0] == eos:
                    return generated[:, :step + 1 - len(prefix)]
            if (step % 16 == 0 or step + 1 == limit) and done.all().item():
                return generated[:, :step + 1 - len(prefix)]
        return generated


@dataclass(frozen=True)
class InkConfig(ModelConfig):
    text_vocab_size: int = 0
    writer_count: int = 0
    component_count: int = 0
    text_conditions_sha256: str = ""


class InkModel(InkTransformer):
    """Condition the decoder on codepoints, ordered IDS trees and an optional writer."""

    def __init__(self, config, vocabulary, forest):
        super().__init__(config, vocabulary.deltas, direct=vocabulary.direct)
        width = config.width
        self.text_embedding = nn.Embedding(config.text_vocab_size, width, padding_idx=TEXT_PAD)
        self.writer = nn.Embedding(config.writer_count + 2, width)
        self.component = nn.Embedding(config.component_count, width, padding_idx=0)
        self.compose = nn.Sequential(nn.Linear(4 * width, width), nn.GELU(), nn.Linear(width, width))
        self.leaf_count = int(forest["level_ends"][0])
        ends = forest["level_ends"].tolist()
        self.levels = tuple(itertools.pairwise(ends))
        for name in ("roots", "symbols", "children"):
            self.register_buffer("tree_" + name, torch.from_numpy(forest[name]), persistent=False)

    @staticmethod
    def pack(text, writer_ids=None):
        writers = text.new_zeros(len(text)) if writer_ids is None else writer_ids + 1
        return torch.cat((writers[:, None], text), dim=1)

    def forward(self, tokens, text, *, writer_ids=None):
        return super().forward(tokens, self.pack(text, writer_ids))

    def text_context(self, prompt, glyph=None):
        if glyph is not None:
            raise ValueError("InkModel accepts text and writer identities")
        writers, text = prompt[:, 0], prompt[:, 1:]
        values = self.component(self.tree_symbols[:self.leaf_count])
        for start, end in self.levels:
            operators = self.component(self.tree_symbols[start:end])
            children = values[self.tree_children[start:end]].flatten(1)
            composed = self.compose(torch.cat((operators, children), dim=1)).to(values.dtype)
            values = torch.cat((values, composed), dim=0)
        structure = values[self.tree_roots[text]]
        content = self.text_embedding(text) + self.text_position.weight[:text.shape[1]] + structure
        memory = rms(torch.cat((self.writer(writers)[:, None], content), dim=1))
        mask = torch.cat((torch.ones_like(writers[:, None], dtype=torch.bool), text != TEXT_PAD), dim=1)
        return [block.cross_attn.memory(memory) for block in self.blocks], mask[:, None, None, :]
