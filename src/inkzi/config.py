from io import StringIO
from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from ruamel.yaml import YAML, YAMLError

ROOT = Path(__file__).resolve().parents[2]
Ratio = Annotated[float, Field(ge=0, le=1)]
Location = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Config(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, frozen=True
    )


class Normalization(Config):
    variant: Literal["source", "writer", "writer+line"]
    samples_per_writer: PositiveInt
    seed: NonNegativeInt


class CropPass(Config):
    seed: NonNegativeInt
    lines: NonNegativeInt
    mixed_lines: NonNegativeInt | None
    mixed_proposals: PositiveInt


class Chinese(Config):
    workers: PositiveInt
    passes: list[CropPass]


class LineRepeats(Config):
    seed: NonNegativeInt
    chinese: Annotated[float, Field(ge=1, le=65535)]
    english: Annotated[float, Field(ge=1, le=65535)]


class Sources(Config):
    root: Location
    pot: Location
    wptt: Location
    deepwriting: Location
    hanzi: Location
    normalization: Normalization
    chinese: Chinese


class Profile(Config):
    cache: Location
    microbatch_tokens: PositiveInt


class Profiles(Config):
    clear: Profile
    flow: Profile


class Model(Config):
    width: PositiveInt
    layers: PositiveInt
    heads: PositiveInt
    ffn_multiplier: PositiveInt
    pen_bands: PositiveInt
    max_text: PositiveInt | None
    max_strokes: PositiveInt | None

    @model_validator(mode="after")
    def head_width(self):
        if self.width % (2 * self.heads):
            raise ValueError("model.width 必须是 model.heads 的偶数倍")
        return self


class Training(Config):
    epochs: PositiveInt
    steps_per_epoch: PositiveInt
    samples_per_epoch: PositiveInt | None
    seed: NonNegativeInt
    writer_dropout: Ratio
    grad_clip: PositiveFloat


class Optimizer(Config):
    name: Literal["muon", "adamw"]
    lr: PositiveFloat
    weight_decay: NonNegativeFloat
    muon_lr: PositiveFloat
    muon_weight_decay: NonNegativeFloat
    peak_lr_scale: PositiveFloat


class Schedule(Config):
    warmup_steps: NonNegativeInt
    decay_fraction: Ratio
    min_lr_ratio: Ratio


Device = Annotated[str, Field(pattern=r"^(auto|cpu|cuda(:[0-9]+)?)$")]


class Runtime(Config):
    device: Device
    precision: Literal["auto", "fp32", "bf16"]
    cuda_memory_mib: PositiveInt | None
    cpu_threads: PositiveInt
    log_every: PositiveInt
    recovery_every: NonNegativeInt


class Experiment(Config):
    run_dir: Location | None
    profiles: Profiles
    model: Model
    training: Training
    optimizer: Optimizer
    schedule: Schedule
    runtime: Runtime

    @model_validator(mode="after")
    def budget(self):
        t = self.training
        if t.samples_per_epoch is not None and t.steps_per_epoch > t.samples_per_epoch:
            raise ValueError("training.steps_per_epoch 超过每轮样本数")
        if self.schedule.warmup_steps > t.epochs * t.steps_per_epoch:
            raise ValueError("schedule.warmup_steps 超过总步数，请缩短预热")
        return self


Repeat = Annotated[int, Field(ge=0, le=65535)] | None


class Repeats(Config):
    han: Repeat
    en_word: Repeat
    zh_short: Repeat
    en_short: Repeat
    zh_line: Repeat
    en_line: Repeat
    std_shared: Repeat
    std_new: Repeat
    latin: Repeat
    digit: Repeat
    symbol: Repeat
    mixed_real: Repeat


class Augmentation(Config):
    rotation: NonNegativeFloat
    line_rotation: NonNegativeFloat
    log_stretch: NonNegativeFloat
    shear: NonNegativeFloat
    translation: NonNegativeFloat


class Mixed(Config):
    candidates: NonNegativeInt | None
    candidate_rate: NonNegativeFloat
    clear_targets: PositiveInt | None
    min_gap: NonNegativeFloat
    max_gap: NonNegativeFloat

    @model_validator(mode="after")
    def valid_mix(self):
        if self.min_gap > self.max_gap:
            raise ValueError("mixed.min_gap 超过 mixed.max_gap")
        if self.candidates == 0 and self.clear_targets is not None:
            raise ValueError("禁用混合样本时请将 mixed.clear_targets 设为 null")
        return self


class VocabularyFit(Config):
    flow_iterations: PositiveInt
    flow_batch: PositiveInt
    device: Device


class CacheConfig(Config):
    seed: Annotated[int, Field(ge=0, le=2147483647)]
    variants: Annotated[int, Field(gt=0, le=256)]
    max_text: PositiveInt
    max_strokes: PositiveInt
    threads: PositiveInt
    encode_batch: PositiveInt
    line_repeats: LineRepeats
    repeats: Repeats
    augmentation: Augmentation
    mixed: Mixed
    vocabulary: VocabularyFit


def yaml_text(data):
    stream = StringIO()
    yaml = YAML(typ="safe", pure=True)
    yaml.default_flow_style = False
    yaml.sort_base_mapping_type_on_output = False
    yaml.dump(data, stream)
    return stream.getvalue()


def merge(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value


def read_config(schema, filename, path, overrides):
    yaml = YAML(typ="safe", pure=True)
    data = {}
    try:
        for source in (ROOT / filename, path):
            if source is None:
                continue
            patch = yaml.load(source.read_text(encoding="utf-8"))
            if not isinstance(patch, dict):
                raise TypeError(f"{source} 顶层必须是键值映射")
            merge(data, patch)
        for item in overrides:
            key, sep, raw = item.partition("=")
            if not sep or not raw.strip():
                raise ValueError(f"需要 key=value，收到 {item}")
            parts = key.split(".")
            node = data
            for field in parts[:-1]:
                if not isinstance(node, dict) or field not in node:
                    raise ValueError(f"未知配置项 {key}")
                node = node[field]
            if not isinstance(node, dict) or parts[-1] not in node:
                raise ValueError(f"未知配置项 {key}")
            node[parts[-1]] = yaml.load(raw)
    except (OSError, TypeError, YAMLError) as error:
        raise ValueError(str(error)) from error
    return schema.model_validate(data)
