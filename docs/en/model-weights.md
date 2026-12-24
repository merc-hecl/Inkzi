# Model weights and data licenses

[简体中文](../model-weights.md)

## Model

The 2026-12-24 release contains Inkzi Flow (default, 96 curve templates) and Inkzi Clear (eight directions with BPE and PenGPT smoothing). Both use segment mode. Extract `model-2026-12-24.zip` and keep `models.json`, `flow/` and `clear/` together. Each model directory contains the following files.

| File | Contents |
| --- | --- |
| `model.pt` | Model weights |
| `manifest.json` and `complete.json` | Model settings, release version, artifact checksums, and training completion record |
| `direct-curve.json` | Stroke vocabulary for this model |
| `text-conditions.npz` | Text code point vocabulary and Chinese IDS conditions |
| `writers.json` | Writer ID table |
| `MODEL-NOTICE.md` and `licenses/` | Data notices and license texts |

## Data licenses

The model weights follow the training datasets' licenses and terms for non-commercial research use.

| Source | Use | License or terms |
| --- | --- | --- |
| CASIA-OLHWDB | Isolated POT characters and WPTT short segments and lines | Academic research agreement. [CASIA-OLHWDB terms](https://nlpr.ia.ac.cn/databases/download/CASIA-OLHWDB-Chinese.pdf) |
| DeepWriting Extended | English words, short segments, and lines | CC BY-NC-SA 4.0 with additional terms from ETH Zürich. [DeepWriting data license](https://files.ait.ethz.ch/projects/deepwriting/license.pdf) |
| IAM-OnDB | The subset bundled with DeepWriting Extended contributes English words, short segments, and lines | Non-commercial research use. [IAM-OnDB terms](https://fki.tic.heia-fr.ch/databases/download-the-iam-on-line-handwriting-database) |
| Make Me a Hanzi `dictionary.txt` | Chinese IDS conditions | LGPL-3.0-or-later. [Make Me a Hanzi license](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |
| Make Me a Hanzi `graphics.txt` | Standard writer trajectories | Arphic Public License, see `licenses/ArphicPL.txt` |

Inkzi Clear uses a per-stroke adaptation of [PenGPT](https://github.com/greydanus/pengpt/blob/3b611110c65ad7f21615b300d90c86b83c5ac494/strokes.py), distributed under Apache-2.0. See `licenses/PenGPT-Apache-2.0.txt`.

The model archive distributes `text-conditions.npz`, which extracts and expands IDS from the Make Me a Hanzi dictionary, under LGPL-3.0-or-later. The `licenses/` directory includes the copyright notice and full license texts. [Source dictionary](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [Conversion code](https://github.com/merc-hecl/Inkzi/blob/main/src/inkzi/datasets/text_conditions.py)
