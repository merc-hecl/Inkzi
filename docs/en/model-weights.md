# Model weights and data licenses

[简体中文](../model-weights.md)

## Model

The 2026-12-09 base model was trained from scratch on real isolated characters, words, phrases, short sentences, and lines. The release archive is `model-2026-12-09.zip`. The web viewer defaults to segment mode. [Download the model](https://github.com/merc-hecl/Inkzi/releases/download/2026-12-09/model-2026-12-09.zip) · [Release and checksums](https://github.com/merc-hecl/Inkzi/releases/tag/2026-12-09)

| File | Contents |
| --- | --- |
| `model.pt` | Model weights |
| `manifest.json` and `complete.json` | Model settings, release version, artifact checksums, and training completion record |
| `direct-curve.json` | Stroke curve vocabulary |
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

The model archive distributes `text-conditions.npz`, which extracts and expands IDS from the Make Me a Hanzi dictionary, under LGPL-3.0-or-later. The `licenses/` directory includes the copyright notice and full license texts. [Source dictionary](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [Conversion code](https://github.com/merc-hecl/Inkzi/blob/2026-12-09/src/inkzi/datasets/text_conditions.py)
