# Model weights and data licenses

[Overview](README.md) · [Training](training.md) · [Viewer](inference-viewer.md) · [Experiment archives](experiments.md)

The model weights follow the licenses and terms of the training datasets and are for non-commercial research only.

## Models

- The base model trains on isolated character trajectories from CASIA-OLHWDB and whole-word trajectories from DeepWriting Extended.
- The default model adds the standard-glyph writer `1312` to the base model through fine-tuning. The web viewer loads this model by default.

Model versions use `YYYY-MM-DD`.

## Data sources

| Source | Use | License or terms |
| --- | --- | --- |
| CASIA-OLHWDB | Training on isolated characters, fitting the curve vocabulary, and experiments on short sequences | Academic research agreement. [CASIA-OLHWDB terms](https://nlpr.ia.ac.cn/databases/download/CASIA-OLHWDB-Chinese.pdf) |
| DeepWriting Extended | Training on whole English words, fitting the curve vocabulary, and experiments on short sequences | CC BY-NC-SA 4.0 and additional terms from ETH Zürich. [DeepWriting data license](https://files.ait.ethz.ch/projects/deepwriting/license.pdf) |
| IAM-OnDB | English handwriting included in DeepWriting Extended | Non-commercial research use. [IAM-OnDB terms](https://fki.tic.heia-fr.ch/databases/download-the-iam-on-line-handwriting-database) |
| Make Me a Hanzi `dictionary.txt` | Building IDS conditions for Chinese character structure | LGPL-3.0-or-later. [Make Me a Hanzi license](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |
| Make Me a Hanzi `graphics.txt` | Experiments with standard glyphs | Arphic Public License. [Make Me a Hanzi license](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/COPYING) |

The model archives distribute `text-conditions.npz` under LGPL-3.0-or-later. This file contains IDS trees extracted and expanded from the Make Me a Hanzi dictionary. The `licenses/` directory includes the upstream copyright notice and license texts. [Source dictionary](https://github.com/skishore/makemeahanzi/blob/bddc96d41bef78427ed0e034e9f7e31d71fd1b92/dictionary.txt) · [Conversion code](https://github.com/merc-hecl/Inkzi/blob/716a30d6fd393355d1d3893e29479d410f6e5681/src/inkzi/datasets/text_conditions.py)
