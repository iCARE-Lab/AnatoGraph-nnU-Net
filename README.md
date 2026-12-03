<div align="center">

# AnatoGraph-nnU-Net

### Cross-Dataset 3D Aortic and Abdominal Segmentation via Graph Refinement

**IEEE CCWC 2027 — Accepted Paper**

Denna Alex · Joseph Martinez · Charlie Sobyanina · Olamide Alabi · Muhammad Imran

**[iCARE Lab](https://icare-lab.github.io) | Kennesaw State University**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB)
![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C)
![nnU-Net](https://img.shields.io/badge/nnU--Net-2.8.1-008080)
![Models](https://img.shields.io/badge/Checkpoints-50-177345)
![Datasets](https://img.shields.io/badge/Datasets-4-2563EB)
![License](https://img.shields.io/badge/License-Apache_2.0-0F766E)

[Overview](#overview) |
[Results](#results) |
[Installation](#installation) |
[Pretrained Models](#pretrained-models) |
[Inference](#inference) |
[Training](#training) |
[Citation](#citation)

</div>

## Overview

AnatoGraph-nnU-Net extends the 3D nnU-Net v2 ResEnc-L
backbone to support cross-dataset anatomical learning
and anatomy-aware segmentation refinement.

<p align="center">
  <img src="assets/architecture.svg" width="100%"
       alt="AnatoGraph-nnU-Net E10 architecture">
</p>

<p align="center">
  <em>Core AnatoGraph-nnU-Net architecture (E10).</em>
</p>

The framework incorporates four components:

| Component | Function |
|---|---|
| **FCLF** | Factorized Cross-Dataset Label Field |
| **BMGC** | Bidirectional Mask-Graph Consistency |
| **FTNR** | Failure-Triggered Native-Resolution Refinement |
| **CAGR** | Class-Aware Residual Graph Refiner |

Three model configurations are provided:

- **E02:** nnU-Net v2 ResEnc-L baseline.
- **E10:** FCLF + BMGC + FTNR with joint pretraining.
- **E18:** E10 with an additional CAGR adapter, evaluated on AortaSeg24.

## Results

Mean Dice scores from five-fold out-of-fold evaluation
on the development cohorts.

| Dataset | E02 | E10 | E18 |
|---|---:|---:|---:|
| SEGA/AVT | 92.36% | **92.99%** | — |
| ImageTBAD | 77.81% | **79.87%** | — |
| BTCV | 81.99% | **82.67%** | — |
| AortaSeg24 | **78.57%** | 78.04% | 78.03% |

<p align="center">
  <img src="assets/quantitative_charts.png" width="95%"
       alt="Quantitative segmentation results">
</p>

<p align="center">
  <img src="assets/qualitative_comparison.png" width="95%"
       alt="Qualitative comparison across four 3D CT and CTA benchmarks">
</p>

For AortaSeg24, mean fragmentation excess decreased
from 0.4625 to 0.225 with E10, with a small reduction
in mean Dice. The E18 pilot produced comparable
performance to E10.

These results are cross-validation results, not
independent held-out test results.

## Datasets

| Dataset | Foreground classes | Development | Held-out |
|---|---:|---:|---:|
| [AortaSeg24](https://aortaseg24.grand-challenge.org/) | 23 | 80 | 20 |
| [SEGA/AVT](https://figshare.com/articles/dataset/Aortic_Vessel_Tree_AVT_CTA_Datasets_and_Segmentations/14806362) | 1 | 45 | 11 |
| [ImageTBAD](https://github.com/XiaoweiXu/Dataset_Type-B-Aortic-Dissection) | 3 | 80 | 20 |
| [BTCV](https://www.synapse.org/Synapse:syn3193805/wiki/217786) | 13 | 24 | 6 |
| **Total** | **40** | **229** | **57** |

Dataset505 combines the 229 development cases into
a joint label space containing 40 foreground labels
and one background label.

Dataset access remains subject to the original
providers' data-use agreements and licenses.

The benchmark partitions are research-specific.
In particular, the BTCV partition is not the
official challenge evaluation split.

No original CT/CTA volumes or segmentation masks
are distributed in this repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/iCARE-Lab/AnatoGraph-nnU-Net.git
cd AnatoGraph-nnU-Net
```

Create the Python environment:

```bash
PYTHON_BIN=python3.11 bash scripts/setup_env.sh
source .venv/bin/activate
source scripts/env.sh
```

The original experiments used:

| Software | Version |
|---|---|
| Python | 3.11.15 |
| PyTorch | 2.8.0+cu129 |
| CUDA | 12.9 |
| nnU-Net | 2.8.1 |

For exact environment reproduction, install the
corresponding PyTorch build for your hardware.

No modifications to the installed nnU-Net package
are required.

## Pretrained Models

All 50 checkpoints across ten model groups are available in
[Release v1.0.0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/tag/v1.0.0).

| Model ID | Task | Folds |
|---|---|---:|
| `E10_AortaSeg24` | Aortic zones and branches | 5 |
| `E10_SEGA_AVT` | Aortic vessel tree | 5 |
| `E10_ImageTBAD` | Aortic dissection | 5 |
| `E10_BTCV` | Abdominal organs | 5 |
| `E10_Joint` | Joint pretraining | 5 |
| `E18_AortaSeg24_CAGR` | Aortic graph refinement | 5 |
| `E02_AortaSeg24` | AortaSeg24 baseline | 5 |
| `E02_SEGA_AVT` | SEGA/AVT baseline | 5 |
| `E02_ImageTBAD` | ImageTBAD baseline | 5 |
| `E02_BTCV` | BTCV baseline | 5 |

List model groups:

```bash
python scripts/download_checkpoints.py --list
```

Download one fold:

```bash
python scripts/download_checkpoints.py \
    --model E10_AortaSeg24 --folds 0
```

Download all five folds of a model:

```bash
python scripts/download_checkpoints.py \
    --model E10_AortaSeg24
```

The distributed checkpoints omit optimizer state.
They are intended for inference and pretrained
weight initialization, not exact training resumption.

## Inference

Place input NIfTI scans in a directory named
`input/`, using nnU-Net single-channel naming:

```text
input/
  case001_0000.nii.gz
  case002_0000.nii.gz
```

Run single-fold inference:

```bash
anatograph-predict \
    --model-dir checkpoints/E10_AortaSeg24 \
    --input input \
    --output predictions \
    --folds 0 \
    --device cuda
```

For five-fold ensemble inference, download all
five folds and specify `--folds 0 1 2 3 4`.

Output segmentation masks are saved as NIfTI files.

The joint model is primarily intended for
pretrained weight transfer to task-specific models.

## Training

### 1. Prepare the datasets

Obtain authorized access to the four datasets.

```bash
cp configs/paths.example.sh configs/paths.local.sh
```

Edit the local paths to point to the correctly
partitioned and named CT/CTA images and masks.

The original case mappings, locked five-fold splits
and preprocessing plans are located in:

```text
datasets/splits/
configs/plans/
```

Prepare the data:

```bash
bash scripts/prepare_all.sh
```

### 2. Train the baseline (E02)

```bash
anatograph-train \
    --experiment E02 \
    --dataset aortaseg24 \
    --fold 0 --seed 2026
```

### 3. Joint pretraining (E10)

```bash
anatograph-train \
    --experiment E10 \
    --dataset joint \
    --fold 0 --seed 2026
```

### 4. Dataset-specific fine-tuning (E10)

```bash
anatograph-train \
    --experiment E10 \
    --dataset aortaseg24 \
    --fold 0 --seed 2026 \
    --initial-lr 0.001
```

Use `--initial-lr 0.001` for AortaSeg24 and
SEGA/AVT. Use the default training learning rate
for ImageTBAD and BTCV.

Each target fold initializes from its corresponding
joint-pretraining fold.

### 5. Train CAGR (E18)

After completing the corresponding E10
AortaSeg24 fold:

```bash
anatograph-train \
    --experiment E18 \
    --dataset aortaseg24 \
    --fold 0 --seed 2026 \
    --initial-lr 0.0001 \
    --num-epochs 120 \
    --freeze-base-for-cagr \
    --pretrained-weights \
    checkpoints/E10_AortaSeg24/fold_0/checkpoint_final.pth
```

The pretrained checkpoint must be the matching
E10 fold. It can be downloaded or obtained from
the locally completed E10 training run.

Repeat the corresponding training stages for folds
0 through 4 to reproduce five-fold cross-validation.

Training configurations and output paths are recorded
under `results/runs/`.

## Evaluation

Evaluate predictions against corresponding
reference segmentation masks:

```bash
anatograph-evaluate \
    --predictions predictions \
    --references references \
    --dataset-json checkpoints/E10_AortaSeg24/dataset.json \
    --output evaluation
```

The evaluation implementation supports:

- Dice similarity coefficient
- Normalized surface Dice (1 mm)
- 95th-percentile Hausdorff distance
- Foreground clDice
- Fragmentation excess

For reproduction of cross-validation results,
evaluate every development case using only the model
from its assigned validation fold. Do not evaluate
development cases using the five-fold ensemble.

Additional evaluation and statistical-analysis
utilities are provided under `scripts/`.

## Repository Structure

```text
AnatoGraph-nnU-Net/
├── assets/       # Architecture and result figures
├── configs/      # Dataset, model and label configurations
├── datasets/     # Benchmark partitions and locked folds
├── scripts/      # Preparation and evaluation utilities
├── src/          # Core Python implementation
├── tests/        # Automated verification
├── README.md
├── LICENSE
├── CITATION.cff
├── pyproject.toml
└── requirements.txt
```

## Verification

```bash
bash scripts/check_project.sh
```

## Citation

If you use this implementation in your research,
please cite:

```bibtex
@inproceedings{alex2027anatograph,
  title={AnatoGraph-nnU-Net: Cross-Dataset 3D Aortic
         and Abdominal Segmentation via Graph Refinement},
  author={Alex, Denna and Martinez, Joseph and
          Sobyanina, Charlie and Alabi, Olamide and
          Imran, Muhammad},
  booktitle={IEEE CCWC},
  year={2027},
  note={Accepted}
}
```

Publication details and DOI will be updated once
available.

## Acknowledgments

We acknowledge the nnU-Net developers and the
providers of AortaSeg24, SEGA/AVT, ImageTBAD,
and BTCV.

## License

See [LICENSE](LICENSE). Dataset and pretrained
checkpoint distribution is subject to applicable
data-use terms and institutional approval.

This software is intended for research purposes.
It has not been established as a clinically
validated diagnostic system.

---

<div align="center">
  Developed by the
  <a href="https://icare-lab.github.io">iCARE Lab</a>
  at Kennesaw State University.
</div>
