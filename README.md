<div align="center">

# AnatoGraph-nnU-Net
**Cross-Dataset 3D Aortic and Abdominal Segmentation via Graph Refinement**

*IEEE CCWC 2027 (Accepted)*

Denna Alex¹ · Joseph Martinez¹ · Charlie Sobyanina¹ · Olamide Alabi² · Muhammad Imran¹  
¹ [iCARE Lab](https://icare-lab.github.io), Kennesaw State University &nbsp;·&nbsp; ² Emory University

[![iCARE Lab](https://img.shields.io/badge/iCARE_Lab-KSU-0A66C2?style=flat-square)](https://icare-lab.github.io)
[![Release v1.0.0](https://img.shields.io/badge/Checkpoints-50_Checkpoints_(v1.0.0)-16A34A?style=flat-square&logo=github)](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/tag/v1.0.0)
[![nnU-Net v2](https://img.shields.io/badge/nnU--Net_v2-2.8.1-0D9488?style=flat-square)](https://github.com/MIC-DKFZ/nnUNet)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![Code License](https://img.shields.io/badge/Code-Apache_2.0-475569?style=flat-square)](LICENSE)
[![Weights License](https://img.shields.io/badge/Weights-CC_BY--NC--SA_4.0-0F766E?style=flat-square)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

[Quickstart](#quickstart) · [Benchmarks & Model Zoo](#benchmarks--model-zoo) · [Visual Results](#visual-results) · [Train & Evaluate](#train--evaluate) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/anatograph_overview.png" width="100%" alt="AnatoGraph-nnU-Net Architecture">
</p>

**AnatoGraph-nnU-Net** extends the 3D `nnU-Net v2` ResEnc-L backbone (`E02`) through [**FCLF**](src/anatograph_nnunet/label_space/factors.py) *(shared structure, region & compartment embeddings; [factors](configs/labels/universal_label_factors.yaml))*, [**BMGC**](src/anatograph_nnunet/topology/ops.py) *(differentiable centerline & signed-distance gating; [losses](src/anatograph_nnunet/losses/anatograph_loss.py))*, and [**FTNR**](src/anatograph_nnunet/refinement/sparse_refiner.py) *(Top-4 native-resolution crops, 48 × 48 × 48 voxels)* (**`E10`**). An optional [**Class-Aware Residual Graph Refiner (CAGR)**](src/anatograph_nnunet/refinement/class_aware_graph_refiner.py) extends `E10` for 23-class aortic segmentation on AortaSeg24 (**`E18`**; [network](src/anatograph_nnunet/networks/anatograph.py), [trainer](src/anatograph_nnunet/trainers/nnunet_trainer_anatograph.py)).

---

## Quickstart

```bash
# 1. Clone and install (omit PYTHON_BIN if default python3 is >= 3.10)
git clone https://github.com/iCARE-Lab/AnatoGraph-nnU-Net.git
cd AnatoGraph-nnU-Net
PYTHON_BIN=python3.11 bash scripts/setup_env.sh
source .venv/bin/activate && source scripts/env.sh

# 2. Download one SHA-256 verified fold (~393 MiB; use '--list' to browse all 10 model groups)
python scripts/download_checkpoints.py --model E10_AortaSeg24 --folds 0

# 3. Place single-channel CTA scan(s) named *_0000.nii.gz inside input/ and run inference
mkdir -p input
anatograph-predict --model-dir checkpoints/E10_AortaSeg24 --input input/ --output predictions/ --folds 0 --device cuda
```

```text
AnatoGraph-nnU-Net/
├── input/case001_0000.nii.gz      # Input 3D CT/CTA scan (nnU-Net _0000 channel suffix)
├── predictions/case001.nii.gz     # Generated 3D segmentation mask
└── checkpoints/E10_AortaSeg24/    # Extracted plans, dataset.json & fold_0 checkpoint
```

<details>
<summary><b>Five-Fold Ensemble Inference, System Requirements & SSL Troubleshooting</b></summary>
<br>

```bash
# Optional 5-fold ensemble inference (~1.92 GiB total download; use --device cpu if no CUDA GPU)
python scripts/download_checkpoints.py --model E10_AortaSeg24 --folds 0 1 2 3 4
anatograph-predict --model-dir checkpoints/E10_AortaSeg24 --input input/ --output predictions_ensemble/ --folds 0 1 2 3 4 --device cuda
```

| Component | Tested Configuration |
|:---|:---|
| Operating system | Linux |
| Python | `3.11.15` (`>= 3.10` supported) |
| PyTorch | `2.8.0` (`2.8.0+cu129` in paper GPU runs) |
| CUDA (original GPU environment) | `12.9` |
| nnU-Net | `2.8.1` (unmodified package) |
| Hardware | CUDA-compatible NVIDIA GPU for GPU inference; CPU-only installation verified |

**SSL Troubleshooting (Institutional Proxies):** If HTTPS certificate verification fails, set `SSL_CERT_FILE` (and `PIP_CERT` for `pip`) to your system's trusted CA certificate bundle, and consult your IT administrator if custom proxy root certificates are required. Do not disable SSL verification.
</details>

---

## Benchmarks & Model Zoo

Reported scores are five-fold out-of-fold cross-validation metrics on the **229 development scans**—not results from the **57 independent held-out test scans** (exact split IDs in [`benchmark_partitions.json`](datasets/splits/benchmark_partitions.json)). Use [`download_checkpoints.py`](scripts/download_checkpoints.py) or click `F0`–`F4` (verify & install local `.tar` files via `download_checkpoints.py --archive-dir <dir> --model <id>`) from [Release v1.0.0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/tag/v1.0.0):

| Benchmark | Classes & Splits | ResEnc-L (`E02`) | AnatoGraph (`E10`) | `E10` Weights (5 Folds) |
|:---|:---|:---:|:---:|:---:|
| [**SEGA/AVT**](https://figshare.com/articles/dataset/Aortic_Vessel_Tree_AVT_CTA_Datasets_and_Segmentations/14806362) | 1 cls (`45` dev / `11` test)<br>[Config](configs/datasets/avt.yaml) · [Folds](datasets/splits/avt_5fold.json) · [Plan](configs/plans/Dataset502_SEGA_AVT/nnUNetResEncUNetLPlans.json) | 92.36% DSC<br>7.26 mm HD95 | **92.99% DSC**<br>**5.18 mm HD95** | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_SEGA_AVT_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_SEGA_AVT_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_SEGA_AVT_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_SEGA_AVT_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_SEGA_AVT_fold4.tar) |
| [**ImageTBAD**](https://github.com/XiaoweiXu/Dataset_Type-B-Aortic-Dissection) | 3 cls (`80` dev / `20` test)<br>[Config](configs/datasets/imagetbad.yaml) · [Folds](datasets/splits/imagetbad_5fold.json) · [Plan](configs/plans/Dataset503_ImageTBAD/nnUNetResEncUNetLPlans.json) | 77.81% DSC<br>15.99 mm HD95 | **79.87% DSC**<br>**15.05 mm HD95** | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_ImageTBAD_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_ImageTBAD_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_ImageTBAD_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_ImageTBAD_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_ImageTBAD_fold4.tar) |
| [**BTCV**](https://www.synapse.org/Synapse:syn3193805/wiki/217786) | 13 cls (`24` dev / `6` test)<br>[Config](configs/datasets/btcv.yaml) · [Folds](datasets/splits/btcv_5fold.json) · [Plan](configs/plans/Dataset504_BTCV/nnUNetResEncUNetLPlans.json) | 81.99% DSC<br>11.59 mm HD95 | **82.67% DSC**<br>**9.38 mm HD95** | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_BTCV_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_BTCV_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_BTCV_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_BTCV_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_BTCV_fold4.tar) |
| [**AortaSeg24**](https://aortaseg24.grand-challenge.org/) | 23 cls (`80` dev / `20` test)<br>[Config](configs/datasets/aortaseg24.yaml) · [Folds](datasets/splits/aortaseg24_5fold.json) · [Plan](configs/plans/Dataset501_AortaSeg24/nnUNetResEncUNetLPlans.json) | **78.57% DSC**<br>5.65 mm HD95 | 78.04% DSC<br>**5.55 mm HD95** *(-51% frag.)* | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_AortaSeg24_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_AortaSeg24_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_AortaSeg24_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_AortaSeg24_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_AortaSeg24_fold4.tar) |

<details>
<summary><b>Additional Checkpoints — Joint Pretraining (<code>E10_Joint</code>), CAGR Graph Refiner (<code>E18</code>) & Baselines (<code>E02</code>)</b></summary>
<br>

| Model ID | Role / Notes | Direct Fold Downloads (`v1.0.0`) |
|:---|:---|:---:|
| `E10_Joint` | 4-dataset joint backbone ([Folds](datasets/splits/joint_5fold.json) · [Plan](configs/plans/Dataset505_AnatoGraphJoint/nnUNetResEncUNetLPlans.json)) | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_Joint_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_Joint_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_Joint_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_Joint_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E10_Joint_fold4.tar) |
| `E18_AortaSeg24_CAGR` | `E10` + CAGR adapter on AortaSeg24 (see metric breakdown below) | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold4.tar) |
| `E02_SEGA_AVT` | ResEnc-L baseline on SEGA/AVT | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold4.tar) |
| `E02_ImageTBAD` | ResEnc-L baseline on ImageTBAD | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold4.tar) |
| `E02_BTCV` | ResEnc-L baseline on BTCV | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold4.tar) |
| `E02_AortaSeg24` | ResEnc-L baseline on AortaSeg24 | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold4.tar) |

**`E18_AortaSeg24_CAGR` Five-Fold Cross-Validation Summary:**

| E18 AortaSeg24 Metric | Value |
|:---|---:|
| Macro Dice | `78.03%` |
| Macro HD95 | `5.54 mm` |
| Foreground clDice (Table I) | `97.72%` |
| Macro clDice (class-wise mean) | `88.73%` |

Checksums & omit-optimizer note: [`SHA256SUMS.txt`](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/SHA256SUMS.txt) · [`configs/checkpoints_manifest.json`](configs/checkpoints_manifest.json) (weights omit optimizer state and are distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) for non-commercial academic research).
</details>

---

## Visual Results

<p align="center">
  <img src="assets/quantitative_charts.png" width="100%" alt="Quantitative Results">
</p>

<p align="center">
  <img src="assets/qualitative_results.png" width="100%" alt="Qualitative Comparison">
</p>

---

## Train & Evaluate

1. **Prepare Data:** Organize authorized datasets per the guide below, set paths in `configs/paths.local.sh` (`cp configs/paths.example.sh configs/paths.local.sh`), and run [`bash scripts/prepare_all.sh`](scripts/prepare_all.sh).
2. **Train & Evaluate ([`train.py`](src/anatograph_nnunet/cli/train.py) · [`evaluate.py`](src/anatograph_nnunet/cli/evaluate.py)):**

```bash
# Joint 4-dataset pretraining -> target fine-tuning (use --initial-lr 0.001 for aortaseg24 & avt)
anatograph-train --experiment E10 --dataset joint --fold 0 --seed 2026
anatograph-train --experiment E10 --dataset aortaseg24 --fold 0 --seed 2026 --initial-lr 0.001

# Evaluate matching NIfTI masks (e.g. predictions/case001.nii.gz vs labels/case001.nii.gz)
anatograph-evaluate --predictions predictions/ --references labels/ --dataset-json checkpoints/E10_AortaSeg24/dataset.json --output metrics/
```

> **Reproducibility Notes:** Joint pretraining (`Dataset505`) uses standard `nnU-Net` uniform case sampling with replacement and dataset-specific partial-label supervision (no per-dataset sampling weights). To reproduce the reported five-fold cross-validation results, evaluate each development case using only its assigned validation-fold model ([`collect_oof_predictions.py`](scripts/evaluate/collect_oof_predictions.py))—do not evaluate the development cohort with the five-fold ensemble.

<details>
<summary><b>Dataset Preparation Guide (Directory Layout, Case IDs, Labels & Preprocessing)</b></summary>
<br>

No raw CT/CTA scans are redistributed; obtain access from each dataset provider. Before running [`prepare_all.sh`](scripts/prepare_all.sh), place converted single-channel `.nii.gz` files into `imagesTr`/`labelsTr` (229 development cases) and `imagesTs`/`labelsTs` (57 held-out cases) matching [`benchmark_partitions.json`](datasets/splits/benchmark_partitions.json):

```text
<DatasetRoot>/
├── imagesTr/<case_id>_0000.nii.gz   # Development CT/CTA volumes
├── labelsTr/<case_id>.nii.gz        # Development integer segmentation masks
├── imagesTs/<case_id>_0000.nii.gz   # Held-out test CT/CTA volumes
└── labelsTs/<case_id>.nii.gz        # Held-out test masks (optional for conversion)
```

| Dataset Key (`configs/datasets/`) | Dev / Held-Out | Locked `case_id` Format (`benchmark_partitions.json`) | Foreground Labels (`0` = background) |
|:---|:---:|:---|:---|
| [`aortaseg24`](configs/datasets/aortaseg24.yaml) (`Dataset501`) | `80` / `20` | `AortaSeg24_0001` … `AortaSeg24_0100` | `1–23`: aortic zones & major branches |
| [`avt`](configs/datasets/avt.yaml) (`Dataset502`) | `45` / `11` | `SEGA_K001`, `SEGA_R001`, `SEGA_D001` *(KiTS/Rider/Dongyang NRRD → NIfTI)* | `1`: binary aortic vessel tree |
| [`imagetbad`](configs/datasets/imagetbad.yaml) (`Dataset503`) | `80` / `20` | `ImageTBAD_0002` … *(mapped from raw numeric `source_case_id`)* | `1`: true lumen, `2`: false lumen, `3`: FLT *(mapping used in our experiments)* |
| [`btcv`](configs/datasets/btcv.yaml) (`Dataset504`) | `24` / `6` | `BTCV_0001` … *(research split mapped from raw `img0001`)* | `1–13`: abdominal organs |

**Configure `configs/paths.local.sh` (required for training only, not pretrained inference):**

```bash
cp configs/paths.example.sh configs/paths.local.sh
# Edit configs/paths.local.sh with your local dataset directories (AVT, IMAGETBAD, BTCV follow the same pattern):
export AORTASEG24_IMAGES="/data/AortaSeg24/imagesTr"
export AORTASEG24_LABELS="/data/AortaSeg24/labelsTr"
export AORTASEG24_TEST_IMAGES="/data/AortaSeg24/imagesTs"
export AORTASEG24_TEST_LABELS="/data/AortaSeg24/labelsTs"

bash scripts/prepare_all.sh
```
**What `bash scripts/prepare_all.sh` executes:** (1) audits image/mask geometry ([`audit_dataset.py`](scripts/prepare_data/audit_dataset.py)), (2) converts `Dataset501–504` and builds 41-class `Dataset505_AnatoGraphJoint` ([`convert_to_nnunet.py`](scripts/prepare_data/convert_to_nnunet.py), [`build_joint_dataset.py`](scripts/prepare_data/build_joint_dataset.py)), (3) verifies zero overlap and exact 5-fold case counts ([`verify_locked_splits.py`](scripts/prepare_data/verify_locked_splits.py)), and (4) extracts fingerprints, applies the locked [`nnUNetResEncUNetLPlans.json`](configs/plans) plans, preprocesses `3d_fullres`, and installs [`datasets/splits/*_5fold.json`](datasets/splits).
</details>

<details>
<summary><b>Baseline (<code>E02</code>), CAGR Adapter (<code>E18</code>), Verification & Repository Map</b></summary>
<br>

```bash
# ResEnc-L baseline (E02)
anatograph-train --experiment E02 --dataset aortaseg24 --fold 0 --seed 2026

# CAGR multi-zone graph adapter (E18) initialized from matching E10 fold
anatograph-train --experiment E18 --dataset aortaseg24 --fold 0 --seed 2026 \
  --initial-lr 0.0001 --num-epochs 120 --freeze-base-for-cagr \
  --pretrained-weights checkpoints/E10_AortaSeg24/fold_0/checkpoint_final.pth

# Verify Python AST, shell syntax, repository layout & 22 unit tests
bash scripts/check_project.sh
```

- [`src/anatograph_nnunet/`](src/anatograph_nnunet) — Core PyTorch & nnU-Net v2 modules, trainer, losses, and CLI
- [`configs/`](configs) — [Dataset specs](configs/datasets), [FCLF label projections](configs/labels), [ResEnc-L plans](configs/plans), and [experiment matrix](configs/experiments/experiment_matrix.yaml)
- [`datasets/splits/`](datasets/splits) — Locked, disjoint five-fold case partitions and [229/57 benchmark partitions](datasets/splits/benchmark_partitions.json)
- [`scripts/`](scripts) — [Checkpoint downloader](scripts/download_checkpoints.py), [data prep](scripts/prepare_all.sh), [post-processing](scripts/evaluate/select_postprocessing.py), and [paired statistics](scripts/analysis/statistical_analysis.py)
- [`tests/`](tests) — Automated unit tests for modules, losses, splits, and metrics
</details>

---

## Citation

```bibtex
@inproceedings{alex2027anatograph,
  title     = {AnatoGraph-nnU-Net: Cross-Dataset 3D Aortic and Abdominal Segmentation via Graph Refinement},
  author    = {Alex, Denna and Martinez, Joseph and Sobyanina, Charlie and Alabi, Olamide and Imran, Muhammad},
  booktitle = {IEEE 17th Annual Computing and Communication Workshop and Conference (CCWC)},
  year      = {2027},
  note      = {Accepted}
}
```

<div align="center">
<sub>Code: <a href="LICENSE">Apache-2.0</a> · Pretrained Checkpoints: <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a> (non-commercial academic research only; not clinically validated) · Datasets subject to original provider terms · <a href="https://icare-lab.github.io">iCARE Lab</a>, Kennesaw State University</sub>
</div>
