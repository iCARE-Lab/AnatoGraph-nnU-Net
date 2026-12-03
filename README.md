<div align="center">

# AnatoGraph-nnU-Net
**Cross-Dataset 3D Aortic and Abdominal Segmentation via Graph Refinement**

*IEEE CCWC 2027 (Accepted)*

Denna Alex¹ · Joseph Martinez¹ · Charlie Sobyanina¹ · Olamide Alabi² · Muhammad Imran¹  
¹ [iCARE Lab](https://icare-lab.github.io), Kennesaw State University &nbsp;·&nbsp; ² Emory University

[![iCARE Lab](https://img.shields.io/badge/iCARE_Lab-KSU-0A66C2?style=flat-square)](https://icare-lab.github.io)
[![Release v1.0.0](https://img.shields.io/badge/Checkpoints-50_Models_(v1.0.0)-16A34A?style=flat-square&logo=github)](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/tag/v1.0.0)
[![nnU-Net v2](https://img.shields.io/badge/nnU--Net_v2-2.8.1-0D9488?style=flat-square)](https://github.com/MIC-DKFZ/nnUNet)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-Apache_2.0-475569?style=flat-square)](LICENSE)

[Quickstart](#quickstart) · [Benchmarks & Model Zoo](#benchmarks--model-zoo) · [Visual Results](#visual-results) · [Train & Evaluate](#train--evaluate) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/anatograph_overview.png" width="100%" alt="AnatoGraph-nnU-Net Architecture">
</p>

**AnatoGraph-nnU-Net** extends the 3D `nnU-Net v2` ResEnc-L backbone across incompatible CT/CTA label spaces via four linked modules: [**FCLF**](src/anatograph_nnunet/label_space/factors.py) *(shared structure/region/compartment embeddings; [factors](configs/labels/universal_label_factors.yaml))* → [**BMGC**](src/anatograph_nnunet/topology/ops.py) *(differentiable centerline & signed-distance gating; [losses](src/anatograph_nnunet/losses/anatograph_loss.py))* → [**FTNR**](src/anatograph_nnunet/refinement/sparse_refiner.py) *(top-$K$ $48^3$ native-resolution crop repair)* → [**CAGR**](src/anatograph_nnunet/refinement/class_aware_graph_refiner.py) *(24-node aortic anatomy graph refiner; [network](src/anatograph_nnunet/networks/anatograph.py), [trainer](src/anatograph_nnunet/trainers/nnunet_trainer_anatograph.py))*.

---

## Quickstart

```bash
# 1. Clone & install (Python >= 3.10, CUDA PyTorch, nnU-Net v2.8.1)
git clone https://github.com/iCARE-Lab/AnatoGraph-nnU-Net.git && cd AnatoGraph-nnU-Net
PYTHON_BIN=python3.11 bash scripts/setup_env.sh && source .venv/bin/activate && source scripts/env.sh

# 2. Download SHA-256 verified weights (add '--folds 0' for a single fold, or '--list' to browse)
python scripts/download_checkpoints.py --model E10_SEGA_AVT

# 3. Segment 3D NIfTI volumes (place *_0000.nii.gz scans inside input/)
anatograph-predict --model-dir checkpoints/E10_SEGA_AVT --input input/ --output predictions/ --folds 0 1 2 3 4
```

---

## Benchmarks & Model Zoo

Five-fold cross-validation across **229 development scans** (57 held-out test scans; exact IDs in [`benchmark_partitions.json`](datasets/splits/benchmark_partitions.json)). Click `F0`–`F4` to download individual fold archives directly from [Release v1.0.0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/tag/v1.0.0):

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
| `E18_AortaSeg24_CAGR` | `E10` + CAGR on AortaSeg24 (`5.54 mm` HD95, `88.73%` clDice) | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E18_AortaSeg24_CAGR_fold4.tar) |
| `E02_SEGA_AVT` | ResEnc-L baseline on SEGA/AVT | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_SEGA_AVT_fold4.tar) |
| `E02_ImageTBAD` | ResEnc-L baseline on ImageTBAD | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_ImageTBAD_fold4.tar) |
| `E02_BTCV` | ResEnc-L baseline on BTCV | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_BTCV_fold4.tar) |
| `E02_AortaSeg24` | ResEnc-L baseline on AortaSeg24 | [F0](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold0.tar) · [F1](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold1.tar) · [F2](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold2.tar) · [F3](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold3.tar) · [F4](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/E02_AortaSeg24_fold4.tar) |

Checksums: [`SHA256SUMS.txt`](https://github.com/iCARE-Lab/AnatoGraph-nnU-Net/releases/download/v1.0.0/SHA256SUMS.txt) · [`configs/checkpoints_manifest.json`](configs/checkpoints_manifest.json)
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

1. **Prepare Data:** Point [`configs/paths.example.sh`](configs/paths.example.sh) (`cp configs/paths.example.sh configs/paths.local.sh`) to your authorized dataset folders, then run [`bash scripts/prepare_all.sh`](scripts/prepare_all.sh) to convert, verify locked splits, and preprocess with our exact ResEnc-L plans.
2. **Train & Evaluate ([`train.py`](src/anatograph_nnunet/cli/train.py) · [`evaluate.py`](src/anatograph_nnunet/cli/evaluate.py)):**

```bash
# Joint 4-dataset pretraining -> target fine-tuning (use --initial-lr 0.001 for aortaseg24 & avt)
anatograph-train --experiment E10 --dataset joint --fold 0 --seed 2026
anatograph-train --experiment E10 --dataset aortaseg24 --fold 0 --seed 2026 --initial-lr 0.001

# Evaluate NIfTI predictions (DSC, NSD@1mm, HD95, clDice, Fragmentation Excess)
anatograph-evaluate --predictions predictions/ --references labels/ --dataset-json checkpoints/E10_AortaSeg24/dataset.json --output metrics/
```

<details>
<summary><b>Baseline (<code>E02</code>), CAGR Adapter (<code>E18</code>) & Repository Map</b></summary>
<br>

```bash
# ResEnc-L baseline (E02)
anatograph-train --experiment E02 --dataset aortaseg24 --fold 0 --seed 2026

# CAGR multi-zone graph adapter (E18) on frozen E10 fold
anatograph-train --experiment E18 --dataset aortaseg24 --fold 0 --seed 2026 \
  --initial-lr 0.0001 --num-epochs 120 --freeze-base-for-cagr \
  --pretrained-weights checkpoints/E10_AortaSeg24/fold_0/checkpoint_final.pth

# Run syntax & unit test suite
bash scripts/check_project.sh
```

- [`src/anatograph_nnunet/`](src/anatograph_nnunet) — Core PyTorch & nnU-Net v2 modules, trainer, losses, and CLI
- [`configs/`](configs) — [Dataset specs](configs/datasets), [FCLF label projections](configs/labels), [ResEnc-L plans](configs/plans), and [experiment matrix](configs/experiments/experiment_matrix.yaml)
- [`datasets/splits/`](datasets/splits) — Leakage-free 5-fold splits and [229/57 benchmark partitions](datasets/splits/benchmark_partitions.json)
- [`scripts/`](scripts) — [Checkpoint downloader](scripts/download_checkpoints.py), [data prep](scripts/prepare_all.sh), and [paired statistics](scripts/analysis/statistical_analysis.py)
- [`tests/`](tests) — Unit tests for modules, losses, splits, and metrics
</details>

---

## Citation

```bibtex
@inproceedings{alex2027anatograph,
  title     = {AnatoGraph-nnU-Net: Cross-Dataset 3D Aortic and Abdominal Segmentation via Graph Refinement},
  author    = {Alex, Denna and Martinez, Joseph and Sobyanina, Charlie and Alabi, Olamide and Imran, Muhammad},
  booktitle = {IEEE 17th Annual Computing and Communication Workshop and Conference (CCWC)},
  year      = {2027}
}
```

<div align="center">
<sub>Licensed under <a href="LICENSE">Apache-2.0</a> · Research use only · Datasets subject to original licenses · <a href="https://icare-lab.github.io">iCARE Lab</a>, Kennesaw State University</sub>
</div>
