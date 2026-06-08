<div align="center">

# DRA-FEGAT

## Denoising Residual-Aware Feature-Entity Graph Attention Network

**Interpretable network traffic anomaly detection with residual-guided heterogeneous graph attention**

</div>

---

<p align="center">
  <img src="assets/fig01_pipeline_overview.png" width="920" alt="DRA-FEGAT pipeline">
</p>

<div align="center">

**DRA-FEGAT** combines denoising residual learning, feature-entity graph construction,  
and relation-aware graph attention for imbalanced network traffic anomaly detection.

</div>

> **Core idea:** Learn normal traffic patterns with a Denoising Autoencoder, expose residual deviations, and use them to guide graph attention over network entities such as IPs, ports, protocols, and TCP flags.

---

## Overview

Network traffic anomaly detection is difficult because attack signals are often weak, sparse, and tied to specific network entities. A flow may look ordinary in isolation, but become suspicious when connected with a destination port, protocol, TCP flag, source IP, or behavioral pattern.

DRA-FEGAT treats network flows as graph nodes and connects them to feature/entity nodes. A Denoising Autoencoder (DAE) extracts latent representations, reconstruction errors, and residual vectors. These residual signals then guide a relation-aware Graph Attention Network to identify which entity relations are most informative for anomaly detection.

---

## Highlights

- **DAE residual augmentation**: extracts latent features, reconstruction errors, and per-feature residual deviations.
- **Prototype distance features**: measure each flow's distance to normal and anomalous latent centers.
- **Feature-Entity graph**: links flows with source IP, destination IP, destination port, protocol, TCP flag, and behavior-bin entities.
- **Residual-guided attention**: injects DAE residual context into graph attention scoring.
- **Relation-level interpretability**: learns which relation types contribute most to each anomaly decision.
- **Imbalance-aware training**: uses focal loss and validation-based threshold calibration.

---

## Environment Setup

Create a fresh conda environment and install dependencies:

```bash
conda create -n drafegat_env python=3.10 -y
conda activate drafegat_env
pip install -r requirements.txt
```

---

## Data Preparation

Datasets are not included in this repository. Place CSV files under `dataset/`:

```text
dataset/
+-- embedded_system_network_security_dataset.csv
+-- cybersecurity_dataset.csv
```

| Dataset | Download | Adapter | Label handling |
|:--|:--|:--|:--|
| Embedded System Network Security Dataset | [Kaggle](https://www.kaggle.com/datasets/ziya07/network-traffic-anomaly-detection-dataset) | `embedded` | Binary normal/anomaly label |
| Cybersecurity Intrusion Simulated Network Dataset | [Kaggle](https://www.kaggle.com/datasets/smmmmmmmmmmmm/cybersecurity-intrusion-simulated-network) | `cyber` | Multiple attack types are merged into anomaly |

For Dataset 2, `AnomalyScore` is used by default. It can be disabled with `--without-anomaly-score`.

---

## Quick Start

Run DRA-FEGAT on Dataset 1:

```powershell
python scripts/train_drafegat.py ^
  --data-adapter embedded ^
  --csv dataset/embedded_system_network_security_dataset.csv ^
  --device cpu
```

Run DRA-FEGAT on Dataset 2:

```powershell
python scripts/train_drafegat.py ^
  --data-adapter cyber ^
  --csv dataset/cybersecurity_dataset.csv ^
  --device cpu
```

Outputs are saved under `results/` and checkpoints are saved under `checkpoints/`.

---

## Baselines

Run baseline methods:

```bash
python run_baselines.py
python run_community_baselines.py
python scripts/run_cyber_baselines.py
```

Implemented baselines include KNN Distance, Diagonal Gaussian, SVM, Random Forest, XGBoost-style models, Dilated CNN, BiLSTM+Attention, and ensemble variants.

---

## Citation

Citation information will be updated after the paper is publicly available.

```bibtex
@misc{liu2026drafegat,
  title  = {Denoising Residual-Aware Feature-Entity Graph Attention Network for Traffic Anomaly Detection},
  author = {Liu, Yang and Kou, Xiaoran and Sun, Peng and Boukerche, Azzedine},
  year   = {2026}
}
```

---

<div align="center">

**DRA-FEGAT**  
*Residuals reveal deviations. Graphs connect entities. Attention explains anomalies.*

</div>
