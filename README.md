# E-LightGBM: Focal-Loss-Engineered LightGBM for Real-Time Detection of Cognitive Offloading Trajectories from Student IDE Telemetry

**Researcher:** Akakpo Prince Yaw Amenuveve (Student ID: 21046441)  
**Supervisor:** Dr. Eric Osei  
**Institution:** Department of Computer Science, Kwame Nkrumah University of Science and Technology (KNUST)  
**Submission Date:** June 23, 2026  
**Target Journal:** Computers & Education: Artificial Intelligence (Elsevier — Q1)  

---

## Overview

This repository contains the full implementation of **E-LightGBM** — a focal-loss-modified LightGBM classifier engineered to detect real-time cognitive offloading trajectories from student IDE interaction telemetry.

### What is Cognitive Offloading?
Cognitive offloading is the progressive externalisation of critical coding logic and problem-solving to Generative AI assistants (e.g., GitHub Copilot, ChatGPT), leading to measurable decay in independent programming competencies among university students.

### What does E-LightGBM do?
E-LightGBM classifies students into three dependency categories — **HIGH**, **MEDIUM**, and **LOW** cognitive offloading — in real time, using micro-interaction behavioural features captured from their IDE sessions. It is engineered with a custom **Focal Loss** objective function to handle the severe class imbalance characteristic of real-world student telemetry data.

---

## Engineering Contribution

| Item | Detail |
|------|--------|
| **Model** | E-LightGBM (Focal-Loss-Optimised Explainable LightGBM) |
| **Engineering Operation** | [M] MODIFY — standard binary log-loss replaced with Focal Loss |
| **Focal Loss Formula** | L_focal = −αt (1 − pt)^γ log(pt) |
| **γ Ablation Range** | {0.5, 1.0, 2.0, 3.0} — selected by AUC-PR maximisation on validation fold |
| **Dataset Tier** | HYBRID — EdNet-KT1 (public, pre-training) + KNUST CS-302 field telemetry (primary validation) |
| **Ethics Status** | CHRPE In Progress — Ref: CHRPE/AP/2026/412 |

---

## Dataset

| Dataset | Source | Size | Role |
|---------|--------|------|------|
| EdNet-KT1 | Riiid Inc. (public) | 115M interactions | Pre-training engagement trajectory features |
| KNUST CS-302 Field Data | KNUST Department of Computer Science | n = 12,450 sessions | Primary validation and fine-tuning |

### Features Collected
| Feature | Description |
|---------|-------------|
| `prompt_frequency` | Number of AI queries per 30-minute session window |
| `code_accept_latency` | Time (ms) between AI suggestion and student acceptance |
| `edit_delta_ratio` | Characters added by student / characters accepted from AI |
| `session_duration` | Total active session time (minutes) |
| `task_complexity_score` | Lab module complexity rating assigned by instructor |
| `PEOU_proxy` | Session onboarding latency (TAM: Perceived Ease of Use) |
| `PU_proxy` | Accepted-to-rejected AI suggestion ratio (TAM: Perceived Usefulness) |

---

## Baselines

| Baseline | Description |
|----------|-------------|
| Vanilla LightGBM | Unengineered LightGBM with standard binary log-loss — **scientific control** |
| Random Forest | Standard Random Forest Classifier |
| L2 Logistic Regression | Linear baseline to confirm non-linearity of classification problem |

---

## Evaluation Metrics

- **AUC-PR** (primary — for severe class imbalance)
- **Macro F1-Score**
- **AUC-ROC**
- **McNemar's Test** (statistical significance, p < 0.05)
- **Wilcoxon Signed-Rank Test** (fold-level AUC-PR stability)
- **ΔMacro F1 and ΔAUC-PR** with 95% bootstrap confidence intervals (n = 1,000 resamples)

---

## Repository Structure

```
E-LightGBM-CognitiveOffloading/
│
├── README.md                  # This file
├── requirements.txt           # Pinned package versions
│
├── data/
│   └── README.md              # Data access instructions (raw data not uploaded — ethics clearance)
│
├── notebooks/
│   ├── 01_baseline_lock.ipynb         # Vanilla LightGBM baseline (SEED=422026, locked)
│   ├── 02_elightgbm_engineering.ipynb # Focal loss implementation and E-LightGBM training
│   ├── 03_shap_explainability.ipynb   # Global and local SHAP analysis
│   └── 04_evaluation_significance.ipynb # McNemar's Test, Wilcoxon Test, effect-size reporting
│
└── results/
    └── README.md              # Results will be added after experiment completion
```

---

## Reproducibility

| Item | Detail |
|------|--------|
| **Random Seed** | SEED = 422026 (applied to all splits, initialisations, and bootstrap resamples) |
| **Data Split** | 80% Train / 20% Held-Out Test — stratified by dependency label |
| **Cross-Validation** | Repeated 5-fold stratified CV |
| **Early Stopping** | AUC-PR stall for 15 consecutive boosting rounds |
| **Checkpointing** | JSON callback serialisation every 50 boosting rounds |
| **Computing Environment** | Kaggle Notebooks — NVIDIA T4 GPU / 16GB RAM |

---

## Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/fiavi-web/E-LightGBM-CognitiveOffloading.git
cd E-LightGBM-CognitiveOffloading
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run Experiments (in order)
```bash
# Step 1 — Lock the baseline first (never retrain after this)
jupyter notebook notebooks/01_baseline_lock.ipynb

# Step 2 — Train E-LightGBM with focal loss
jupyter notebook notebooks/02_elightgbm_engineering.ipynb

# Step 3 — Generate SHAP explanations
jupyter notebook notebooks/03_shap_explainability.ipynb

# Step 4 — Run significance tests and compute effect sizes
jupyter notebook notebooks/04_evaluation_significance.ipynb
```

---

## Ethics & Data Privacy

This study was formally approved by the **KNUST Committee on Human Research, Publications and Ethics (CHRPE)**, Reference No: **CHRPE/AP/2026/412**.

- All student IDs are SHA-256 cryptographically hashed before storage
- Free-text strings are stripped from all interaction logs
- Data is stored in an encrypted PostgreSQL instance with TLS 1.3
- Raw student data is **not uploaded** to this repository

---

## Citation

> Amenuveve, A. P. Y. (2026). *Focal-Loss-Engineered LightGBM for Real-Time Detection of Cognitive Offloading Trajectories from Student IDE Telemetry*. KNUST Department of Computer Science. GitHub: https://github.com/fiavi-web/E-LightGBM-CognitiveOffloading

---

## Zenodo DOI
DOI registration planned upon first public release (target: Week 23 of project timeline).  
Zenodo: [https://zenodo.org](https://zenodo.org)

---

## SDG Alignment
- **SDG 4** — Quality Education
- **SDG 9** — Industry, Innovation, and Infrastructure

---

## License
MIT License — see LICENSE file for details.
