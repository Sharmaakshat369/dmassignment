# EASTKB – Time Series Anomaly Detection Using Enhanced Anomaly Simulation and Triplet Contrastive Knowledge Base

**Research Paper Implementation and Experimental Evaluation**

Detect Anomalies • Learn Normal Patterns • Build Contrastive Knowledge • Evaluate Time Series

**Python • PyTorch • Deep Learning • Transformer • Contrastive Learning • Anomaly Detection**

---

## Overview

EASTKB is a deep learning-based framework for multivariate and univariate time series anomaly detection. This project implements and evaluates the method proposed in the research paper:

**"Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base"**

Published in *Knowledge-Based Systems*, Volume 331 (2025), Article 114800.

The framework combines Enhanced Anomaly Simulation (EAS), Spatio-Temporal Feature Extraction (STFE), and a Triplet Contrastive Knowledge Base (TrKB) to learn representative normal patterns and identify anomalous behavior in time series data.

The implementation is developed using Python and PyTorch, following the methodology and experimental configurations described in the research paper.

The project evaluates the EASTKB framework on three benchmark datasets:

- Server Machine Dataset (SMD)
- ASD Dataset
- AIOps Dataset

Each dataset is handled through a separate data-processing and training pipeline to preserve its original structure and dataset-specific experimental settings.

## Table of Contents

1. Research Problem & Proposed Solution
2. EASTKB Framework
3. Model Architecture
4. Dataset Description
5. Features and Implementation
6. Technology Stack
7. Project Structure
8. Installation and Setup
9. Running Experiments
10. Training and Evaluation
11. Experimental Progress
12. Future Work
13. References
14. Author

---

## 1. Research Problem & Proposed Solution

### The Problem

Time series anomaly detection is an important task in systems such as cloud infrastructure, industrial monitoring, server management, and application performance monitoring.

Anomalies represent unusual patterns or behaviors that differ from normal operating conditions.

Traditional anomaly detection approaches may struggle with:

- Complex temporal dependencies.
- Relationships between multiple variables.
- Limited availability of labeled anomalies.
- Difficulty learning representative normal patterns.
- Variations in anomaly shapes and durations.
- Distinguishing normal fluctuations from abnormal behavior.

### The Proposed Solution

EASTKB addresses these challenges through a combination of anomaly simulation, feature extraction, and contrastive knowledge learning.

The framework consists of three major components:

1. **Enhanced Anomaly Simulation (EAS):** Generates simulated anomalous patterns from time series data to improve the model's ability to distinguish normal and abnormal behavior.

2. **Spatio-Temporal Feature Extraction (STFE):** Extracts temporal and spatial representations using a dual-path encoder architecture.

3. **Triplet Contrastive Knowledge Base (TrKB):** Learns and maintains representative normal patterns through a contrastive knowledge base.

The learned representations are subsequently used to calculate anomaly scores and identify anomalous observations.

## 2. EASTKB Framework

The EASTKB framework follows the processing pipeline below:

**Input Time Series → Enhanced Anomaly Simulation → Spatio-Temporal Feature Extraction → Triplet Contrastive Knowledge Base → Anomaly Scoring → Evaluation**

### Major Components

**1. Enhanced Anomaly Simulation (EAS)**

EAS generates simulated anomalous time series patterns to provide additional training signals.

It uses trend-based modifications and selected feature dimensions to construct simulated anomalies.

**2. Spatio-Temporal Feature Extraction (STFE)**

STFE extracts two complementary types of information:

- Temporal features: Capture dependencies across time steps.
- Spatial features: Capture relationships between variables.

The two feature extraction paths are combined to obtain the final representation.

**3. Triplet Contrastive Knowledge Base (TrKB)**

TrKB maintains a collection of learnable knowledge slots representing normal patterns.

Contrastive learning helps the framework organize normal and simulated anomalous representations in the learned feature space.

**4. Anomaly Scoring**

During evaluation, the framework compares extracted representations with the learned normal knowledge base.

The distance to the most similar normal knowledge representation is used to calculate anomaly scores.

---

## 3. Model Architecture

The implementation follows the EASTKB architecture described in the research paper.

### Architecture Diagram

```text
             Input Time Series
                     |
                     v
       Enhanced Anomaly Simulation
                     |
                     v
       Spatio-Temporal Feature
              Extraction
                     |
          +----------+----------+
          |                     |
          v                     v
    Temporal Path         Spatial Path
          |                     |
          +----------+----------+
                     |
                     v
        Feature Representation
                     |
                     v
      Triplet Contrastive
         Knowledge Base
                     |
                     v
          Normal Knowledge
             Matching
                     |
                     v
            Anomaly Score
                     |
                     v
         Threshold-Based
             Detection
                     |
                     v
          Evaluation Metrics
```

### Architecture Components

**1. Enhanced Anomaly Simulation Module**

Responsible for generating simulated anomalies using trend modifications and selected dimensions.

**2. Spatio-Temporal Feature Extraction Module**

Uses parallel temporal and spatial feature extraction paths to learn time-dependent and variable-dependent representations.

**3. Triplet Contrastive Knowledge Base Module**

Maintains learnable knowledge slots and optimizes representations using contrastive learning.

**4. EASTKB System and Training Module**

Combines the model components, manages the training process, calculates the optimization objective, and saves model checkpoints.

**5. Evaluation Module**

Calculates anomaly scores, applies threshold-based classification, and evaluates detection performance.

---

## 4. Dataset Description

The project evaluates EASTKB using three time series anomaly detection datasets.

### 4.1 Server Machine Dataset (SMD)

SMD is a multivariate time series dataset containing server monitoring measurements.

It is used to evaluate anomaly detection performance across multiple machine metrics.

**Dataset characteristics:**

- Multivariate time series.
- 38 variables per machine.
- Machine-specific training and testing data.
- Point-level anomaly labels.

The implementation uses a separate SMD data pipeline for loading, preprocessing, window generation, and evaluation.

### 4.2 ASD Dataset

The ASD dataset contains multivariate time series observations from three entities:

- OMI-7
- OMI-8
- OMI-9

**Dataset characteristics:**

- 19 variables.
- Three independent entities.
- Training and testing data stored in pickle files.
- Point-level binary anomaly labels.

Each entity is trained and evaluated independently.

The original dataset scaling is preserved during preprocessing.

### 4.3 AIOps Dataset

The AIOps dataset contains KPI time series observations used for anomaly detection in cloud services.

**Dataset characteristics:**

- Univariate time series.
- KPI measurements.
- Timestamp information.
- Anomaly labels.
- Multiple KPI identifiers.

The downloaded dataset contains:

- `phase2_train.csv.zip`
- `phase2_ground_truth.hdf.zip`

The paper uses the first KPI subsequence for its AIOps experiment.

Dataset inspection and validation are being performed before implementing the dedicated AIOps pipeline.

---

## 5. Features and Implementation

| Feature | Description |
|---|---|
| Dataset-Specific Pipelines | Separate data-processing pipelines for SMD, ASD, and AIOps |
| Data Validation | Checks dataset dimensions, labels, missing values, and data integrity |
| Sliding Window Generation | Converts time series observations into fixed-length windows |
| Enhanced Anomaly Simulation | Generates simulated anomalous patterns |
| Dual-Path Feature Extraction | Extracts temporal and spatial representations |
| Contrastive Knowledge Learning | Learns representative normal knowledge slots |
| Model Training | Optimizes the EASTKB framework using PyTorch |
| Checkpoint Management | Saves model checkpoints during training |
| Anomaly Scoring | Calculates anomaly scores using normal knowledge representations |
| Performance Evaluation | Evaluates point-wise and point-adjusted detection performance |
| GPU Acceleration | Supports CUDA-enabled PyTorch training |

---

## 6. Technology Stack

| Layer | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Numerical Computing | NumPy |
| Data Processing | Pandas |
| Dataset Serialization | Pickle |
| Model Architecture | Transformer-based Feature Extraction |
| Learning Method | Contrastive Learning |
| Optimization | Adam |
| GPU Acceleration | CUDA |
| Development Environment | Visual Studio Code |
| Version Control | Git |

---

## 7. Project Structure

```text
EASTKB/
│
├── data/
│   ├── SMD/
│   │
│   ├── ASD/
│   │   ├── omi-7_train.pkl
│   │   ├── omi-7_test.pkl
│   │   ├── omi-7_test_label.pkl
│   │   ├── omi-8_train.pkl
│   │   ├── omi-8_test.pkl
│   │   ├── omi-8_test_label.pkl
│   │   ├── omi-9_train.pkl
│   │   ├── omi-9_test.pkl
│   │   └── omi-9_test_label.pkl
│   │
│   └── AIOps/
│       ├── phase2_train.csv.zip
│       └── phase2_ground_truth.hdf.zip
│
├── outputs/
│   ├── ASD_GPU/
│   │   ├── omi-7/
│   │   ├── omi-8/
│   │   ├── omi-9/
│   │   └── all_results.json
│   │
│   └── SMD/
│
├── checkpoints/
│
├── eas.py
├── stfe.py
├── trkb.py
├── eastkb_system.py
│
├── smd_pipeline.py
├── asd_pipeline.py
│
├── train_smd.py
├── train_asd.py
│
├── inspect_asd.py
├── test_asd_pipeline.py
│
└── README.md
```

*Note: This is the documented project structure for the main implementation. Dataset-specific scripts and output folders may evolve as the AIOps implementation progresses.*

---

## 8. Installation and Setup

Follow these instructions to configure the project locally.

### Prerequisites

Make sure the following software is installed:

- Python
- pip
- Git
- Visual Studio Code or another Python-supported IDE
- NVIDIA GPU and compatible CUDA-enabled PyTorch installation (optional)

### Step 1: Clone the Repository

```bash
git clone <your-github-repository-url>
```

Navigate to the project directory:

```bash
cd EASTKB
```

### Step 2: Create a Virtual Environment

```bash
py -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

Install the required Python packages:

```bash
py -m pip install numpy pandas matplotlib scikit-learn
```

Install PyTorch using the appropriate command for your system from the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

### Step 4: Verify PyTorch and CUDA

```bash
py -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

---

## 9. Running Experiments

Each dataset has its own training pipeline.

### 9.1 SMD Experiment

Run the SMD training script:

```bash
py train_smd.py
```

The SMD pipeline handles dataset loading, preprocessing, model configuration, training, and evaluation.

### 9.2 ASD Experiment

Run all three ASD entities:

```bash
py train_asd.py --machines all --seeds 42 --output outputs/ASD_GPU
```

The training process evaluates:

- OMI-7
- OMI-8
- OMI-9

Each entity is trained independently.

Results are saved under the corresponding entity and seed directories.

### 9.3 AIOps Experiment

The AIOps KPI pipeline (`aiops_pipeline.py`), training/evaluation script (`train_aiops.py`), and pipeline/forward tests (`test_aiops_pipeline.py`, `test_aiops_forward.py`) are implemented and validated on the first KPI subsequence (`da10a69f-d836-3baa-ad40-3e548ecf1fbd`, 6,790 train / 1,697 val / 8,784 test observations).

Ten 100-epoch training runs (`seed_42` through `seed_51`) are saved under `outputs/AIOps/first_kpi/`, with combined metrics in `outputs/AIOps/all_results.json`.

---

## 10. Training and Evaluation

### Training Configuration

The framework uses the optimization and architectural settings specified by the research paper, with dataset-specific configurations.

Important configuration parameters include:

- Window size.
- Sliding window stride.
- Batch size.
- Attention heads.
- Knowledge base slots.
- Knowledge dimension.
- Learning rate.
- Number of epochs.
- Early stopping.
- EAS configuration parameters.

### Optimization

The EASTKB model is trained using the Adam optimizer and the multi-component objective implemented in the framework.

### Evaluation

The implementation evaluates anomaly detection performance using:

- Precision
- Recall
- F1-score

Both raw point-wise evaluation and point-adjusted evaluation are used in the existing dataset training scripts.

The evaluation process includes anomaly score calculation, threshold-based prediction, and comparison against ground-truth labels.

---

## 11. Experimental Progress

The implementation and experimental evaluation are being conducted dataset by dataset.

| Dataset | Implementation Status | Experimental Status |
|---|---|---|
| SMD | Implemented & Dashboard-Integrated | `machine-1-1` trained (`smoke5`, `ep40`, `ep100`); forensic audit completed (`reports/epoch40_epoch100_three_issue_forensic_audit.md`) |
| ASD | Implemented & Dashboard-Integrated | `omi-7`, `omi-8`, and `omi-9` trained (`outputs/ASD_GPU/`, `outputs/ASD/`, 100 epochs) |
| AIOps | Implemented & Dashboard-Integrated | First KPI (`da10a69f-d836-3baa-ad40-3e548ecf1fbd`) trained across 10 seeds (`outputs/AIOps/first_kpi/seed_42`–`seed_51`, 100 epochs) |

### ASD Experimental Results

The ASD experiments have been completed for all three entities using seed 42.

Generated results include:

- Model checkpoints.
- Test predictions.
- Evaluation results.
- Combined experiment summary.

The combined results are saved at:

```text
outputs/ASD_GPU/all_results.json
```

Further experimental analysis and comparison with the research paper remain part of the evaluation process.

---

## 12. Remaining Work

- **Additional Paper Benchmarks:** `MSL`, `SWaT`, and `UCR` are listed as `Not yet integrated / not evaluated` in `dashboard_service.py` (no local datasets, loaders, or checkpoints yet).
- **SMD Representation Diagnosis:** Address the unresolved TrKB slot collapse, AdaptiveFusion gate saturation, and STFE temporal collapse documented in `reports/epoch40_epoch100_three_issue_forensic_audit.md` if full paper reproduction on SMD is pursued.
- **Test Device Guard:** Update `test_eastkb_system.py::test_full_training_graph_gradient_participation` to pass `device="cpu"` or move input tensors to `trainer.device` so it passes on CUDA-enabled machines.
- **Cross-Benchmark Analysis:** Compare final experimental tables across SMD, ASD, and AIOps against the paper's reported findings.

---

## 13. References

Xia and Mao, **"Time series anomaly detection based on enhanced anomaly simulation and triplet contrastive knowledge base,"** *Knowledge-Based Systems*, Volume 331, 2025, Article 114800.

The implementation is developed as a research reproduction of the EASTKB methodology described in this paper.

---

## 14. Author

**Ravi Raj**

B.Tech – Information Technology  
National Institute of Technology, Raipur

**Project:** EASTKB – Time Series Anomaly Detection

**Research Focus:** Deep Learning, Time Series Analysis, and Anomaly Detection

*Implementing and evaluating research-driven anomaly detection methods using Python and PyTorch.*

---

**EASTKB – Learn Normal Patterns, Identify Anomalies, Understand Time Series.**
