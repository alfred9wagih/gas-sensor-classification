# Gas Sensor Array Drift: Multiclass Classification & Drift Analysis

A machine learning workflow in Python and `scikit-learn` investigating multiclass gas identification and **sensor drift** over time using metal-oxide gas sensor array measurements.

## Overview

Metal-oxide chemical gas sensors experience **sensor drift**—their electrical responses to identical gases shift gradually over weeks and months due to sensor aging, poisoning, and environmental variation. Consequently, classifiers trained on early recordings often degrade when deployed on future measurements.

This project frames gas identification as a **6-class classification problem** using 128 extracted sensor-array features and evaluates model generalization under two regimes:

1. **Standard Stratified Evaluation** (random 80/20 split with 5-fold stratified cross-validation).
2. **Chronological Drift Evaluation** (training on early batches and testing on later batches without temporal mixing).

## Dataset

* **Source:** UCI Machine Learning Repository — *Gas Sensor Array Drift Dataset at Different Concentrations* (UCI ID `270`; Vergara et al., 2012; Rodriguez-Lujan et al., 2014).
* **Size & Integrity:** `13,910` recordings collected over `36` months across `10` chronological batches (`batch1.dat`–`batch10.dat`), with `0` missing values and `0` duplicate rows.
* **Features (`128`):** `16` metal-oxide sensors $\times$ `8` features per sensor:
  * Steady-state resistance change ($\Delta R$)
  * Normalized resistance change ($\Delta R / R_0$)
  * Six exponential-moving-average (EMA) transient features ($\alpha \in \{0.1, 0.01, 0.001\}$ during rising and decaying phases)
* **Target (`6` Gas Classes):**
  1. Ethanol
  2. Ethylene
  3. Ammonia
  4. Acetaldehyde
  5. Acetone
  6. Toluene
* **Metadata (`batch`, `concentration`):** Retained solely for exploratory analysis, chronological drift splitting, and post-hoc error analysis—strictly excluded from model input features to prevent data leakage.

## Key Modeling Challenges

* **Concept Drift / Distribution Shift:** Non-stationary feature distributions across chronological batches (`batch1` through `batch10`).
* **Mild Class Imbalance & Unequal Batch Sizes:** Sample counts vary across both gas classes and temporal batches.
* **Wide Feature Scales & Heavy Tails:** Different feature types span several orders of magnitude and exhibit heavy-tailed distributions.
* **High Dimensionality & Collinearity:** Strong cross-sensor correlations across the 128 features.
* **Concentration-Dependent Signal Strength:** Lower gas concentrations produce weaker signal-to-noise ratios.

## Methodology & Evaluation

* **Leakage-Free Preprocessing:** Median imputation fallback and `StandardScaler` fit strictly inside `scikit-learn` `Pipeline` objects (`class_weight="balanced"` where supported).
* **Candidate Models:** Logistic Regression, Decision Tree, Support Vector Machine (SVM), $k$-Nearest Neighbors ($k$-NN), and Multi-Layer Perceptron (MLP), tuned via 5-fold stratified cross-validation (`SEED = 42`) optimizing **Macro-F1**.
* **Evaluation Protocols:**
  * **Protocol A (Standard Split):** Stratified 80/20 train/test split with 5-fold stratified CV on the training set.
  * **Protocol B (Temporal Drift Split):** Train on early batches (e.g., Batches 1–3) and evaluate sequentially on subsequent batches (`Batch 4` $\rightarrow$ `Batch 10`) to quantify performance decay over time.

## Repository Structure

```text
├── notebooks/
│   └── gas_sensor_drift_analysis.ipynb   # Full end-to-end analysis, EDA, and modeling workflow
├── data/                                 # Raw UCI batch files (batch1.dat ... batch10.dat)
├── README.md                             # Project documentation
└── requirements.txt                      # Python dependencies
```

## Notebook Workflow

1. **Problem Framing & Data Understanding** — Task formulation, domain challenges, and evaluation criteria.
2. **Data Acquisition & Documentation** — Sourcing notes (UCI ID `270` vs. `224`) and parsing `libsvm`-formatted batch files into a unified `pandas` DataFrame.
3. **Data Understanding (Quick Audit)** — Verification of completeness, duplicates, batch/class distributions, and feature scale summaries.
4. **Data Cleaning & Preprocessing** — Pipeline construction, leakage prevention safeguards, and train/test/CV split definitions.
5. **Exploratory Data Analysis (EDA)** — Class balance inspection, batch-level gas composition analysis, and feature distribution comparisons across gases.
6. **Model Training & Drift Evaluation** — Hyperparameter tuning, baseline vs. tuned comparisons, and batch-by-batch drift performance tracking.

## Getting Started

### Prerequisites

* Python 3.9+
* `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `ucimlrepo` (optional for automated download)

### Installation & Usage

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# Install dependencies
pip install numpy pandas scikit-learn matplotlib seaborn jupyter

# Launch Jupyter Notebook
jupyter notebook
```

## References

1. Vergara, A., Vembu, S., Ayhan, T., Ryan, M. A., Homer, M. L., & Huerta, R. (2012). *Chemical gas sensor drift compensation using classifier ensembles*. Sensors and Actuators B: Chemical, 166–167, 320–329.
2. Rodriguez-Lujan, I., Fonollosa, J., Vergara, A., Homer, M., & Huerta, R. (2014). *On the calibration of sensor arrays for pattern recognition using the minimal number of experiments*. Chemometrics and Intelligent Laboratory Systems, 130, 123–134.