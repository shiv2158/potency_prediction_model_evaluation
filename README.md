# Benchmarking Classical and Quantum Machine Learning for Potency Prediction Across Ten Therapeutically Relevant Targets

**Shiv Garg<sup>1</sup>, Sara Garg<sup>2</sup>**

<sup>1</sup>Georgia Institute of Technology, Atlanta, GA 30332, USA — sgarg349@gatech.edu  
<sup>2</sup>Emory University, Atlanta, GA 30322, USA

---

## Overview

This repository contains the full pipeline for benchmarking five supervised classifiers — gradient boosting classifier (GBC), random forest (RF), neural network (NN), quantum support vector machine (QSVM), and variational quantum classifier (VQC) — on binary potency prediction across ten therapeutically diverse protein targets. Datasets range from 45 to 18,286 compounds.

Across 48 valid target–threshold tasks, no model class globally dominated (best-quantum vs. best-classical Wilcoxon p = 0.189). Classical ensembles excelled on data-rich, structurally coherent targets (e.g., BACE1), while quantum kernels held a consistent edge on sparse, structurally bimodal targets (e.g., Mtb DprE1). The strongest predictor of quantum advantage was the per-target best-quantum/best-classical Cohen's κ gap (Spearman ρ = 0.721, p = 0.019).

---

## Repository Structure

```
.
├── main.py                            # Full benchmarking pipeline.
├── submit_job.sh                      # SLURM array job submission script.
├── data.csv                           # Preprocessed compound dataset (2,059 columns).
├── aggregate_results.csv              # Aggregated performance metrics across all models, targets, and thresholds.
├── optimized_hyperparameters_full.csv # Best ROC-AUC and optimal hyperparameter configuration per model/target/threshold combination.
├── research_results/                  # Output directory; metrics.json written per model/target/threshold.
└── requirements.txt                   # Python dependencies with pinned versions.
```

---

## Dataset

`data.csv` contains 2,059 columns:

| Column group | Description |
|---|---|
| `protein` | Target name (10 unique values; see table below) |
| `SMILES` | Canonical SMILES string |
| `pIC50` | Negated base-10 logarithm of IC50 |
| `MW`, `LogP`, `TPSA`, `LabuteASA`, `HBD`, `HBA`, `RotatableBonds`, `RingCount` | RDKit physicochemical descriptors |
| `ECFP4_0` … `ECFP4_2047` | 2048-bit ECFP4 fingerprints (diameter = 4) |

### Targets

| Target | Disease | Organism | N |
|---|---|---|---|
| p53 | Cancer | *H. sapiens* | 45 |
| ACE2 | COVID-19 | *H. sapiens* | 149 |
| Mtb DprE1 | Tuberculosis | *M. tuberculosis* H37Rv | 172 |
| PCSK9 | Cardiovascular disease | *H. sapiens* | 331 |
| Pf DHODH | Malaria | *P. falciparum* | 561 |
| neuraminidase | Influenza | Influenza A H1N1 | 619 |
| insulin_receptor | Type 2 diabetes | *H. sapiens* | 2,359 |
| reverse_transcriptase | HIV/AIDS | HIV-1 | 7,653 |
| BACE1 | Alzheimer's disease | *H. sapiens* | 16,979 |
| NPC1 | Niemann-Pick type C | *H. sapiens* | 18,286 |

---

## Pipeline Summary

### Feature engineering

A size-adaptive three-stage pipeline is applied per target:

1. Variance filtering of ECFP4 fingerprint bits at a dataset-size-dependent threshold.
2. Dimensionality reduction: top-variance selection (N ≤ 50), Tanimoto kernel PCA (50 < N ≤ 500), or Jaccard-metric UMAP (N > 500).
3. 95%-variance PCA of the eight physicochemical descriptors.

For quantum models, a secondary PCA compresses features to 6, 8, or 10 components (for N ≤ 50, 50 < N ≤ 5,000, and N > 5,000, respectively) to satisfy qubit-count constraints.

### Evaluation protocol

Binary activity labels are assigned at multiple pIC50 thresholds per target (dataset quartiles and pharmacological anchors 6.0, 7.0, 8.0; retained only when both classes contain ≥ 5 compounds). Partitioning follows a size-adaptive scheme:

| Dataset size | Protocol |
|---|---|
| N ≤ 50 | Stratified random 80/20 split |
| 50 < N ≤ 5,000 | 3-fold Bemis–Murcko scaffold-stratified GroupShuffleSplit (80/20) |
| N > 5,000 | Fixed 70/15/15 scaffold-stratified split |

All five models within a given target–threshold combination are evaluated on an identical data partition.

### Classical models (scikit-learn)

- **RF**: balanced class weighting; hyperparameters selected via nested stratified CV.
- **GBC**: stochastic subsampling and minimum impurity decrease; nested CV tuning.
- **NN**: L2 regularization, max 1,000 iterations; architecture scales from shallow single-layer to two-layer configurations with dataset size.

### Quantum models (Qiskit)

- **QSVM**: FidelityQuantumKernel with a 2-repetition ZZFeatureMap; training capped at 1,000 samples due to O(N²) kernel matrix scaling.
- **VQC**: selects among four feature-map/ansatz configurations (ZFeatureMap or ZZFeatureMap with RealAmplitudes); SPSA optimizer, 100 iterations; training capped at 500 samples. Fresh circuit objects are instantiated for every training run.

Both quantum models are executed on the Qiskit AerSimulator in statevector mode with GPU acceleration via cuStateVec.

---

## Environment Setup

```bash
conda create -n potency_prediction_research python=3.10
conda activate potency_prediction_research
pip install -r requirements.txt
```

CUDA 12.1 and the `cuStateVec` library are required for GPU-accelerated statevector simulation. The `submit_job.sh` script configures the necessary `LD_LIBRARY_PATH` overrides for the PACE ICE cluster at Georgia Tech; adjust the absolute paths in sections 3–4 of that script for other HPC environments.

---

## Running the Pipeline

### Single target–threshold pair (local or interactive)

```bash
python main.py <TARGET_NAME> <THRESHOLD>
```

Example:

```bash
python main.py BACE1 7.49
```

### Full benchmark via SLURM array job

```bash
sbatch submit_job.sh
```

This submits 52 array tasks (indices 0–51), one per target–threshold pair as defined in `submit_job.sh`.

---

## Output

For each model, target, and threshold, a `metrics.json` file is written to:

```
research_results/<target>/<threshold>/<model>/metrics.json
```

where `<model>` is one of: `RF`, `GBC`, `NN`, `QSVM`, `VQC`.

Each JSON contains: `roc_auc`, `pr_auc`, `accuracy`, `f1`, `kappa`, `tp`, `fp`, `tn`, `fn`, `runtime_sec`, `mem_mb`, `cpu_pct`, `best_params`, `eval_protocol`, `n_train`, `n_val`, `n_test`, `n_test_actives`, `n_test_inactives`, `tier`.

---

## Computational Resources

All experiments were executed on the Georgia Tech PACE ICE cluster on a single H100/H200 GPU node (64 CPU cores). Total storage for all results: 3.39 TB. Mean runtimes per evaluation: NN 19 s, RF 219 s, GBC 1,776 s, VQC 3,682 s, QSVM 10,294 s.

---

## Acknowledgments

Thank you to the American Chemical Society for first-place recognition of this research at the 2025 Georgia Science and Engineering Fair for outstanding achievement in chemistry.

Computational resources were provided by the Partnership for an Advanced Computing Environment (PACE) at the Georgia Institute of Technology. The authors acknowledge the use of the H100/H200 GPU nodes within the Instructional Cluster Environment.