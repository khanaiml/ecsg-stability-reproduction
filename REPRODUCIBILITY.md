# Reproducibility

This document records the data, split protocol, environments, model artifacts, and evaluation choices used for the ECSG Materials Project reproduction.

## Reproduction target

Original paper:

**Zou, H. et al.** *Predicting thermodynamic stability of inorganic compounds using ensemble machine learning based on electron configuration.* Nature Communications 16, 203 (2025).

DOI: https://doi.org/10.1038/s41467-024-55525-y

Official implementation:

https://github.com/Haozou-csu/ECSG

The reproduction targets the **Materials Project stability-classification experiment**.

## What was reproduced independently

The following parts were reproduced independently:

- loading and validating `MP_all.csv`
- reproducing the released 90/10 train/test split
- verifying zero composition overlap between train and test
- generating the 132-dimensional Magpie representation
- training a default `XGBClassifier()` Magpie baseline
- calculating classification and ranking metrics
- generating report-ready figures and tables

## What used released checkpoints

The following components were evaluated using pretrained checkpoints released by the ECSG authors:

- ECCNN, five fold checkpoints
- Roost, five fold checkpoints
- Magpie, five fold checkpoints
- ECSG linear meta-model

The reported ECSG reproduction result therefore represents a **released-checkpoint reproduction**, not a complete five-fold retraining from random initialization.

A full retraining path is included in the notebook but disabled by default because the original project recommends substantially larger computational resources than a standard Kaggle T4 session.

## Dataset

Source file:

```text
ECSG/data/datasets/MP_all.csv
```

Shape:

```text
85,014 rows × 3 columns
```

Columns:

```text
materials-id
composition
target
```

Data checks:

```text
Unique material IDs: 85,014
Unique compositions: 85,014
Missing values: 0
Duplicate material IDs: 0
Duplicate compositions: 0
```

Class distribution:

```text
Unstable / False: 51,016 (60.01%)
Stable / True:   33,998 (39.99%)
```

Dataset SHA256:

```text
605aceb02ad77068bf06214e757fafd701bcac6b400d484b80a1edeeb99f806e
```

## Train/test split

The split follows the released ECSG training code:

```python
train_df, test_df = train_test_split(
    df,
    test_size=0.10,
    random_state=123
)
```

No stratification is applied because the goal is to follow the released implementation.

Resulting sizes:

```text
Training samples: 76,512
Test samples:      8,502
```

Training labels:

```text
Unstable: 45,938
Stable:   30,574
```

Test labels:

```text
Unstable: 5,078
Stable:   3,424
```

Composition overlap between train and test:

```text
0
```

## Primary Kaggle runtime

The independent Magpie experiment was executed with:

```text
Python:       3.12.13
Platform:     Linux
CPU cores:    4
GPU:          Tesla T4
GPU memory:   14.56 GB
PyTorch:      2.10.0+cu128
CUDA:         available

NumPy:        2.0.2
Pandas:       2.3.3
scikit-learn: 1.6.1
XGBoost:      3.2.0
Matminer:     0.10.1
Pymatgen:     2026.5.4
```

## Author-compatible checkpoint environment

The notebook creates an isolated Python environment for the released neural-network checkpoints.

Observed environment:

```text
Python:       3.8.20
PyTorch:      1.13.0+cu116
CUDA:         available
NumPy:        1.24.3
Pandas:       1.5.3
scikit-learn: 1.3.2
XGBoost:      1.7.1
Matminer:     0.9.0
Pymatgen:     2023.8.10
torch-scatter: 2.0.9
```

The isolated environment is created inside the notebook so the main Kaggle kernel does not need to be downgraded.

## Released model artifacts

The Materials Project checkpoint set contains 21 required artifacts:

```text
5 × ECCNN checkpoints
5 × Magpie XGBoost models
5 × Roost best checkpoints
5 × Roost training checkpoints
1 × ECSG meta-model
```

The selected checkpoint files are approximately **6.3 GB** in total, dominated by the five ECCNN checkpoint files.

These model files are intentionally not committed to this repository.

## Evaluation metrics

The reproduction reports:

- Accuracy
- Precision
- Recall
- F1
- Negative Predictive Value (NPV)
- ROC-AUC
- AUPR
- Average Precision
- confusion-matrix counts

For binary predictions, the threshold is:

```text
probability > 0.5
```

## Independent Magpie result

The independent Magpie + XGBoost baseline produced:

```text
Accuracy:          0.770642
Precision:         0.733523
Recall:            0.676110
F1:                0.703647
NPV:               0.792555
Specificity:       0.834384
Standard FNR:      0.323890
ROC-AUC:           0.849775
AUPR:              0.778779
Average Precision: 0.778865

TN: 4,237
FP:   841
FN: 1,109
TP: 2,315
```

## Released-checkpoint results

```text
Model     Accuracy  Precision  Recall   F1      NPV     ROC-AUC  AUPR
ECCNN     0.7435    0.6827     0.6782   0.6804  0.7840  0.8151   0.7370
Roost     0.8019    0.7765     0.7135   0.7437  0.8168  0.8793   0.8180
Magpie    0.7790    0.7448     0.6863   0.7144  0.7991  0.8552   0.7894
ECSG      0.8083    0.7779     0.7334   0.7550  0.8269  0.8859   0.8305
```

## Paper vs. ECSG reproduction

```text
Metric       Paper     Reproduced    Delta
Accuracy     0.8070    0.8083        +0.0013
Precision    0.7780    0.7779        -0.0001
Recall       0.7280    0.7334        +0.0054
F1           0.7520    0.7550        +0.0030
NPV          0.8240    0.8269        +0.0029
ROC-AUC      0.8860    0.8859        -0.0001
AUPR         0.8340    0.8305        -0.0035
```

The central ensemble result is therefore closely reproduced.

## Base-model differences

The base-model checkpoints do not match the paper equally closely.

Observed ROC-AUC differences:

```text
ECCNN:  paper 0.8420 → reproduced 0.8151
Roost:  paper 0.8200 → reproduced 0.8793
Magpie: paper 0.7660 → reproduced 0.8552
ECSG:   paper 0.8860 → reproduced 0.8859
```

The independent Magpie experiment also produces ROC-AUC 0.8498, so the higher released Magpie result is not solely an artifact of loading the pretrained Magpie checkpoints.

These differences are documented rather than tuned away.

## ECSG stacker

Released meta-model coefficients:

```text
Magpie:  0.216592
Roost:   0.765156
ECCNN:   0.108135
Intercept: -0.027408
```

The coefficients are linear model parameters and are not normalized feature-importance values.

## Metric-definition note

The original ECSG evaluation script prints a quantity labeled:

```text
False Negative Rate (FNR)
```

using a calculation that does not correspond to the standard definition derived from the confusion matrix.

For this repository, standard FNR is:

```text
FN / (FN + TP)
```

The differently defined value printed by the original script is not used for paper-vs-reproduction comparison.

## Expected output artifacts

The notebook produces files such as:

```text
results/
├── released_checkpoint_metrics.csv
├── released_checkpoint_predictions.csv
├── ecsg_meta_model.json
├── experiment_summary.json
├── report_summary.json
├── figures/
│   ├── class_distribution.png
│   ├── roc_curves_all_models.png
│   ├── precision_recall_curves_all_models.png
│   ├── ecsg_confusion_matrix.png
│   ├── ecsg_meta_model_coefficients.png
│   └── paper_vs_reproduced_*.png
└── tables/
    ├── paper_vs_reproduction.csv
    └── reproduction_summary_for_report.csv
```

## Reproduction procedure

1. Use a Kaggle notebook with GPU enabled.
2. Run the reproduction notebook from top to bottom.
3. Allow Internet access for repository/package/model retrieval.
4. Verify the dataset SHA256.
5. Confirm the split sizes are 76,512 / 8,502.
6. Confirm train/test composition overlap is zero.
7. Generate or load the Magpie feature matrices.
8. Train the independent Magpie baseline.
9. Let the notebook create the isolated Python 3.8 checkpoint environment.
10. Retrieve the 21 required Materials Project model artifacts.
11. Evaluate the five ECCNN, Roost, and Magpie fold checkpoints.
12. Apply the released ECSG meta-model.
13. Compare the reproduced results with the paper.
14. Export the figures, tables, predictions, and JSON summaries.

## Known limitations

- Full five-fold retraining was not used for the reported ECSG result.
- Only the Materials Project experiment is reproduced.
- OQMD and JARVIS experiments are excluded.
- DFT validation and downstream materials-screening experiments are excluded.
- The standalone base-model results show larger paper/reproduction differences than the final ECSG ensemble.
- Google Drive availability may affect automated retrieval of pretrained checkpoints.
- The released ECCNN checkpoints require several gigabytes of temporary storage.

## Reproduction status

The reproduction is considered successful for its stated scope because the main Materials Project ECSG ROC-AUC is:

```text
Paper:       0.8860
Reproduced:  0.8859
Delta:      -0.0001
```
