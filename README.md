# ECSG Thermodynamic Stability Prediction: Reproduction

Independent reproduction of the Materials Project experiment from:

> **Zou, H. et al.** *Predicting thermodynamic stability of inorganic compounds using ensemble machine learning based on electron configuration.* Nature Communications 16, 203 (2025).  
> DOI: https://doi.org/10.1038/s41467-024-55525-y

This repository examines the central Materials Project result of the **Electron Configuration-based Stacking Generalization (ECSG)** framework for thermodynamic-stability prediction.

The reproduction has two parts:

1. **Independent Magpie baseline** using the released Materials Project dataset, exact train/test split, 132 Magpie descriptors, and XGBoost.
2. **Released-checkpoint evaluation** of Magpie, Roost, ECCNN, and the final ECSG ensemble on the same held-out Materials Project test set.

The main ECSG result is reproduced closely:

| Metric | Paper | Reproduced | Difference |
|---|---:|---:|---:|
| Accuracy | 0.8070 | **0.8083** | +0.0013 |
| Precision | 0.7780 | **0.7779** | -0.0001 |
| Recall | 0.7280 | **0.7334** | +0.0054 |
| F1 | 0.7520 | **0.7550** | +0.0030 |
| NPV | 0.8240 | **0.8269** | +0.0029 |
| ROC-AUC | 0.8860 | **0.8859** | -0.0001 |
| AUPR | 0.8340 | **0.8305** | -0.0035 |

## Reproduction scope

The project focuses on the **Materials Project** experiment rather than reproducing every dataset and downstream experiment in the original paper.

The workflow covers:

- Materials Project dataset validation
- exact 90/10 split used by the released ECSG code
- composition-level leakage check
- independent 132-dimensional Magpie feature generation
- independent Magpie + XGBoost baseline
- released ECCNN checkpoint evaluation
- released Roost checkpoint evaluation
- released Magpie checkpoint evaluation
- ECSG stacked-ensemble evaluation
- paper-vs-reproduction comparison
- ROC and precision-recall analysis
- ECSG confusion matrix
- ECSG meta-model coefficient analysis

Full five-fold retraining is provided as an optional notebook path but was **not used for the reported reproduction results**.

## Dataset

The released Materials Project dataset contains:

| Property | Value |
|---|---:|
| Total compounds | 85,014 |
| Training samples | 76,512 |
| Test samples | 8,502 |
| Unstable compounds | 51,016 |
| Stable compounds | 33,998 |
| Duplicate compositions | 0 |
| Train/test composition overlap | 0 |

The split follows the released implementation:

```python
train_test_split(
    data,
    test_size=0.10,
    random_state=123
)
```

Dataset SHA256:

```text
605aceb02ad77068bf06214e757fafd701bcac6b400d484b80a1edeeb99f806e
```

## Results

### Released-checkpoint evaluation

| Model | Accuracy | Precision | Recall | F1 | NPV | ROC-AUC | AUPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| ECCNN | 0.7435 | 0.6827 | 0.6782 | 0.6804 | 0.7840 | 0.8151 | 0.7370 |
| Roost | 0.8019 | 0.7765 | 0.7135 | 0.7437 | 0.8168 | 0.8793 | 0.8180 |
| Magpie | 0.7790 | 0.7448 | 0.6863 | 0.7144 | 0.7991 | 0.8552 | 0.7894 |
| **ECSG** | **0.8083** | **0.7779** | **0.7334** | **0.7550** | **0.8269** | **0.8859** | **0.8305** |

Among the released base-model checkpoints, **Roost is the strongest individual model by ROC-AUC (0.8793)**. The final ECSG ensemble improves ROC-AUC to **0.8859**.

### Independent Magpie baseline

The independently generated Magpie representation contains **132 composition descriptors**.

| Metric | Independent Magpie |
|---|---:|
| Accuracy | 0.7706 |
| Precision | 0.7335 |
| Recall | 0.6761 |
| F1 | 0.7036 |
| NPV | 0.7926 |
| Specificity | 0.8344 |
| ROC-AUC | 0.8498 |
| AUPR | 0.7788 |

This independent Magpie result is higher than the standalone Magpie result reported in the paper. The released Magpie checkpoint also performs above the reported standalone Magpie benchmark. This difference is retained as a reproduction discrepancy rather than tuning the model to force agreement.

## ECSG meta-model

The released linear stacking model produced the following coefficients:

| Base model | Coefficient |
|---|---:|
| Magpie | 0.2166 |
| Roost | 0.7652 |
| ECCNN | 0.1081 |
| Intercept | -0.0274 |

Roost receives the largest coefficient in the released stacker. These values are model coefficients and should not be interpreted as normalized feature-importance scores.

## Repository structure

```text
ecsg-stability-reproduction/
│
├── README.md
├── REPRODUCIBILITY.md
├── requirements.txt
├── CITATION.cff
├── LICENSE
├── .gitignore
│
├── ecsg_thermodynamic_stability_reproduction.ipynb
│
├── report/
│   ├── ecsg_reproduction_report.pdf
│
├── data/
│   ├── mp_train_seed123.csv
│   ├── mp_test_seed123.csv
│   └── features/
│       ├── magpie_train_seed123.npz
│       └── magpie_test_seed123.npz
│
├── models/
│   └── magpie_xgboost_modern.json
│
└── results/
    ├── figures/
    │   ├── class_distribution.png
    │   ├── roc_curves_all_models.png
    │   ├── precision_recall_curves_all_models.png
    │   ├── ecsg_confusion_matrix.png
    │   ├── ecsg_meta_model_coefficients.png
    │   └── paper_vs_reproduced_*.png
    │
    ├── tables/
    │   ├── paper_vs_reproduction.csv
    │   └── reproduction_summary_for_report.csv
    │
    ├── ecsg_meta_model.json
    ├── experiment_summary.json
    ├── report_summary.json
    ├── magpie_independent_predictions.csv
    ├── released_checkpoint_metrics.csv
    └── released_checkpoint_predictions.csv
```

The `report/` PDF can be added after the final notebook figures and tables are exported.

## Running the notebook

The reproduction was developed and executed on **Kaggle** with a Tesla T4 GPU.

Recommended workflow:

1. Open the notebook in Kaggle.
2. Enable GPU acceleration.
3. Enable Internet access.
4. Run the notebook from top to bottom.
5. The notebook clones the official ECSG repository.
6. It generates the independent Magpie baseline.
7. It creates an isolated author-compatible Python environment for released checkpoint evaluation.
8. It downloads only the required Materials Project checkpoints.
9. It evaluates ECCNN, Roost, Magpie, and ECSG on the fixed test set.
10. It exports tables, predictions, figures, and JSON summaries.

The pretrained Materials Project checkpoints are **not included in this repository** because they are approximately 6.3 GB in total. The notebook retrieves the required checkpoints from the model files released by the original authors.

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for the exact environments, dataset fingerprint, split protocol, and known reproduction differences.

## Key figures

The notebook generates report-ready figures including:

- Materials Project class distribution
- ROC curves for ECCNN, Roost, Magpie, and ECSG
- precision-recall curves for all models
- paper-vs-reproduced metric comparisons
- ECSG confusion matrix
- ECSG meta-model coefficients

For a short reproduction report, the most useful figures are the **ROC comparison**, **paper-vs-reproduced comparison**, and **ECSG confusion matrix**.

## Reproduction conclusion

The central Materials Project ECSG result is successfully reproduced using the authors' released checkpoints and fixed evaluation split.

The reproduced **ROC-AUC of 0.8859** is effectively identical to the paper's **0.8860**, while the reproduced **F1 of 0.7550** is close to the reported **0.7520**.

Standalone base-model results show larger differences from the paper. ECCNN is slightly lower, while Roost and Magpie are higher under the released-checkpoint evaluation. Despite these differences, the final stacked ensemble remains very close to the published ECSG result.

## Limitations

- The reported results use the authors' released ECCNN, Roost, Magpie, and ECSG checkpoints rather than retraining all five folds from scratch.
- The reproduction is limited to the Materials Project experiment.
- OQMD, JARVIS, downstream DFT validation, and other supplementary experiments are outside the scope of this repository.
- The independently reproduced Magpie result does not match the paper's standalone Magpie benchmark exactly.
- The original evaluation code prints a quantity labeled `FNR` using a non-standard calculation. Standard false-negative rate is treated as `FN / (FN + TP)` in this reproduction.

## Original resources

- Paper: https://doi.org/10.1038/s41467-024-55525-y
- Official ECSG repository: https://github.com/Haozou-csu/ECSG

## Citation

If you use this reproduction repository, please cite it using the metadata in [`CITATION.cff`](CITATION.cff).

The original ECSG paper should also be cited whenever its model, data, or released checkpoints are used.
