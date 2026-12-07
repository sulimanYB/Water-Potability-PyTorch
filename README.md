# Water Potability Prediction using PyTorch

This project investigates water potability classification using
fully connected neural networks implemented in PyTorch. It compares
the effects of batch normalisation, dropout and weight decay on
model performance and generalisation.

## Dataset

The [Water Quality and Potability dataset](https://www.kaggle.com/datasets/uom190346a/water-quality-and-potability)
contains 3,276 observations and nine physicochemical measurements:

- pH
- Hardness
- Solids
- Chloramines
- Sulfate
- Conductivity
- Organic carbon
- Trihalomethanes
- Turbidity

The target variable, `Potability`, is binary:

- `0`: Non-potable
- `1`: Potable

![Target Distribution](images/target_distribution.png)

### Exploratory Data Analysis

The exploratory analysis examines missing values, class imbalance,
feature distributions and correlations.

![Feature Distributions](images/feature_distributions.png)

![Correlation Matrix](images/correlation_matrix.png)

Individual features show weak linear correlations with potability,
and their distributions overlap considerably between the two classes.

### Data Preparation

The dataset is divided using a stratified 70/15/15 split.

| Dataset | Samples |
|---|---:|
| Training | 2,293 |
| Validation | 491 |
| Test | 492 |
| Total | 3,276 |

Missing values are handled using median imputation, followed by
feature standardisation. Both transformations are fitted on the
training set only to prevent data leakage.

A custom PyTorch Dataset and DataLoaders are used to prepare
mini-batches for training and evaluation.

## Neural Network Architectures

Four model configurations are compared:

| Model | Configuration |
|---|---|
| Baseline DNN | 9 → 64 → 32 → 1, ReLU |
| BatchNorm DNN | Baseline with batch normalisation |
| BatchNorm + Dropout | Batch normalisation and dropout (p = 0.2) |
| Weight Decay | Baseline with weight decay of 0.001 |

All models use the same training configuration:

- Loss function: BCEWithLogitsLoss
- Optimiser: Adam
- Learning rate: 0.001
- Batch size: 32
- Maximum epochs: 50
- Early stopping patience: 7
- Random seed: 42

The model weights corresponding to the lowest validation loss
are restored after training.

## Validation Results

A majority-class dummy classifier is included as a benchmark.

| Model | Accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|
| Dummy classifier | 0.6110 | 0.3793 | — |
| Baseline DNN | 0.6802 | 0.6225 | 0.6714 |
| BatchNorm DNN | 0.6680 | 0.6004 | 0.6748 |
| BatchNorm + Dropout | 0.6599 | 0.5970 | 0.6666 |
| Weight Decay | 0.6721 | 0.6114 | 0.6710 |

![Model Comparison](images/model_comparison.png)

![Validation Loss Comparison](images/validation_loss_comparison.png)

The baseline DNN achieved the highest validation Macro F1 and
accuracy. Batch normalisation, dropout and weight decay did not
improve classification performance under the configurations tested.

### Decision Threshold

Classification thresholds were compared using validation data.

| Threshold | Macro F1 | False Positives |
|---|---:|---:|
| 0.45 | 0.6368 | 64 |
| 0.50 | 0.6225 | 37 |
| 0.60 | 0.5468 | 17 |
| 0.70 | 0.4929 | 4 |

Although a threshold of 0.45 achieved the highest Macro F1,
it increased the number of non-potable samples incorrectly
classified as potable.

The default threshold of 0.50 was retained for final evaluation.

## Test Results

The selected baseline DNN was evaluated on 492 held-out samples.

| Metric | Result |
|---|---:|
| Accuracy | 68.90% |
| Precision (potable) | 0.66 |
| Recall (potable) | 0.42 |
| F1 (potable) | 0.51 |
| Macro F1 | 0.64 |
| ROC-AUC | 0.6943 |

### Confusion Matrix

| Actual / Predicted | Non-potable | Potable |
|---|---:|---:|
| Non-potable | 259 | 41 |
| Potable | 112 | 80 |

![ROC Curve](images/roc_curve.png)

The model shows moderate predictive discrimination. However,
41 non-potable samples were incorrectly classified as potable.

## Project Structure

```text
Water-Potability-PyTorch/
├── data/
│   └── water_potability.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_model_comparison.ipynb
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   └── evaluate.py
├── models/
│   ├── final_model.pt
│   ├── preprocessing.joblib
│   └── final_test_metrics.json
├── images/
├── .gitignore
├── requirements.txt
└── README.md
```

## Running the Project

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Open and execute the notebooks in the following order:

1. `01_data_exploration.ipynb`
2. `02_model_comparison.ipynb`

The second notebook trains and evaluates the models, generates
the comparison plots and saves the selected model and fitted
preprocessing objects.

## Limitations

The dataset is relatively small, and the experiments are based
on a single random seed. Repeated experiments and comparisons
with classical machine learning models would provide a more
comprehensive assessment.

This project is intended for experimental machine learning
purposes only. The model must not be used to determine whether
water is safe for human consumption.