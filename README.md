# Kernel SVM (RBF, Multi-class Classification) with 5 Optimizers

Predicting the **price range of a mobile phone** (4 classes) with a **multi-class SVM using an RBF kernel**,
trained with five optimizers. The kernel, the SVM, the optimizers and the metrics are implemented **from scratch with NumPy**.

## Dataset
[Mobile Price Classification](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) from Kaggle (`train.csv`).

| Property | Value |
|---|---|
| Samples | 2000 phones |
| Features | 20 (battery_power, ram, px_height, px_width, int_memory, ...) |
| Target | `price_range`: 0 = low, 1 = medium, 2 = high, 3 = very high |
| Classes | 500 phones in each class (balanced) |

## Repository structure
```
├── data/
│   └── train.csv
├── notebooks/
│   ├── 1_svm_gradient_descent.ipynb   # Batch Gradient Descent (+ choosing gamma)
│   ├── 2_svm_sgd.ipynb                # Stochastic Gradient Descent
│   ├── 3_svm_mini_batch_gd.ipynb      # Mini-Batch Gradient Descent
│   ├── 4_svm_rmsprop.ipynb            # RMSProp
│   └── 5_svm_adam.ipynb               # Adam
├── images/
│   └── loss_comparison.png
├── requirements.txt
└── README.md
```

## Method
1. **Split:** 60% train (1200), 20% validation (400), 20% test (400)
2. **Preprocessing:** standardization (fit on train only), one-hot labels
3. **RBF kernel:** `K(a, b) = exp(−gamma · ||a − b||²)`. Every phone is compared with the 1200 train phones, so it gets 1200 kernel features (its similarity to each train phone). The kernel columns are standardized and a bias column is added
4. **Choosing gamma:** 0.01, 0.02, 0.05 and 0.1 were tried; **gamma = 0.01** gave the best validation accuracy (bigger gamma overfits)
5. **Model:** multi-class SVM on the kernel features, one score per class, prediction = class with the highest score
6. **Loss:** multi-class hinge loss `max(0, score_wrong − score_right + 1)` + L2 regularization (λ = 0.001)
7. **Training:** Batch GD, SGD, Mini-Batch GD, RMSProp and Adam. Train and validation loss are tracked every epoch
8. **Metrics (test set):** Accuracy, macro Precision, Recall and F1, confusion matrix

## Choosing gamma (validation)

| gamma | Train Acc. | Validation Acc. |
|---|---|---|
| **0.01** | 0.958 | **0.920** |
| 0.02 | 0.958 | 0.903 |
| 0.05 | 0.988 | 0.840 |
| 0.1 | 1.000 | 0.763 |

A bigger gamma makes the boundary more complex: train accuracy goes up to 100% but validation accuracy drops (overfitting).

## Results

| Optimizer | Train Acc. | Validation Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Batch GD | 0.958 | 0.920 | 0.933 | 0.934 | 0.935 | 0.932 |
| SGD | 0.933 | 0.913 | 0.893 | 0.894 | 0.895 | 0.892 |
| Mini-Batch GD | 0.930 | 0.918 | 0.910 | 0.910 | 0.911 | 0.911 |
| RMSProp | 0.944 | 0.895 | 0.930 | 0.932 | 0.932 | 0.930 |
| Adam | 0.934 | 0.898 | 0.915 | 0.918 | 0.918 | 0.915 |

![Train and validation hinge loss of the five optimizers](images/loss_comparison.png)

- All five optimizers reach 89–93% test accuracy.
- The validation loss stays close to the train loss, so there is no strong overfitting with gamma = 0.01.
- SGD and Mini-Batch are the noisiest because every update uses only part of the data.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
