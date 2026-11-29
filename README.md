# Linear SVM (Multi-class Classification) with 5 Optimizers

Predicting the **price range of a mobile phone** (4 classes) with a **linear multi-class SVM**,
trained with five optimizers. The SVM, the optimizers and the metrics are implemented **from scratch with NumPy**.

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
│   ├── 1_svm_gradient_descent.ipynb   # Batch Gradient Descent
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
2. **Preprocessing:** standardization (fit on train only), bias column, one-hot labels
3. **Model:** linear multi-class SVM (**no kernel**, i.e. linear kernel), one score per class, prediction = class with the highest score
4. **Loss:** multi-class hinge loss `max(0, score_wrong − score_right + 1)` + L2 regularization (λ = 0.001)
5. **Training:** Batch GD, SGD, Mini-Batch GD, RMSProp and Adam. Train and validation loss are tracked every epoch
6. **Metrics (test set):** Accuracy, macro Precision, Recall and F1, confusion matrix

## Why a linear SVM (no kernel)?
- The five optimizers train the weights `W` directly with the gradient of the hinge loss. A kernel SVM has no direct `W`; it is solved in a different way (the dual problem), so it does not fit this approach.
- The data is close to linear (the price range depends mostly on RAM), so a straight decision boundary is enough.

## Results

| Optimizer | Train Acc. | Validation Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Batch GD | 0.968 | 0.945 | 0.955 | 0.955 | 0.956 | 0.955 |
| SGD | 0.945 | 0.932 | 0.932 | 0.934 | 0.934 | 0.933 |
| Mini-Batch GD | 0.958 | 0.945 | 0.950 | 0.950 | 0.951 | 0.951 |
| RMSProp | 0.958 | 0.938 | 0.953 | 0.953 | 0.954 | 0.953 |
| Adam | 0.959 | 0.930 | 0.950 | 0.950 | 0.951 | 0.950 |

![Train and validation hinge loss of the five optimizers](images/loss_comparison.png)

- All five optimizers reach about 95% test accuracy.
- The validation loss stays close to the train loss, so there is no strong overfitting.
- SGD is the noisiest because every update uses one phone only.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
