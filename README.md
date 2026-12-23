# SVM (Multi-class Classification): Linear vs RBF Kernel, with 5 Optimizers

Predicting the **price range of a mobile phone** (4 classes) with a **multi-class SVM**, using two kernels:
**linear** and **RBF**. Each one is trained with five optimizers. The kernels, the SVM, the optimizers and the metrics
are implemented **from scratch with NumPy**.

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
│   ├── linear_1_svm_gradient_descent.ipynb   # Linear kernel + Batch GD
│   ├── linear_2_svm_sgd.ipynb                # Linear kernel + SGD
│   ├── linear_3_svm_mini_batch_gd.ipynb      # Linear kernel + Mini-Batch GD
│   ├── linear_4_svm_rmsprop.ipynb            # Linear kernel + RMSProp
│   ├── linear_5_svm_adam.ipynb               # Linear kernel + Adam
│   ├── rbf_1_svm_gradient_descent.ipynb      # RBF kernel + Batch GD (+ choosing gamma)
│   ├── rbf_2_svm_sgd.ipynb                   # RBF kernel + SGD
│   ├── rbf_3_svm_mini_batch_gd.ipynb         # RBF kernel + Mini-Batch GD
│   ├── rbf_4_svm_rmsprop.ipynb               # RBF kernel + RMSProp
│   └── rbf_5_svm_adam.ipynb                  # RBF kernel + Adam
├── images/
│   ├── loss_linear.png
│   └── loss_rbf.png
├── requirements.txt
└── README.md
```

## Method
1. **Split:** 60% train (1200), 20% validation (400), 20% test (400)
2. **Preprocessing:** standardization (fit on train only), one-hot labels, bias column
3. **Kernels**
   - **Linear:** the SVM works on the 20 original features (`K(x, z) = xᵀz`)
   - **RBF:** `K(xi, xj) = exp(−gamma · ||xi − xj||²)`, which is the slides' form `exp(−||xi − xj||² / 2σ²)` with `gamma = 1 / (2σ²)`.
     Every phone is compared with the 1200 train phones, so it gets 1200 kernel features (its similarity to each train phone).
     The learned weights (one per train phone) play the role of the αᵢ in the slides
4. **Choosing gamma (RBF):** 0.01, 0.02, 0.05 and 0.1 were tried; **gamma = 0.01** (σ ≈ 7.07) gave the best validation accuracy
5. **Model:** multi-class SVM, one score per class, prediction = class with the highest score
6. **Loss:** multi-class hinge loss `max(0, score_wrong − score_right + 1)` (the penalty for misclassified points) + L2 regularization (λ = 0.001, keeps the margin large)
7. **Training:** Batch GD, SGD, Mini-Batch GD, RMSProp and Adam. Train and validation loss are tracked every epoch
8. **Metrics (test set):** Accuracy, macro Precision, Recall and F1, confusion matrix

## Results: Linear kernel

| Optimizer | Train Acc. | Validation Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Batch GD | 0.968 | 0.945 | 0.955 | 0.955 | 0.956 | 0.955 |
| SGD | 0.945 | 0.932 | 0.932 | 0.934 | 0.934 | 0.933 |
| Mini-Batch GD | 0.958 | 0.945 | 0.950 | 0.950 | 0.951 | 0.951 |
| RMSProp | 0.958 | 0.938 | 0.953 | 0.953 | 0.954 | 0.953 |
| Adam | 0.959 | 0.930 | 0.950 | 0.950 | 0.951 | 0.950 |

![Linear SVM loss](images/loss_linear.png)

## Results: RBF kernel

**Choosing gamma (validation):**

| gamma | σ | Train Acc. | Validation Acc. |
|---|---|---|---|
| **0.01** | 7.07 | 0.958 | **0.920** |
| 0.02 | 5.00 | 0.958 | 0.903 |
| 0.05 | 3.16 | 0.988 | 0.840 |
| 0.1 | 2.24 | 1.000 | 0.770 |

A bigger gamma (smaller σ) makes the boundary more complex: train accuracy goes up to 100% but validation accuracy drops (overfitting).

| Optimizer | Train Acc. | Validation Acc. | Test Acc. | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| Batch GD | 0.958 | 0.920 | 0.933 | 0.934 | 0.935 | 0.932 |
| SGD | 0.933 | 0.913 | 0.893 | 0.894 | 0.895 | 0.892 |
| Mini-Batch GD | 0.930 | 0.918 | 0.910 | 0.910 | 0.911 | 0.911 |
| RMSProp | 0.944 | 0.895 | 0.930 | 0.932 | 0.932 | 0.930 |
| Adam | 0.934 | 0.898 | 0.915 | 0.918 | 0.918 | 0.915 |

![RBF SVM loss](images/loss_rbf.png)

## Linear vs RBF

| Optimizer | Linear Test Acc. | RBF Test Acc. |
|---|---|---|
| Batch GD | **0.955** | 0.933 |
| SGD | **0.932** | 0.893 |
| Mini-Batch GD | **0.950** | 0.910 |
| RMSProp | **0.953** | 0.930 |
| Adam | **0.950** | 0.915 |

**The linear kernel is better on this dataset, with every optimizer.** Why:

1. **The data is almost linear.** The price range depends mostly on RAM (correlation 0.92 with the price range), and more RAM means a higher price. A straight boundary already separates the classes well, so the extra flexibility of the RBF kernel is not needed.
2. **RBF has many more parameters.** The linear SVM learns 21 × 4 = 84 weights. The RBF SVM learns 1201 × 4 = 4804 weights from only 1200 train phones, so it is easier to overfit. This is visible in the gamma table: a bigger gamma gives 100% train accuracy but much lower validation accuracy.
3. **RBF is harder to optimize.** The 1200 kernel features are very correlated with each other, so the optimizers need smaller learning rates and the training is noisier (especially SGD).

**When is RBF better?** When the classes cannot be separated by a straight line, for example one class inside a circle and the other class around it. Then the kernel trick maps the data to a higher dimensional space where it becomes linearly separable.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```
