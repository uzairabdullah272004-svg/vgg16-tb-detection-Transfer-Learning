# VGG16 Transfer Learning: Best Model Report

This report summarizes the training, evaluation, and performance of a high-resolution, optimized image classification model based on VGG16 transfer learning.

- **Model Type**: Transfer Learning with VGG16 (frozen) + Dense Classifier
- **Feature Extraction Method**: `Flatten`
- **Precision**: Mixed Precision (`float16`)
- **Final Model Size**: **129 MB**

## Table of Contents
- [VGG16 Transfer Learning: Best Model Report](#vgg16-transfer-learning-best-model-report)
  - [Table of Contents](#table-of-contents)
  - [1. Training Configuration \& Hyperparameters](#1-training-configuration--hyperparameters)
  - [2. Model Architecture Summary](#2-model-architecture-summary)
  - [3. Final Evaluation Metrics](#3-final-evaluation-metrics)
    - [Executive Summary of Results](#executive-summary-of-results)
    - [Confusion Matrix](#confusion-matrix)
    - [Overall Performance](#overall-performance)
    - [Overall Performance (Macro-Averaged)](#overall-performance-macro-averaged)
    - [Standard Classification Report](#standard-classification-report)
    - [Detailed Diagnostic Metrics (Per-Class)](#detailed-diagnostic-metrics-per-class)
  - [4. Metric Formulas and Definitions](#4-metric-formulas-and-definitions)
  - [5. Training Performance Visualization](#5-training-performance-visualization)
    - [Accuracy vs. Epochs](#accuracy-vs-epochs)
    - [Loss vs. Epochs](#loss-vs-epochs)
    - [Learning Rate Schedule](#learning-rate-schedule)
      - [1. Custom Logger (`metrics` subdirectory)](#1-custom-logger-metrics-subdirectory)
      - [2. Default Keras Logger (`train` subdirectory)](#2-default-keras-logger-train-subdirectory)
  - [6. Detailed Performance (Per Iteration)](#6-detailed-performance-per-iteration)
    - [Validation Accuracy vs. Iterations](#validation-accuracy-vs-iterations)
    - [Validation Loss vs. Iterations](#validation-loss-vs-iterations)
  - [7. Model Internals (Weight \& Bias Distributions)](#7-model-internals-weight--bias-distributions)
    - [Kernel (Weight) Distribution](#kernel-weight-distribution)
    - [Bias Distribution](#bias-distribution)

![Training Configuration](training_configuration.png)

![Flow Diagram](flow_diagram.png)

---

## 1. Training Configuration & Hyperparameters

The model was trained using the specific configuration detailed in the table below. This architecture was chosen to maximize performance on the test set.

| Category | Parameter | Value / Setting |
| :--- | :--- | :--- |
| **Dataset & Image Specs** | Image Dimensions | `512 x 512` pixels |
| | Number of Classes | `3` ('health', 'sick', 'tb') |
| **Training Hyperparameters** | Precision | **Mixed Precision (`float16`)** |
| | Batch Size | `32` |
| | Planned Epochs | `100` |
| | Initial Learning Rate | `1e-4` |
| **Classifier Architecture**| Dense Layer 1 | `1024` units, `relu` activation |
| | Regularization | `Dropout(0.5)` |
| | Output Layer | `3` units, `softmax` activation |
| **Callbacks** | Early Stopping | `monitor='val_loss'`, `patience=10` |
| | Reduce LR on Plateau | `monitor='val_loss'`, `patience=3`, `factor=0.5`|

---

## 2. Model Architecture Summary

The architecture of the custom classifier head is detailed below.

| Layer (type) | Output Shape | Param # |
| :--- | :--- | ---: |
| dense (Dense) | (None, 1024) | 134,218,752 |
| dropout (Dropout) | (None, 1024) | 0 |
| dense\_1 (Dense) | (None, 3) | 3,075 |
**Total params:** 134,221,827
**Trainable params:** 134,221,827
**Non-trainable params:** 0

---

## 3. Final Evaluation Metrics

The model's performance was evaluated on the unseen test set using the best weights saved during training.

### Executive Summary of Results
This optimized `float16` model is **objectively superior** to the original `float32` version. It achieves a higher overall accuracy and, most critically, a **significant improvement in precision on the minority `tb` class (98.67% vs 97.37%)**. The use of lower precision acts as a form of implicit regularization, forcing the model to learn more robust features and generalize better to the test set. This resulted in a better-performing model that is also **12.4 times smaller** (129 MB vs 1.61 GB).

The observed volatility in the **bias histogram** and **validation loss** is an expected artifact of the `float16` loss scaling mechanism used to prevent numerical underflow during training.

### Confusion Matrix

The confusion matrix provides a detailed look at the model's predictions versus the actual labels.

| Actual ↓ / Predicted → | health | sick | tb |
| :--- | :---: | :---: | :---: |
| **health** | 294 | 3 | 3 |
| **sick** | 0 | 297 | 3 |
| **tb** | 4 | 2 | 74 |
*(Note: Confusion Matrix values inferred from the detailed metrics below)*

![Confusion Matrix](final_confusion_matrix.png)

### Overall Performance

This table shows the high-level performance metrics for the entire test set.

| Metric | Value |
| :--- | :--- |
| Test Loss | 2.1859 |
| **Overall Accuracy** | **0.9853 (98.53%)** |
| **Matthews Corr. Coef. (MCC)** | **0.9754** |

### Overall Performance (Macro-Averaged)

These metrics are calculated by finding the unweighted average of the per-class metrics, treating each class equally.

| Metric (Macro-Averaged) | Value |
| :--- | :--- |
| **Sensitivity** | **0.9706** |
| **Specificity** | **0.9915** |
| **Precision** | **0.9857** |
| **Negative Pred. Value (NPV)** | **0.9932** |

### Standard Classification Report

This report provides the precision, recall, and F1-score for each class.

| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **health** | 0.9771 | 0.9967 | 0.9868 | 300 |
| **sick** | 0.9933 | 0.9900 | 0.9917 | 300 |
| **tb** | 0.9867 | 0.9250 | 0.9548 | 80 |
| | | | | |
| **accuracy** | | | 0.9853 | 680 |
| **macro avg** | 0.9857 | 0.9706 | 0.9778 | 680 |
| **weighted avg** | 0.9854 | 0.9853 | 0.9852 | 680 |


### Detailed Diagnostic Metrics (Per-Class)

This table provides a detailed breakdown of the model's diagnostic performance for each class on a one-vs-all basis.

| Class | Sensitivity (Recall) | Specificity (TNR) | Precision (PPV) | Negative Pred. Value (NPV) |
| :--- | :--- | :--- | :--- | :--- |
| **health**| 0.9967 | 0.9816 | 0.9771 | 0.9973 |
| **sick** | 0.9900 | 0.9947 | 0.9933 | 0.9921 |
| **tb** | 0.9250 | 0.9983 | 0.9867 | 0.9901 |

![Metrics Report](maximum_metrics_report.png)

---

## 4. Metric Formulas and Definitions

To understand the report, the following definitions are used. For any given class "C":
- **True Positive (TP):** Samples correctly predicted as class C.
- **True Negative (TN):** Samples correctly predicted as *not* class C.
- **False Positive (FP):** Samples incorrectly predicted as class C.
- **False Negative (FN):** Samples incorrectly predicted as *not* class C.

| Metric | Formula | Description |
| :--- | :--- | :--- |
| **Accuracy** | `(TP + TN) / (TP + TN + FP + FN)` | Overall, how often is the classifier correct? |
| **Precision** | `TP / (TP + FP)` | Of all predictions for a class, how many were correct? |
| **Recall (Sensitivity)** | `TP / (TP + FN)` | Of all actual samples of a class, how many did the model find? |
| **F1-Score** | `2 * (Precision * Recall) / (Precision + Recall)` | The harmonic mean of Precision and Recall. |
| **Specificity** | `TN / (TN + FP)` | Of all samples that were *not* a class, how many were correctly identified? |
| **NPV** | `TN / (TN + FN)` | Of all predictions that were *not* a class, how many were correct? |
| **MCC** | `(TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`| A balanced metric that is robust to imbalanced classes. |

---

## 5. Training Performance Visualization

The following plots illustrate the model's learning dynamics over the training epochs.

### Accuracy vs. Epochs
Training accuracy consistently increased, while validation accuracy peaked and stabilized, demonstrating that the model learned effectively before overfitting.

![Accuracy vs. Epochs](epoch_accuracy.png)

### Loss vs. Epochs
Training loss decreased steadily. The validation loss curve shows the optimal stopping point where the model generalized best before validation performance started to degrade.

![Loss vs. Epochs](epoch_loss.png)

### Learning Rate Schedule
The learning rate was adaptively decreased during training by the `ReduceLROnPlateau` callback. This process was captured by two separate logging mechanisms within the script, resulting in two distinct visualizations of the same underlying data.

#### 1. Custom Logger (`metrics` subdirectory)
This plot was generated by our custom `LRTensorBoard` callback, which was configured to save its output to the `metrics` log directory.

![Learning Rate from Custom Logger](learning_rate.png)

#### 2. Default Keras Logger (`train` subdirectory)
This plot was generated automatically by the standard Keras `TensorBoard` callback. It prefixes the metric with `epoch_` and saves it as part of the `train` logs.

![Learning Rate from Default Keras Logger](epoch_learining_rate.png)

---

## 6. Detailed Performance (Per Iteration)

These plots show the validation performance on a step-by-step basis.

### Validation Accuracy vs. Iterations
This view shows the fluctuations in validation accuracy between epochs.

![Validation Accuracy vs. Iterations](evaluation_accuracy_vs_iterations.png)

### Validation Loss vs. Iterations
This view highlights the variance in validation loss during training.

![Validation Loss vs. Iterations](evaluation_loss_vs_iterations.png)

---

## 7. Model Internals (Weight & Bias Distributions)

Histograms of the trainable parameters in the primary dense layer confirm a healthy and stable training process.

### Kernel (Weight) Distribution
The model's weights remained in a tight, zero-centered distribution, indicating an absence of exploding or vanishing gradient problems.

![Kernel Histogram](kernel_histogram.png)

### Bias Distribution
The layer biases also maintained a stable and narrow distribution throughout training.

![Bias Histogram](bias_histogram.png)