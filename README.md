# VGG16 Transfer Learning for TB Detection

A high-performance medical image classification system using VGG16 transfer learning with mixed precision training (`float16`). This repository contains the final trained model for classifying tuberculosis in chest X-ray images, achieving **98.53% accuracy** with a compact **129 MB** model size.

## 📋 Table of Contents

- [VGG16 Transfer Learning for TB Detection](#vgg16-transfer-learning-for-tb-detection)
  - [📋 Table of Contents](#-table-of-contents)
  - [🔬 Overview](#-overview)
    - [Classification Classes](#classification-classes)
  - [👥 Project Team](#-project-team)
  - [✨ Key Features](#-key-features)
  - [📊 Model Performance](#-model-performance)
    - [Per-Class Performance](#per-class-performance)
  - [🚀 Setup \& Installation](#-setup--installation)
    - [Prerequisites](#prerequisites)
    - [1. Clone the Repository](#1-clone-the-repository)
    - [2. Unzip the Trained Model](#2-unzip-the-trained-model)
    - [3. Install Dependencies](#3-install-dependencies)
  - [💻 Usage: Classifying Images](#-usage-classifying-images)
  - [📁 Dataset Information](#-dataset-information)
  - [🏗️ Model Architecture](#️-model-architecture)
  - [⚙️ Training Configuration](#️-training-configuration)
  - [📂 Project Structure](#-project-structure)
  - [📈 Results \& Documentation](#-results--documentation)
    - [Inspecting Training Logs](#inspecting-training-logs)
  - [📄 License](#-license)
  - [🙏 Acknowledgments](#-acknowledgments)

## 🔬 Overview

This project provides a state-of-the-art model for detecting tuberculosis in chest X-rays. It uses a transfer learning approach with a VGG16 base and a custom classifier head. The model was optimized using mixed precision training (`float16`) to achieve superior performance while maintaining a highly efficient, compact size suitable for deployment.

### Classification Classes
- **Health**: Normal chest X-rays
- **Sick**: Abnormal chest X-rays (non-TB pathologies)
- **TB**: Tuberculosis positive chest X-rays

## 👥 Project Team

**Student Researchers:**
- Adil Shahzad (BSSE23010)
- Mukarram Raza (BSSE23029)
- Uzair Abdullah (BSSE23075)

**Supervisor:**
[Dr. Muhammad Asif](https://itu.edu.pk/faculty-itu/muhammad-asif/) - Information Technology University

## ✨ Key Features

- 🏥 **Specialized for Tuberculosis Detection**: A highly accurate model for a critical medical imaging task.
- 🎯 **High Accuracy**: **98.53%** test accuracy and a **97.54%** Matthews Correlation Coefficient.
- 📦 **Compact & Efficient**: Final model is only **129 MB**, making it 12.4x smaller than a standard float32 version.
- ⚡ **Mixed Precision**: Optimized with `float16` for faster inference and a smaller memory footprint.
- 🔄 **Proven Transfer Learning Pipeline**: Leverages powerful features from the pre-trained VGG16 architecture.
- 📊 **Comprehensive Documentation**: Includes a detailed report with performance metrics and architecture diagrams.
- 🎨 **Rich Visualizations**: Provides all training curves, weight distributions, and performance charts for full transparency.
- 📈 **TensorBoard Support**: Includes complete training logs for in-depth inspection and verification.

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **98.53%** |
| **Matthews Correlation Coefficient** | **97.54%** |
| **Model Size** | **129 MB** |
| **Precision (Macro-Avg)** | **98.57%** |
| **Recall (Macro-Avg)** | **97.06%** |
| **F1-Score (Macro-Avg)** | **97.78%** |

### Per-Class Performance
| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| **Health** | 97.71% | 99.67% | 98.68% | 300 |
| **Sick** | 99.33% | 99.00% | 99.17% | 300 |
| **TB** | 98.67% | 92.50% | 95.48% | 80 |

## 🚀 Setup & Installation

### Prerequisites
- Python 3.8+
- 8GB+ RAM

### 1. Clone the Repository
```bash
git clone https://github.com/BSSE23029/VGG16-Transfer-Learning.git
cd VGG16-Transfer-Learning
```

### 2. Unzip the Trained Model
The trained model is a multi-part archive due to its size. Follow the instructions for your operating system.

-   **On Windows**: Ensure all parts (`model.zip`, `model.z01`, etc.) are in the `model/` directory. Right-click the `model.zip` file and extract it using a tool like **7-Zip** or **WinRAR**.

-   **On macOS / Linux (Command-Line)**:
    1.  Install `p7zip` if you don't have it. With [Homebrew](https://brew.sh/):
        ```bash
        brew install p7zip
        ```
    2.  Run the extraction command from the project root directory:
        ```bash
        7z x model/model.zip -omodel/
        ```
    Alternatively, a graphical tool like **The Unarchiver** on macOS should also work.

After extraction, a `best_head_model_float16_129mb.keras` file will be created inside the `model/` directory.

### 3. Install Dependencies
It is highly recommended to use a virtual environment.
```bash
# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the required packages
pip install -r requirements.txt
```

## 💻 Usage: Classifying Images

The `classify_images.py` script allows you to run inference on new images.

```bash
# Place images in the input/ directory
python classify_images.py

# The script will print predictions to the console.
# Results will be organized in the output/ directory:
# output/health/, output/sick/, output/tb/
```

## 📁 Dataset Information

This model was trained on the publicly available **TBX11K dataset**. For details on the original dataset, please refer to its official sources. This repository does not contain the dataset itself.

## 🏗️ Model Architecture

-   **Base Model**: Pre-trained VGG16 with frozen convolutional layers.
-   **Input Size**: 512×512×3 pixels.
-   **Classifier Head**:
    -   `Flatten` layer to process features from the VGG16 base.
    -   `Dense` layer with 1024 neurons and `relu` activation.
    -   `Dropout` layer with a rate of 0.5 for regularization.
    -   `Dense` output layer with 3 neurons and `softmax` activation.

## ⚙️ Training Configuration

The provided model was trained with the following configuration for full reproducibility context:

| Parameter | Value |
|-----------|-------|
| **Precision** | Mixed Float16 |
| **Image Size** | 512×512 pixels |
| **Batch Size** | 32 |
| **Learning Rate** | 1e-4 (with `ReduceLROnPlateau`) |
| **Planned Epochs** | 100 (stopped at 23 by `EarlyStopping`) |
| **Optimizer** | Adam |
| **Loss Function** | Categorical Crossentropy |

## 📂 Project Structure

```
VGG16-Transfer-Learning/
├── 📁 artifacts/          # Stored training logs from TensorBoard
├── 📁 documentation/      # Detailed PDF version of the final report
├── 📁 input/              # Place images here for classification
├── 📁 model/              # Contains the final trained model
├── 📁 output/             # Classified images are saved here
├── 📁 reports/            # Markdown report and all performance charts
├── 📄 classify_images.py  # Script to run inference on images
├── 📄 requirements.txt    # Python dependencies
├── 📄 LICENSE             # Project license
└── 📄 README.md           # This file
```

## 📈 Results & Documentation

This repository includes comprehensive documentation and reports on the model's performance.

-   **Full PDF Report**: A detailed, publication-style report is available at `documentation/VGG16_Transfer_Learning_best_head_model_float16_129mb_Report.pdf`.
-   **Markdown Report & Figures**: A markdown version and all generated figures (accuracy/loss curves, confusion matrix, etc.) are in the `reports/` directory.

### Inspecting Training Logs
The original TensorBoard logs are provided for a deeper analysis of the training process.
```bash
# Launch TensorBoard to view the logs
tensorboard --logdir artifacts/logs

# Open your web browser to http://localhost:6006
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

-   **Dr. Muhammad Asif** for his invaluable supervision and expert guidance.
-   The creators of the **VGG16 architecture** and the **TBX11K dataset**.
-   The **TensorFlow/Keras Team** for their exceptional deep learning framework.

---

**🔬 For medical research and educational purposes only. This model is not intended for clinical diagnosis.**