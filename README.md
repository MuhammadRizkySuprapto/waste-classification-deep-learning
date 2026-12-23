
# ♻️ CIRCLO – Waste Classification & Analytics

<p align="center">
  <strong>Deep Learning-Based Multi-Class Waste Classification from Images Using CNN and MobileNetV2</strong>
</p>

<p align="center">
  A deep learning project for multi-class waste image classification, model performance evaluation, and interactive analytics through a Streamlit web application.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit" alt="Streamlit">
  <img src="https://img.shields.io/badge/Deep%20Learning-CNN%20%7C%20MobileNetV2-green" alt="Deep Learning">
  <img src="https://img.shields.io/badge/Status-Completed-success" alt="Project Status">
</p>

---

## 📌 Table of Contents

- [About The Project](#-about-the-project)
- [Project Objectives](#-project-objectives)
- [Dashboard Preview](#-dashboard-preview)
- [Dataset Description](#-dataset-description)
- [Methodology](#-methodology)
- [Model Architecture](#-model-architecture)
- [Experimental Setup](#-experimental-setup)
- [Model Performance Comparison](#-model-performance-comparison)
- [Detailed Model Evaluation](#-detailed-model-evaluation)
- [Confusion Matrix Analysis](#-confusion-matrix-analysis)
- [Error Analysis](#-error-analysis)
- [Model Selection](#-model-selection)
- [Web Application Features](#-web-application-features)
- [Installation and Usage](#-installation-and-usage)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Limitations and Future Improvements](#-limitations-and-future-improvements)
- [Project Status](#-project-status)
- [Author](#-author)

---

## 📖 About The Project

CIRCLO is a web-based waste classification and analytics application developed using Deep Learning techniques. The project focuses on automatically classifying waste images into six different categories using image classification models.

Waste classification plays an important role in waste management and recycling processes. However, identifying different types of waste manually can be challenging, particularly when materials have similar visual characteristics.

To address this problem, this project develops and evaluates three deep learning models:

1. **CNN Baseline**
2. **CNN Improved**
3. **MobileNetV2**

The models are trained and evaluated using a multi-class waste image dataset. Their performance is compared using test loss, test accuracy, classification reports, and confusion matrices.

The best-performing model is then integrated into CIRCLO, an interactive web application built with Streamlit. The application provides waste image classification and model analytics through a user-friendly dashboard.

### Project Information

| Item | Description |
|---|---|
| Project Name | CIRCLO |
| Project Category | Deep Learning / Computer Vision |
| Main Task | Multi-Class Image Classification |
| Number of Classes | 6 |
| Number of Images | 6,571 |
| Models | CNN Baseline, CNN Improved, MobileNetV2 |
| Best Model | MobileNetV2 |
| Best Test Accuracy | 91.68% |
| Application Framework | Streamlit |

## 🎯 Project Objectives

The main objectives of this project are:

- Develop deep learning models for multi-class waste image classification.
- Compare the performance of CNN Baseline, CNN Improved, and MobileNetV2.
- Evaluate model performance using accuracy, loss, classification reports, and confusion matrices.
- Identify frequently misclassified waste categories through error analysis.
- Select the most effective model based on experimental results.
- Develop an interactive web application for waste classification and model analytics.

## 🖥️ Dashboard Preview

CIRCLO provides an interactive dashboard consisting of four main pages.

### 1. Overview

The Overview page presents the main project information, classification overview, and model performance summaries.

![CIRCLO Overview](assets/dashboard/Overview.png)

### 2. Waste Classification

The classification page allows users to upload waste images and obtain predictions from the available classification model.

![CIRCLO Waste Classification](assets/dashboard/Classify_Waste.png)

### 3. Model Analytics

The Model Analytics page provides model performance comparisons and evaluation visualizations to help users understand the experimental results.

![CIRCLO Model Analytics](assets/dashboard/Model_Analytics.png)

### 4. About CIRCLO

The About page provides additional information about the application and its development.

![CIRCLO About](assets/dashboard/About_CIRCLO.png)

## 📂 Dataset Description

This project uses the Garbage Classification dataset containing images of different types of waste.

**Dataset Source:** [Garbage Classification – Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

The dataset consists of six waste categories:

| No. | Category | Number of Images |
|---:|---|---:|
| 1 | Paper | 1,050 |
| 2 | Cardboard | 891 |
| 3 | Plastic | 865 |
| 4 | Metal | 769 |
| 5 | Biological | 985 |
| 6 | Glass | 2,011 |
| | **Total** | **6,571** |

### Dataset Distribution

The dataset contains different numbers of images for each category. Glass has the largest number of images, while Metal has the smallest number.

This distribution is important to consider when interpreting the model evaluation results, particularly the performance differences between individual classes.

### Dataset Split

The dataset was divided into three subsets:

| Dataset | Number of Images | Percentage |
|---|---:|---:|
| Training | 4,599 | 70% |
| Validation | 986 | 15% |
| Testing | 986 | 15% |
| **Total** | **6,571** | **100%** |

The training set is used to train the models, the validation set supports model development, and the test set is used for final performance evaluation.

## ⚙️ Methodology

The project follows a series of stages, from dataset preparation to application development.

### 1. Dataset Collection

The waste image dataset is obtained from Kaggle and organized into six classification categories.

### 2. Data Preprocessing

Images are prepared before being used for model training.

The preprocessing stage includes:

- Loading image files.
- Organizing images according to their categories.
- Resizing images to 224 × 224 pixels.
- Preparing image data for deep learning models.

### 3. Dataset Splitting

The dataset is divided into training, validation, and testing subsets using a 70:15:15 ratio.

### 4. Model Development

Three deep learning models are developed:

- CNN Baseline
- CNN Improved
- MobileNetV2

### 5. Model Training

Each model is trained using the training dataset and monitored using validation data.

### 6. Model Evaluation

The trained models are evaluated using the test dataset.

The evaluation includes:

- Test Loss
- Test Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 7. Performance Comparison

The evaluation results are compared to identify the model with the best classification performance.

### 8. Error Analysis

Confusion matrices and classification reports are analyzed to identify classification patterns and frequently misclassified categories.

### 9. Web Application Development

The selected model and supporting evaluation results are integrated into a Streamlit application called CIRCLO.

## 🧠 Model Architecture

This project implements three different deep learning approaches for waste image classification.

### 1. CNN Baseline

CNN Baseline is the initial Convolutional Neural Network model developed as a reference for the experiments.

The model uses convolutional neural network operations to extract visual features from input images and classify them into six waste categories.

### 2. CNN Improved

CNN Improved is a modified CNN model developed to investigate whether architectural and training adjustments can improve classification performance.

Its performance is evaluated against the CNN Baseline to determine whether the modifications provide measurable improvements.

### 3. MobileNetV2

MobileNetV2 is a convolutional neural network architecture designed to provide efficient image feature extraction.

This project uses MobileNetV2 with transfer learning based on pretrained ImageNet weights.

The pretrained architecture is adapted for the six-class waste classification task.

## 🔬 Experimental Setup

The following experimental settings are used in this project:

| Parameter | Configuration |
|---|---|
| Task | Multi-Class Image Classification |
| Input Image Size | 224 × 224 pixels |
| Number of Classes | 6 |
| Training Data | 4,599 images |
| Validation Data | 986 images |
| Testing Data | 986 images |
| Model 1 | CNN Baseline |
| Model 2 | CNN Improved |
| Model 3 | MobileNetV2 |
| Evaluation | Test Loss, Accuracy, Precision, Recall, F1-Score |

All three models are evaluated using the same test dataset to support a fair performance comparison.

## 📊 Model Performance Comparison

The following table presents the final test performance of the three developed models.

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| CNN Baseline | 0.9645 | 68.05% |
| CNN Improved | 1.1220 | 61.36% |
| MobileNetV2 | **0.2386** | **91.68%** |

### Model Accuracy Comparison

![Model Accuracy Comparison](results/plots/model_accuracy_comparison.png)

### Model Loss Comparison

![Model Loss Comparison](results/plots/model_loss_comparison.png)

### Performance Interpretation

Based on the experimental results:

- CNN Baseline achieved 68.05% test accuracy.
- CNN Improved achieved 61.36% test accuracy.
- MobileNetV2 achieved the highest test accuracy of 91.68%.

MobileNetV2 outperformed the two CNN models in terms of test accuracy and achieved the lowest test loss.

The results indicate that transfer learning with MobileNetV2 was more effective for this particular waste classification dataset than the two CNN approaches evaluated in this project.

## 📑 Detailed Model Evaluation

Classification reports are generated to provide a more detailed evaluation of each model.

The reports include precision, recall, F1-score, and support for individual waste categories.

### Classification Report Files

| Model | Report |
|---|---|
| CNN Baseline | [View CSV](results/classification_reports/cnn_baseline_report.csv) |
| CNN Improved | [View CSV](results/classification_reports/cnn_improved_report.csv) |
| MobileNetV2 | [View CSV](results/classification_reports/mobilenetv2_report.csv) |

### Weighted F1-Score Comparison

| Model | Weighted F1-Score |
|---|---:|
| CNN Baseline | 67.30% |
| CNN Improved | 58.35% |
| MobileNetV2 | **91.68%** |

MobileNetV2 also achieved the highest weighted F1-score, indicating a stronger balance between precision and recall across the evaluated classes.

## 🔍 Confusion Matrix Analysis

Confusion matrices are used to examine the relationship between actual labels and predicted labels.

Each matrix contains 986 test samples.

### CNN Baseline

![CNN Baseline Confusion Matrix](results/confusion_matrix/cnn_baseline_confusion_matrix.png)

### CNN Improved

![CNN Improved Confusion Matrix](results/confusion_matrix/cnn_improved_confusion_matrix.png)

### MobileNetV2

![MobileNetV2 Confusion Matrix](results/confusion_matrix/mobilenetv2_confusion_matrix.png)

## ⚠️ Error Analysis

Error analysis is performed to understand the classification mistakes made by each model.

The analysis focuses on frequently confused categories and differences in class-level recall.

### 1. CNN Baseline

CNN Baseline correctly classified 671 out of 986 test images, achieving 68.05% accuracy.

The most frequent classification errors were:

| Actual Class | Predicted Class | Incorrect Predictions |
|---|---|---:|
| Metal | Glass | 37 |
| Plastic | Glass | 28 |
| Metal | Paper | 25 |

The model showed difficulty distinguishing Metal from Glass and Paper.

Its lowest class-level recall was observed in Metal, at 31.90%, indicating that many actual Metal images were incorrectly classified as other categories.

### 2. CNN Improved

CNN Improved correctly classified 605 out of 986 test images, achieving 61.36% accuracy.

The most frequent classification errors were:

| Actual Class | Predicted Class | Incorrect Predictions |
|---|---|---:|
| Plastic | Glass | 51 |
| Metal | Paper | 43 |
| Metal | Glass | 41 |

The model experienced considerable difficulty identifying Metal, with a recall of only 7.76%.

This indicates that the modifications applied to the CNN Improved model did not produce better overall classification performance in this experiment.

### 3. MobileNetV2

MobileNetV2 correctly classified 904 out of 986 test images, achieving 91.68% accuracy.

The most frequent classification errors were:

| Actual Class | Predicted Class | Incorrect Predictions |
|---|---|---:|
| Plastic | Glass | 20 |
| Glass | Plastic | 14 |
| Glass | Metal | 12 |

Although MobileNetV2 achieved the best overall performance, some errors remained between visually similar materials, particularly Plastic, Glass, and Metal.

### Class-Level Recall Comparison

| Waste Category | CNN Baseline | CNN Improved | MobileNetV2 |
|---|---:|---:|---:|
| Paper | 77.71% | 75.16% | 94.27% |
| Cardboard | 75.37% | 70.15% | 97.01% |
| Plastic | 56.92% | 36.15% | 81.54% |
| Metal | 31.90% | 7.76% | 89.66% |
| Biological | 76.35% | 67.57% | 97.97% |
| Glass | 74.42% | 78.74% | 90.03% |

### Overall Error Analysis

The evaluation reveals several important findings:

1. **CNN Baseline:** Shows moderate classification performance but struggles to recognize Metal correctly.
2. **CNN Improved:** Does not outperform the baseline model and has particularly weak recall for Metal.
3. **MobileNetV2:** Provides the most consistent performance across all six waste categories.

The remaining errors in MobileNetV2 are mainly associated with visually similar waste materials, especially Plastic and Glass.

These findings suggest that visual similarities between materials remain an important challenge in image-based waste classification.

## 🏆 Model Selection

Based on the experimental evaluation, **MobileNetV2 is selected as the best-performing model** for the CIRCLO application.

The selection is supported by the following results:

- Highest test accuracy: 91.68%.
- Lowest test loss: 0.2386.
- Highest weighted F1-score: 91.68%.
- Better class-level recall across all six categories compared with the two CNN models.

MobileNetV2 demonstrated substantially better classification performance than CNN Baseline and CNN Improved on the same test dataset.

Therefore, it is selected as the primary model for the waste classification application.

The other two CNN models are retained as comparison models for the project's experimental analysis.

## 🌐 Web Application Features

CIRCLO is developed using Streamlit to provide an interactive interface for exploring waste classification and model evaluation.

### Overview
- Presents project information.
- Displays classification and model performance summaries.
- Provides navigation to other application pages.

### Waste Classification
- Allows users to upload waste images.
- Provides model-based classification predictions.
- Displays the classification results through the application interface.

### Model Analytics
- Displays model performance comparisons.
- Presents accuracy and loss visualizations.
- Provides access to evaluation results.

### About CIRCLO
- Presents project information.
- Explains the purpose of the application.

## 🚀 Installation and Usage

Follow these steps to run CIRCLO locally.

### 1. Clone the Repository

```bash
git clone https://github.com/MuhammadRizkySuprapto/waste-classification-deep-learning.git
```

### 2. Navigate to the Project Directory

```bash
cd waste-classification-deep-learning
```

### 3. Install Dependencies

```bash
pip install -r app/requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app/app.py
```

### 5. Open the Application

After the Streamlit server starts, open the local URL displayed in your terminal, usually:

```text
http://localhost:8501
```

**Important:** Make sure the required trained model files are available in the `models/` directory and that the model paths used by the application match the repository structure.

## 📁 Project Structure

```text
waste-classification-deep-learning/
│
├── app/
│   ├── app.py
│   └── requirements.txt
│
├── assets/
│   └── dashboard/
│       ├── overview.png
│       ├── classify_waste.png
│       ├── model_analytics.png
│       └── about_circlo.png
│
├── models/
│   ├── cnn_best.keras
│   ├── cnn_improved_resume_best.keras
│   └── mobilenetv2_best.keras
│
├── notebooks/
│   └── Waste_Classification.ipynb
│
├── results/
│   ├── classification_reports/
│   │   ├── cnn_baseline_report.csv
│   │   ├── cnn_improved_report.csv
│   │   └── mobilenetv2_report.csv
│   │
│   ├── confusion_matrix/
│   │   ├── cnn_baseline_confusion_matrix.png
│   │   ├── cnn_improved_confusion_matrix.png
│   │   └── mobilenetv2_confusion_matrix.png
│   │
│   ├── plots/
│   │   ├── model_accuracy_comparison.png
│   │   └── model_loss_comparison.png
│   │
│   └── model_comparison.csv
│
├── .gitattributes
├── .gitignore
└── README.md
```

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| TensorFlow | Deep learning framework |
| Keras | Model development and training |
| CNN | Image classification architecture |
| MobileNetV2 | Transfer learning architecture |
| Streamlit | Interactive web application |
| NumPy | Numerical computation |
| Pandas | Data processing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Scikit-learn | Model evaluation and metrics |

## 🔮 Limitations and Future Improvements

Although MobileNetV2 achieved strong classification performance, several limitations remain.

### Current Limitations

- The dataset contains different numbers of images across the six categories.
- Some waste materials have similar visual characteristics, which can lead to incorrect predictions.
- The classification performance is evaluated using the available test dataset and may differ when applied to images collected in real-world environments.
- The CNN Improved model did not outperform the CNN Baseline in the current experiment.

### Future Improvements

Potential improvements include:

- Expanding the dataset with more diverse waste images.
- Improving the representation of underperforming categories.
- Exploring additional image augmentation strategies.
- Investigating other pretrained deep learning architectures.
- Improving model generalization using more diverse real-world images.
- Enhancing the application with additional classification and analytics capabilities.

## ✅ Project Status

**Completed – Model Development, Evaluation, and Streamlit Dashboard.**

The project includes:
- Dataset preparation and preprocessing.
- Development of three deep learning models.
- Model training and evaluation.
- Performance comparison.
- Confusion matrix and error analysis.
- Streamlit-based CIRCLO application.

## 👨‍💻 Author

**Muhammad Rizky Suprapto**

**202310370311454**

Project: **Deep Learning-Based Multi-Class Waste Classification from Images Using CNN and MobileNetV2**

---

<p align="center">
  <strong>CIRCLO – Waste Classification & Analytics</strong>
  <br>
  Turning Waste Images into Meaningful Classification Insights.
</p>
