
# CIRCLO – Waste Classification & Analytics

## About The Project

CIRCLO is a web-based waste classification and analytics application developed using Deep Learning. This project focuses on classifying waste images into six categories: Paper, Cardboard, Plastic, Metal, Biological, and Glass.

Three deep learning models are developed and evaluated:
- CNN Baseline
- CNN Improved
- MobileNetV2

The main objective is to compare model performance and provide an interactive application that allows users to classify waste images and explore model evaluation results.

## Dashboard Preview

### 1. Overview
![Overview](assets/dashboard/Overview.png)

### 2. Waste Classification
![Waste Classification](assets/dashboard/Classify_Waste.png)

### 3. Model Analytics
![Model Analytics](assets/dashboard/Model_Analytics.png)

### 4. About CIRCLO
![About CIRCLO](assets/dashboard/About_CIRCLO.png)

## Dataset

The dataset contains 6,571 images distributed across six waste categories.

| Category | Number of Images |
|---|---:|
| Paper | 1,050 |
| Cardboard | 891 |
| Plastic | 865 |
| Metal | 769 |
| Biological | 985 |
| Glass | 2,011 |
| **Total** | **6,571** |

Dataset source: [Garbage Classification – Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

## Methodology

The project follows several stages:

1. Dataset collection and preparation.
2. Image preprocessing and resizing to 224 × 224 pixels.
3. Dataset splitting into training, validation, and testing sets.
4. Model development using CNN Baseline, CNN Improved, and MobileNetV2.
5. Model training and validation.
6. Model evaluation using test data.
7. Performance comparison and error analysis.
8. Integration of the selected model into a Streamlit application.

### Dataset Split

| Dataset | Images |
|---|---:|
| Training | 4,599 |
| Validation | 986 |
| Testing | 986 |
| **Total** | **6,571** |

## Models

### 1. CNN Baseline
A basic Convolutional Neural Network developed as the initial model for image classification.

### 2. CNN Improved
An improved CNN architecture developed to evaluate whether architectural and training adjustments can improve classification performance.

### 3. MobileNetV2
A lightweight convolutional neural network using transfer learning with pretrained ImageNet weights.

## Model Performance Comparison

The following table presents the performance of the three models on the test dataset.

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| CNN Baseline | 0.9645 | 68.05% |
| CNN Improved | 1.1220 | 61.36% |
| MobileNetV2 | 0.2386 | **91.68%** |

### Model Accuracy Comparison

![Model Accuracy Comparison](results/plots/model_accuracy_comparison.png)

### Model Loss Comparison

![Model Loss Comparison](results/plots/model_loss_comparison.png)

Based on the evaluation results, MobileNetV2 achieved the highest test accuracy of 91.68%, outperforming both CNN models.

## Classification Reports

Detailed classification reports are available for each model:

- [CNN Baseline Report](results/classification_reports/cnn_baseline_report.csv)
- [CNN Improved Report](results/classification_reports/cnn_improved_report.csv)
- [MobileNetV2 Report](results/classification_reports/mobilenetv2_report.csv)

## Confusion Matrices

The confusion matrices illustrate the classification results and prediction errors for each model.

### CNN Baseline

![CNN Baseline Confusion Matrix](results/confusion_matrix/cnn_baseline_confusion_matrix.png)

### CNN Improved

![CNN Improved Confusion Matrix](results/confusion_matrix/cnn_improved_confusion_matrix.png)

### MobileNetV2

![MobileNetV2 Confusion Matrix](results/confusion_matrix/mobilenetv2_confusion_matrix.png)

## Error Analysis

Error analysis was conducted to identify the categories that were frequently misclassified by each model.

### CNN Baseline

The CNN Baseline correctly classified 671 out of 986 test images, achieving 68.05% accuracy.

The most frequent classification errors included:
- Metal misclassified as Glass: 37 images.
- Plastic misclassified as Glass: 28 images.
- Metal misclassified as Paper: 25 images.

The model showed difficulty distinguishing Metal from other waste categories, particularly Glass and Paper.

### CNN Improved

The CNN Improved model correctly classified 605 out of 986 test images, achieving 61.36% accuracy.

The most frequent classification errors included:
- Plastic misclassified as Glass: 51 images.
- Metal misclassified as Paper: 43 images.
- Metal misclassified as Glass: 41 images.

The model showed considerable difficulty identifying Metal, with a recall of only 7.76%.

### MobileNetV2

MobileNetV2 correctly classified 904 out of 986 test images, achieving 91.68% accuracy.

The most frequent classification errors included:
- Plastic misclassified as Glass: 20 images.
- Glass misclassified as Plastic: 14 images.
- Glass misclassified as Metal: 12 images.

Although MobileNetV2 achieved the best overall performance, some visual similarities between Plastic, Glass, and Metal still caused classification errors.

### Error Analysis Summary

The evaluation indicates that MobileNetV2 provides the most consistent classification performance among the three models.

The remaining classification errors are mainly associated with visually similar waste materials, particularly Plastic and Glass. These errors suggest that distinguishing materials with similar shapes, textures, and visual characteristics remains a challenge.

## Application Features

CIRCLO provides an interactive dashboard with the following features:

- **Overview:** Displays project information and model performance summaries.
- **Waste Classification:** Allows users to upload waste images and obtain classification predictions.
- **Model Analytics:** Presents model comparison, evaluation metrics, and performance visualizations.
- **About CIRCLO:** Provides information about the project and its development.

## Installation and Usage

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

### 4. Run the Application

```bash
streamlit run app/app.py
```

Make sure the required model files are available in the `models/` directory.

## Repository Structure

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
│   ├── confusion_matrix/
│   ├── plots/
│   └── model_comparison.csv
│
├── .gitattributes
├── .gitignore
└── README.md
```
## Technologies Used

- Python
- TensorFlow / Keras
- Convolutional Neural Network (CNN)
- MobileNetV2
- Streamlit
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Plotly
- Scikit-learn

## Project Status

**Completed – Model Development, Evaluation, and Streamlit Dashboard.**

## Author

**Muhammad Rizky Suprapto - 202310370311454**

Deep Learning-Based Multi-Class Waste Classification from Images Using CNN and MobileNetV2.
