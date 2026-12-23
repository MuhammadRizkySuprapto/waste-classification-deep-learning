# Deep Learning-Based Multi-Class Waste Classification from Images Using CNN and MobileNetV2

## About The Project

This project focuses on classifying waste images into six categories using deep learning approaches. Three models are developed and evaluated: CNN Baseline, CNN Improved, and MobileNetV2.

The objective is to identify the most effective model for multi-class waste image classification and develop a web-based application for image prediction.

## Research Objectives

- Develop a multi-class waste image classification system.
- Implement CNN Baseline, CNN Improved, and MobileNetV2.
- Compare model performance using evaluation metrics.
- Develop an interactive web-based waste classification dashboard.

## Dataset

Dataset: [Garbage Classification - Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

The dataset contains 6,571 images grouped into six classes:

| Class | Number of Images |
|---|---:|
| Paper | 1,050 |
| Cardboard | 891 |
| Plastic | 865 |
| Metal | 769 |
| Biological | 985 |
| Glass | 2,011 |
| **Total** | **6,571** |

The Glass category combines green-glass, brown-glass, and white-glass images.

## Methodology

Three deep learning models are implemented:

1. **CNN Baseline** – A basic Convolutional Neural Network architecture.
2. **CNN Improved** – A CNN architecture with data augmentation and regularization techniques.
3. **MobileNetV2** – A transfer learning approach using pretrained ImageNet weights.

Dataset splitting:
- Training: 70%
- Validation: 15%
- Testing: 15%

Image size: 224 × 224 pixels.

## Model Evaluation

The models are evaluated using test loss, accuracy, precision, recall, F1-score, and confusion matrix.

### Performance Comparison

| Model | Test Loss | Test Accuracy |
|---|---:|---:|
| CNN Baseline | 0.9645 | 68.05% |
| CNN Improved | 1.1220 | 61.36% |
| MobileNetV2 | 0.2386 | **91.68%** |

MobileNetV2 achieved the highest test accuracy among the three evaluated models.

### Accuracy Comparison

![Model Accuracy Comparison](results/plots/model_accuracy_comparison.png)

### Test Loss Comparison

![Model Loss Comparison](results/plots/model_loss_comparison.png)

## Repository Structure

```text
waste-classification-deep-learning/
│
├── notebooks/
│   └── Waste_Classification.ipynb
│
├── app/
│
├── models/
│
├── results/
│   ├── classification_reports/
│   ├── confusion_matrix/
│   ├── plots/
│   └── model_comparison.csv
│
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- TensorFlow / Keras
- CNN
- MobileNetV2
- Scikit-learn
- Pandas
- Matplotlib
- Seaborn
- Google Colab
- Streamlit (web application development)

## Project Status

- [x] Dataset preparation and preprocessing
- [x] CNN Baseline training and evaluation
- [x] CNN Improved training and evaluation
- [x] MobileNetV2 training and evaluation
- [x] Model performance comparison
- [x] Evaluation results documentation
- [ ] Streamlit dashboard development
- [ ] Web application deployment

## Author

**Muhammad Rizky Suprapto-202310370311454**
