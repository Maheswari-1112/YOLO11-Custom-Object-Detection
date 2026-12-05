# YOLO11-Based Custom Object Detection Using Deep Learning

## 1. Project Overview

This project focuses on developing a custom object detection model using YOLO11 (You Only Look Once), a deep learning-based computer vision architecture.

The model is trained on a custom-labelled dataset to identify and locate multiple object classes in images. The project demonstrates custom dataset preparation, model training, validation, and object detection using Python and the Ultralytics framework.

## 2. Project Objectives

- Develop a custom object detection model using YOLO11.
- Identify and classify multiple object categories.
- Train a deep learning model using a custom-labelled dataset.
- Perform object detection on images.
- Evaluate model performance using standard evaluation metrics.
- Analyse detection performance through visualisations and a confusion matrix.

## 3. Technologies and Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| YOLO11 | Object detection architecture |
| Ultralytics | Model training and inference |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Google Colab | Model development and training |

## 4. Dataset Description

A custom-labelled dataset was prepared for training and validation.

**Object Classes:**
- Maheswari
- Aravind

The dataset uses the YOLO annotation format, containing class IDs and normalized bounding-box coordinates.

**Dataset Preparation:**
- Image collection
- Image annotation and labelling
- Dataset organization
- Training and validation preparation

**Validation Details:**
- Validation images: 71
- Object instances: 71
- Number of classes: 2

## 5. Methodology

The project follows these steps:

1. **Dataset Collection:** Collected images for the target object categories.
2. **Image Annotation:** Prepared bounding-box annotations for object detection.
3. **Data Preparation:** Organized images and labels into the YOLO dataset format.
4. **Model Training:** Used the pretrained YOLO11 model for custom object detection training.
5. **Model Validation:** Evaluated the trained model using validation images.
6. **Performance Analysis:** Analysed precision, recall, mAP and confusion matrix.
7. **Inference:** Used the trained model to detect objects in images.

## 6. Model Evaluation and Results

The trained YOLO11 model was evaluated on a validation dataset containing 71 images and 71 object instances.

### Overall Model Performance

| Evaluation Metric | Result |
|---|---:|
| Precision | 97.1% |
| Recall | 94.7% |
| mAP@50 | 96.9% |
| mAP@50-95 | 86.1% |

### Class-wise Performance

| Class | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|
| Maheswari | 97.3% | 96.6% | 97.4% | 86.4% |
| Aravind | 96.8% | 92.7% | 96.5% | 85.7% |

### Model Configuration

- Architecture: YOLO11
- Model Parameters: 2,582,342
- Computational Complexity: 6.3 GFLOPs
- Validation Images: 71

The model achieved 96.9% mAP@50 on the validation dataset, demonstrating strong object detection performance across both classes.

## 7. Evaluation Metrics Explained

- **Precision:** Measures the proportion of correct positive detections among all predicted positive detections.
- **Recall:** Measures the proportion of actual objects successfully detected by the model.
- **mAP@50:** Measures mean average precision at an IoU threshold of 0.50.
- **mAP@50-95:** Measures average precision across IoU thresholds from 0.50 to 0.95.
- **Confusion Matrix:** Visualizes correct and incorrect class predictions.

## 8. Project Structure

```text
YOLO11-Custom-Object-Detection/
│
├── README.md
├── requirements.txt
├── data.yaml
├── train.py
├── detect.py
├── YOLO11_Training.ipynb
│
├── screenshots/
│   ├── detection_output.png
│   └── confusion_matrix.png
│
└── results/
    ├── results.png
    ├── PR_curve.png
    └── F1_curve.png
```

*Note: This is the suggested repository structure. Include only files and screenshots that you have actually uploaded.*

## 9. Installation and Setup

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Navigate to the project directory:

```bash
cd YOLO11-Custom-Object-Detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 10. Model Training

The model can be trained using the Ultralytics YOLO11 framework.

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.train(
    data="data.yaml",
    epochs=30,
    imgsz=640
)
```

Update the dataset configuration and training parameters according to the actual experiment.

## 11. Object Detection

Use the trained model for image inference:

```python
from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
    source="test.jpg",
    save=True,
    conf=0.25
)
```

The detection output contains predicted object classes, bounding boxes and confidence scores.

## 12. Applications

- Computer Vision
- Custom Object Detection
- Image Recognition
- Automated Visual Monitoring
- Video Analysis

## 13. Future Enhancements

- Improve model generalization using a larger and more diverse dataset.
- Explore real-time object detection.
- Implement object tracking.
- Optimize inference performance.
- Extend the model to support additional object classes.

## 14. Conclusion

This project provided practical experience in developing a custom object detection system using YOLO11 and deep learning.

It involved dataset preparation, image annotation, model training, validation and performance evaluation. The model achieved 96.9% mAP@50 on the validation dataset

## Author

**Maheswari R**

B.Tech – Artificial Intelligence and Data Science

**Technical Interests:** Artificial Intelligence | Machine Learning | Deep Learning | Computer Vision

---

## Model Evaluation

### Confusion Matrix

![Confusion Matrix](confusion_matrix.png)
