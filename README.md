# Brain Tumor MRI Classification

A deep learning model that classifies brain MRI scans into **glioma, meningioma, pituitary tumor or no tumor**, with a Streamlit app for live predictions.

> Educational project. Not a medical device and not for diagnosis.

## Problem
Reading MRI scans by hand is slow. This project builds a classifier that can support early screening by predicting the tumor type and a confidence score.

## Dataset
- MRI images split into train, validation and test sets with one-hot labels in CSV files. Source: [add dataset link]
- 4 classes: glioma, meningioma, no_tumor, pituitary
- Test set: 246 images

## Tools
Python, PyTorch, torchvision, ResNet-18 (transfer learning), scikit-learn, Streamlit

## What I Did
1. **Prepared the data:** built a path resolver and a PyTorch `Dataset` that loads each image and skips corrupted files instead of crashing.
2. **Trained the model:** fine-tuned a pre-trained ResNet-18 with a new 4-class output layer for 10 epochs (Adam, cross-entropy loss, image resize, horizontal flip and 10° rotation). Saved the best checkpoint by validation accuracy.
3. **Evaluated it:** classification report, confusion matrix, accuracy curves and a train–validation gap plot.
4. **Built an app:** a Streamlit app with Single Image mode (prediction, confidence and probability chart) and Batch Folder mode (predictions table).

## Results
| | Value |
|---|---|
| **Test accuracy** | **93%** (246 images) |
| Macro F1-score | 0.93 |
| Best validation accuracy | 94.6% (epoch 7) |
| Final train / validation accuracy | 95.7% / 91.6% |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Glioma | 0.96 | 0.91 | 0.94 |
| Meningioma | 0.88 | 0.89 | 0.88 |
| No tumor | 0.90 | 0.96 | 0.93 |
| Pituitary | 0.98 | 0.98 | 0.98 |

## Key Insights
- **Pituitary tumors are the easiest to detect** (F1 0.98); **meningioma is the hardest** (F1 0.88).
- Training accuracy reached ~96% against ~92% validation, a small gap that suggests mild overfitting.
- Transfer learning gave strong results quickly (93% test accuracy in 10 epochs).

## Screenshots
![App](images/app_single_image.png)
![Confusion Matrix](images/confusion_matrix.png)

## Project Structure
```
app.py                (Streamlit app)
best_model.pth        (trained weights)
notebooks/brain_tumor_classification.ipynb
images/               (screenshots)
requirements.txt
```

## How to Run
```
pip install -r requirements.txt
streamlit run app.py
```
`app.py` needs `best_model.pth` in the same folder. Batch Folder mode reads a folder path on your own computer, so it works only when the app runs locally.

## Future Work
- Add more augmentation and try larger models.
- Add Grad-CAM to show which part of the scan drives each prediction.
