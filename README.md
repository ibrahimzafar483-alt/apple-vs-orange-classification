# Apple vs Orange Image Classification

Binary image classification with deep learning, made for COMP 20037
(Artificial Intelligence and Deep Learning). Two separate models are trained and compared on the same images:

1. **Custom CNN** - designed for this project and trained from scratch
2. **ResNet50** - pre-trained on ImageNet and adapted with transfer learning

## Results on the test set (159 unseen images)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Model 1: Custom CNN | 0.9245 | 0.9146 | 0.9375 | 0.9259 | 0.9786 |
| Model 2: ResNet50 (pre-trained) | 0.9371 | 0.9167 | 0.9625 | 0.9390 | 0.9872 |

![Comparison of the two models](outputs/model_comparison.png)

## Overfitting

The custom CNN was also trained once without augmentation, dropout and early stopping, to show the effect
of overfitting. This is only a check, not a third model.

| Model | Training accuracy | Test accuracy |
|---|---|---|
| Custom CNN without protection | 100.0% | 91.2% |
| Model 1: Custom CNN (final) | 95.2% | 92.5% |
| Model 2: ResNet50 (pre-trained) | 98.6% | 93.7% |

## Dataset

[Apple vs Orange Binary Classification](https://www.kaggle.com/datasets/kipshidze/apple-vs-orange-binary-classification)
by kipshidze (Kaggle, MIT licence): 796 colour images, 128 x 128 pixels. A copy is included as `apple-vs-orange.zip`.

## Files

| File | Purpose |
|---|---|
| `prepare_data.py` | Splits the images into training, validation and test sets |
| `Apple_vs_Orange_Classification.ipynb` | Full notebook: data, both models, evaluation (with outputs) |
| `run_demo.py` | Tests both trained models on random images or on your own photo |
| `outputs/` | Charts and result tables |
| `models/custom_cnn.keras` | Trained custom CNN |

The trained ResNet50 file (about 90 MB) is not included because of its size. Running the notebook creates it.

## How to run

```bash
pip install -r requirements.txt
python prepare_data.py --zip apple-vs-orange.zip --out data
jupyter lab Apple_vs_Orange_Classification.ipynb   # Run > Run All Cells
python run_demo.py
```
