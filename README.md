# Alzheimer's Disease Detection using CNN

A deep learning system that classifies brain MRI scans into four stages of Alzheimer's-related cognitive decline using a Convolutional Neural Network.

## Classes

- **No Impairment** — Cognitively healthy
- **Very Mild Impairment** — Earliest signs of decline
- **Mild Impairment** — Moderate atrophy patterns
- **Moderate Impairment** — Advanced neurodegeneration

## Results

- **Accuracy:** 99.2%
- **Inference:** ~10 ms/image
- **Training:** ~3 min on RTX 3070 Ti

## Setup

```bash
git clone https://github.com/Bugaddr/alzheimer_detection.git
cd alzheimer_detection
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

The dataset is auto-downloaded from [Kaggle](https://www.kaggle.com/datasets/lukechugh/best-alzheimer-mri-dataset-99-accuracy) on first run.

## Usage

```bash
# Train the model
python train.py

# Evaluate on test set
python test.py

# Generate paper figures
python generate_figures.py

# Run web app
python app.py
```

## Model Architecture

Three convolutional blocks → flatten → two dense layers → softmax (4 classes)

| Block   | Layers                            | Output         |
|---------|-----------------------------------|----------------|
| Block 1 | Conv2D(64, 3×3) + MaxPool         | 64×64×64       |
| Block 2 | Conv2D(32, 3×3) + MaxPool + Drop  | 32×32×32       |
| Block 3 | Conv2D(32, 2×2) + MaxPool + Drop  | 16×16×32       |
| Dense   | 100 → 50 → 4 (softmax)            | 4 classes      |

## License

[MIT](LICENSE)
