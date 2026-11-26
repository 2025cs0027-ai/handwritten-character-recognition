# Handwritten Character Recognition

A beginner-friendly machine learning project. We will start by recognizing handwritten digits (0–9) using the MNIST dataset and a Convolutional Neural Network (CNN).

## Project structure

- `01_dataset_exploration.py` — loads MNIST and displays a sample image.
- `data/` — notes about dataset storage. Keras downloads MNIST to its local cache automatically.
- `models/` — trained model files will be saved here later.
- `outputs/plots/` — graphs and evaluation plots will be saved here.
- `src/` — space for reusable project code as the project grows.

## Setup

Create and activate a virtual environment using Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the first dataset exploration script:

```powershell
python 01_dataset_exploration.py
```

The first run downloads the MNIST dataset, so an internet connection is required.

## Important note

MNIST contains handwritten digits (0–9), not the full English alphabet. We can explore an alphabet dataset such as EMNIST after completing the digit-recognition version.
