# Footwear Image Classification

A three-class image classifier for **boots, sandals, and shoes** built with TensorFlow/Keras. The training script splits a labeled image dataset, trains a CNN, evaluates the held-out test set, and exports the model to SavedModel, TensorFlow Lite, and TensorFlow.js formats.

## Results preview

| Training curves | Confusion matrix |
|---|---|
| ![Accuracy and loss curves](accuracy_loss_plot.png) | ![Test-set confusion matrix](confusion_matrix.png) |

![Example inference results](inference_results.png)

These plots are from the original project run. The dataset and trained model are not included in this repository.

## Run locally

Use Python 3.10 or 3.11 and install the dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Place a labeled image dataset in this structure:

```text
dataset/
  Boot/
  Sandal/
  Shoe/
```

Then run `python train.py`, or open `notebook.ipynb` in Jupyter. The script creates an 80/10/10 train/validation/test split, evaluates the model, and writes its exports under `submission/`. Training time depends on the machine and dataset size.

## Repository contents

- `train.py`: training, evaluation, model export, and TFLite inference.
- `notebook.ipynb`: notebook version of the workflow, with generated cell outputs removed for a smaller repository.
- `accuracy_loss_plot.png`, `confusion_matrix.png`, `inference_results.png`: selected results from the original run.

The raw dataset, split copies, model weights, and submission archive are excluded. Supply your own data with permission to use it before rerunning the project.
