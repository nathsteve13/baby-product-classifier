# Baby Product Classifier

An image classifier that sorts photos of baby products into 11 categories. It uses a convolutional autoencoder as a feature extractor, with a small CNN classifier on top.

This was my final project (tugas akhir) for my bachelor's degree in Informatics at Universitas Surabaya in 2025. I cleaned up the code and docs in 2026.

A MobileNetV2 model trained on the same dataset is served by a small REST API in a separate repo: [baby-product-classifier-api](https://github.com/nathsteve13/baby-product-classifier-api).

## Categories

`backpack`, `bnp`, `boy16y`, `boy36m`, `girl16y`, `girl36m`, `hat`, `shoes`, `socks`, `stroller`, `swimsuit`

The images come from a baby shop's product catalog. The dataset is private, so it is not in this repo.

## How it works

```
image 256x256
   │
   ▼
encoder (4 conv + pooling blocks) ──► 128-number feature vector ──► decoder ──► rebuilt image
   │                                                                (only used in step 1)
   ▼
dropout ► dense ► softmax (11 classes)
```

Training has four steps:

1. **Pre-train the autoencoder.** The encoder and decoder learn to rebuild the product images without using labels. This teaches the encoder which features matter.
2. **Tune hyperparameters.** Keras Tuner (Hyperband) searches the learning rate, dropout and dense layer size.
3. **Stage 1.** The encoder is frozen, and only the classifier head is trained.
4. **Stage 2.** The last encoder layers are unfrozen and fine-tuned with a smaller learning rate.

Training images are randomly flipped, rotated, zoomed, and given different contrast and brightness, so the model sees more variety.

## Project structure

```
classifier/
  config.py      settings (image size, epochs, paths), read from .env
  data.py        load, clean and split the dataset
  model.py       encoder, decoder, autoencoder and classifier
  train.py       the full training pipeline
  evaluate.py    training plots, confusion matrix, classification report
notebooks/
  train_hybrid.ipynb     the same pipeline step by step, works in Colab
  experiments/           my earlier notebooks, kept for reference
docs/
  setup.md       GPU, WSL2, Google Drive and shared-lab setup
```

## Run it

```bash
git clone https://github.com/nathsteve13/baby-product-classifier.git
cd baby-product-classifier
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Put the dataset in `./dataset`, with one subfolder per class. Then run:

```bash
python -m classifier.train --data-dir ./dataset
```

Models, training plots, the confusion matrix and `training_summary.json` are saved in `outputs/`. For a quick test run, lower the epochs:

```bash
python -m classifier.train --data-dir ./dataset --ae-epochs 1 --tuner-max-epochs 2 --stage1-epochs 1 --stage2-epochs 1
```

To use Google Drive, Colab, a GPU or WSL2, see [docs/setup.md](docs/setup.md).

## Tech

Python, TensorFlow / Keras 3, Keras Tuner, scikit-learn, matplotlib, PyDrive2
