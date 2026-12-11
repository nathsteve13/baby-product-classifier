"""Full training pipeline.

1. Pre-train the autoencoder on the images (no labels).
2. Search the best learning rate, dropout and dense size with Keras Tuner.
3. Stage 1: train the classifier head with the encoder frozen.
4. Stage 2: unfreeze the last encoder layers and fine-tune with a smaller learning rate.
5. Evaluate and save the models, plots and a summary.

Run:  python -m classifier.train --data-dir ./dataset
"""
import argparse
import datetime
import json
from pathlib import Path

import keras_tuner as kt
from tensorflow import keras

from . import evaluate
from .config import Config
from .data import as_autoencoder_pairs, load_datasets, remove_bad_images, resolve_data_dir
from .model import (build_autoencoder, build_classifier, build_decoder, build_encoder,
                    copy_encoder, unfreeze_last_layers)


def early_stop(monitor="val_accuracy", patience=6):
    return keras.callbacks.EarlyStopping(monitor=monitor, patience=patience,
                                         restore_best_weights=True, verbose=1)


def checkpoint(path, monitor="val_accuracy"):
    return keras.callbacks.ModelCheckpoint(str(path), monitor=monitor, save_best_only=True, verbose=1)


def pretrain_autoencoder(cfg, train_ds, val_ds, out):
    encoder = build_encoder(cfg.img_shape, cfg.latent_dim)
    decoder = build_decoder(cfg.img_shape, cfg.latent_dim)
    autoencoder = build_autoencoder(encoder, decoder, cfg.img_shape)
    history = autoencoder.fit(
        as_autoencoder_pairs(train_ds),
        validation_data=as_autoencoder_pairs(val_ds),
        epochs=cfg.ae_epochs,
        callbacks=[early_stop("val_loss", 4), checkpoint(out / "autoencoder_best.keras", "val_loss")],
    )
    evaluate.plot_history(history, "Autoencoder", out / "autoencoder_training.png", metrics=("loss",))
    return encoder, history


def tune(cfg, encoder, num_classes, train_ds, val_ds):
    def build(hp):
        enc = copy_encoder(encoder, cfg.img_shape, cfg.latent_dim)
        return build_classifier(
            enc, cfg.img_shape, num_classes,
            dropout=hp.Choice("dropout", [0.2, 0.3, 0.4]),
            dense_units=hp.Choice("dense_units", [64, 128, 256]),
            learning_rate=hp.Float("learning_rate", 1e-5, 5e-3, sampling="log"),
        )

    tuner = kt.Hyperband(build, objective="val_accuracy", max_epochs=cfg.tuner_max_epochs,
                         factor=3, directory="kt_tuning", project_name="lr_search")
    tuner.search(train_ds, validation_data=val_ds, callbacks=[early_stop(patience=4)], verbose=1)
    return tuner.get_best_hyperparameters(1)[0]


def main(cfg: Config):
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data_dir = resolve_data_dir(cfg)
    print("Cleaning dataset:", remove_bad_images(data_dir))
    train_ds, val_ds, class_names = load_datasets(data_dir, cfg)
    num_classes = len(class_names)
    print(f"{num_classes} classes: {class_names}")

    # 1. autoencoder
    encoder, history_ae = pretrain_autoencoder(cfg, train_ds, val_ds, out)

    # 2. hyperparameter search
    best = tune(cfg, encoder, num_classes, train_ds, val_ds)
    lr, dropout, dense = best.get("learning_rate"), best.get("dropout"), best.get("dense_units")
    print(f"Best: lr={lr:.6f} dropout={dropout} dense_units={dense}")

    # 3. stage 1, encoder frozen
    enc = copy_encoder(encoder, cfg.img_shape, cfg.latent_dim)
    clf = build_classifier(enc, cfg.img_shape, num_classes, dropout, dense, lr, name="classifier_stage1")
    hist1 = clf.fit(train_ds, validation_data=val_ds, epochs=cfg.stage1_epochs,
                    callbacks=[early_stop(), checkpoint(out / "clf_stage1_best.keras")])
    evaluate.plot_history(hist1, "Stage 1 (frozen encoder)", out / "stage1_training.png")

    # 4. stage 2, fine-tune last encoder layers
    unfreeze_last_layers(enc, cfg.unfreeze_layers)
    ft_lr = max(lr / 5.0, 1e-5)
    clf_ft = build_classifier(enc, cfg.img_shape, num_classes, dropout, dense, ft_lr, name="classifier_stage2")
    hist2 = clf_ft.fit(
        train_ds, validation_data=val_ds, epochs=cfg.stage2_epochs,
        callbacks=[
            early_stop(),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1),
            checkpoint(out / "clf_stage2_finetuned.keras"),
        ],
    )
    evaluate.plot_history(hist2, "Stage 2 (fine-tuned)", out / "stage2_training.png")

    # 5. evaluate
    final = clf_ft.evaluate(val_ds, return_dict=True)
    y_true, y_pred = evaluate.predict_labels(clf_ft, val_ds)
    evaluate.save_confusion_matrix(y_true, y_pred, class_names, out / "confusion_matrix.png")
    print(evaluate.report(y_true, y_pred, class_names))

    summary = {
        "timestamp": datetime.datetime.now().isoformat(),
        "class_names": class_names,
        "img_size": list(cfg.img_size),
        "best_hyperparameters": {"learning_rate": float(lr), "dropout": float(dropout), "dense_units": int(dense)},
        "fine_tuning_lr": float(ft_lr),
        "autoencoder_best_val_loss": float(min(history_ae.history["val_loss"])),
        "stage1_best_val_accuracy": float(max(hist1.history["val_accuracy"])),
        "stage2_best_val_accuracy": float(max(hist2.history["val_accuracy"])),
        "final_validation": {k: float(v) for k, v in final.items()},
    }
    (out / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Done. Models, plots and summary are in {out}/")


def parse_args() -> Config:
    cfg = Config()
    p = argparse.ArgumentParser(description="Train the hybrid autoencoder + CNN classifier")
    p.add_argument("--data-source", default=cfg.data_source, choices=["LOCAL", "COLAB_DRIVE", "GDRIVE_SYNC"])
    p.add_argument("--data-dir", type=Path, default=cfg.local_data_dir)
    p.add_argument("--output-dir", type=Path, default=cfg.output_dir)
    p.add_argument("--ae-epochs", type=int, default=cfg.ae_epochs)
    p.add_argument("--tuner-max-epochs", type=int, default=cfg.tuner_max_epochs)
    p.add_argument("--stage1-epochs", type=int, default=cfg.stage1_epochs)
    p.add_argument("--stage2-epochs", type=int, default=cfg.stage2_epochs)
    a = p.parse_args()
    cfg.data_source, cfg.local_data_dir, cfg.output_dir = a.data_source, a.data_dir, a.output_dir
    cfg.ae_epochs, cfg.tuner_max_epochs = a.ae_epochs, a.tuner_max_epochs
    cfg.stage1_epochs, cfg.stage2_epochs = a.stage1_epochs, a.stage2_epochs
    return cfg


if __name__ == "__main__":
    main(parse_args())
