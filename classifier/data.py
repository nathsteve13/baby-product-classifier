"""Loading and cleaning the image dataset."""
from pathlib import Path

import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from tensorflow import keras
from tensorflow.keras import layers

from .config import Config

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".tif", ".tiff", ".webp"}
TF_FORMATS = {"BMP", "GIF", "JPEG", "PNG"}


def resolve_data_dir(cfg: Config) -> Path:
    """Return the dataset folder for the chosen data source."""
    if cfg.data_source == "LOCAL":
        data_dir = cfg.local_data_dir
    elif cfg.data_source == "COLAB_DRIVE":
        from google.colab import drive  # only available in Colab

        drive.mount("/content/drive", force_remount=True)
        data_dir = cfg.colab_drive_dir
    elif cfg.data_source == "GDRIVE_SYNC":
        data_dir = sync_gdrive_folder(cfg.gdrive_folder_id, cfg.gdrive_cache_dir)
    else:
        raise ValueError("DATA_SOURCE must be LOCAL, COLAB_DRIVE or GDRIVE_SYNC")

    data_dir = Path(data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    return data_dir


def sync_gdrive_folder(folder_id: str, target_dir: Path,
                       client_secrets="client_secrets.json", credentials="credentials.json") -> Path:
    """Download a Google Drive folder (with subfolders) to a local folder."""
    if not folder_id:
        raise ValueError("GDRIVE_FOLDER_ID is empty")

    from pydrive2.auth import GoogleAuth
    from pydrive2.drive import GoogleDrive

    gauth = GoogleAuth()
    gauth.LoadClientConfigFile(client_secrets)
    gauth.LoadCredentialsFile(credentials)
    if gauth.credentials is None:
        try:
            gauth.LocalWebserverAuth()
        except Exception:
            gauth.CommandLineAuth()
        gauth.SaveCredentialsFile(credentials)
    elif gauth.access_token_expired:
        gauth.Refresh()
        gauth.SaveCredentialsFile(credentials)
    else:
        gauth.Authorize()

    drive = GoogleDrive(gauth)

    def download(fid: str, dest: Path):
        dest.mkdir(parents=True, exist_ok=True)
        for f in drive.ListFile({"q": f"'{fid}' in parents and trashed=false"}).GetList():
            if f["mimeType"] == "application/vnd.google-apps.folder":
                download(f["id"], dest / f["title"])
            elif not (dest / f["title"]).exists():
                f.GetContentFile(str(dest / f["title"]))

    download(folder_id, Path(target_dir))
    return Path(target_dir)


def remove_bad_images(data_dir: Path) -> dict:
    """Delete images that TensorFlow can't read (broken files or unsupported formats)."""
    checked, deleted = 0, 0
    for path in Path(data_dir).rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        checked += 1
        try:
            with Image.open(path) as img:
                fmt = img.format
        except (UnidentifiedImageError, OSError):
            fmt = None
        if fmt not in TF_FORMATS:
            path.unlink()
            deleted += 1
    return {"checked": checked, "deleted": deleted}


def load_datasets(data_dir: Path, cfg: Config):
    """Split the folder into train and validation sets (80/20). Labels come from subfolder names."""
    common = dict(
        validation_split=cfg.val_split,
        seed=cfg.seed,
        image_size=cfg.img_size,
        batch_size=cfg.batch_size,
    )
    train_ds = keras.utils.image_dataset_from_directory(data_dir, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(data_dir, subset="validation", **common)
    class_names = train_ds.class_names

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune).cache()
    val_ds = val_ds.prefetch(autotune).cache()
    return train_ds, val_ds, class_names


def build_augment() -> keras.Sequential:
    """Random changes applied to training images so the model sees more variety."""
    return keras.Sequential([
        layers.RandomFlip(mode="horizontal_and_vertical"),
        layers.RandomRotation(factor=0.0833, fill_mode="reflect"),  # about +-30 degrees
        layers.RandomZoom(height_factor=(-0.10, 0.10), width_factor=(-0.10, 0.10)),
        layers.RandomContrast(factor=0.2),
        layers.RandomBrightness(factor=0.1),
    ], name="augment")


def build_preprocess(img_size) -> keras.Sequential:
    """Resize images and scale pixels from 0-255 to 0-1."""
    return keras.Sequential([
        layers.Resizing(img_size[0], img_size[1]),
        layers.Rescaling(1.0 / 255),
    ], name="preprocess")


def as_autoencoder_pairs(ds):
    """Turn (image, label) into (image, image) so the autoencoder learns to rebuild the input.

    The decoder ends with a sigmoid (0-1), so the target is scaled to 0-1 too.
    """
    return ds.map(lambda x, y: (x, x / 255.0))
