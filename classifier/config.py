"""Settings for training. Change them here or pass them as command line flags."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # where the dataset comes from: LOCAL, COLAB_DRIVE or GDRIVE_SYNC
    data_source: str = os.getenv("DATA_SOURCE", "LOCAL")
    local_data_dir: Path = Path(os.getenv("LOCAL_DATA_DIR", "./dataset"))
    colab_drive_dir: Path = Path(os.getenv("COLAB_DRIVE_DIR", "/content/drive/MyDrive/dataset_babybrandedshop"))
    gdrive_folder_id: str = os.getenv("GDRIVE_FOLDER_ID", "")
    gdrive_cache_dir: Path = Path("./gdrive_cache_dataset")

    # images
    img_size: tuple = (256, 256)
    batch_size: int = 32
    val_split: float = 0.2
    seed: int = 42

    # model
    latent_dim: int = 128

    # training
    ae_epochs: int = 5
    tuner_max_epochs: int = 12
    stage1_epochs: int = 20
    stage2_epochs: int = 15
    unfreeze_layers: int = 6

    # outputs (models, plots, summary)
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", "./outputs"))

    @property
    def img_shape(self):
        return self.img_size + (3,)
