# Setup guide

How I set up the project on the lab computers (Ubuntu or Windows with WSL2, NVIDIA GPU).

## 1. Python environment

You need Python 3.10 to 3.12 (TensorFlow 2.16 does not support 3.13 yet).

```bash
git clone https://github.com/nathsteve13/baby-product-classifier.git
cd baby-product-classifier

python3 -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate

pip install --upgrade pip
pip install -r requirements.txt
```

For GPU on Linux or WSL2, install the CUDA build of TensorFlow instead:

```bash
pip install "tensorflow[and-cuda]==2.16.2"
```

To use the venv in Jupyter:

```bash
python -m ipykernel install --user --name baby-product-classifier
```

## 2. Check the GPU

```bash
nvidia-smi
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

You should see one `PhysicalDevice` with `device_type='GPU'`. An empty list means training will run on the CPU.

## 3. Choose where the dataset comes from

Copy `.env.example` to `.env` and set `DATA_SOURCE`:

| Value | When to use |
|---|---|
| `LOCAL` | The dataset is already on the computer. Set `LOCAL_DATA_DIR`. |
| `COLAB_DRIVE` | Running in Google Colab. Mounts Google Drive and reads `COLAB_DRIVE_DIR`. |
| `GDRIVE_SYNC` | Running locally, but the dataset is in Google Drive. Downloads the folder once into `gdrive_cache_dataset/`. |

For `GDRIVE_SYNC`:

1. Create an OAuth client in Google Cloud Console and save it as `client_secrets.json` in the project root.
2. Put the Drive folder ID in `GDRIVE_FOLDER_ID`. It's the part of the folder URL after `folders/`.
3. The first run opens a browser to log in. After that the token is saved in `credentials.json`.

Both JSON files are in `.gitignore`, so they never get committed.

## 4. Sharing a GPU with other people

On a shared lab machine, stop TensorFlow from taking all the GPU memory. Run this before building any model:

```python
import os
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"

import tensorflow as tf
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
```

Also keep the batch size at 16 to 32, and don't run two trainings at the same time.

## 5. Windows with WSL2

WSL2 is the easiest way to get GPU training on Windows.

```powershell
# PowerShell as admin, then restart if asked
wsl --install -d Ubuntu-22.04
```

Inside Ubuntu:

```bash
sudo apt update && sudo apt install -y python3-venv python3-pip python3-dev git
```

Then follow steps 1 and 2. Clone into the Linux home folder (`~`), not `/mnt/c/`, because it is much faster.

To open Jupyter from the Windows browser:

```bash
jupyter lab --no-browser --ip=0.0.0.0 --port=8888
```

Then open the link with the token that it prints.
