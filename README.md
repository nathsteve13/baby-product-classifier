# Hybrid Autoencoder + CNN — Lokal/Colab + Google Drive Sync + Keras Tuner (LR)

Dokumen ini adalah **panduan langkah demi langkah** untuk men-**clone** proyek dari GitHub, menyiapkan **Python virtual environment (venv)** yang **terisolasi**, **mengaktifkan GPU**, dan menjalankan notebook **`ta_model_local_tuner.ipynb`** di **Jupyter**. Bahasa dibuat akademis namun mudah dipahami untuk kebutuhan skripsi S1.

---

## 1. Clone Repository dari GitHub

```bash
# Clone repo
git clone https://github.com/nathsteve13/tugas-akhir.git
cd tugas-akhir
```

---

## 2. Buat dan Aktifkan Virtual Environment (venv)

> venv memastikan paket Python untuk proyek ini **tidak bentrok** dengan paket sistem atau pengguna lain (karena ini komputer bersama).

```bash
python -m venv .venv
.\.venv\Scripts\Activate
# prompt berubah, misal: (.venv)
```

**Upgrade pip & pasang paket inti:**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Daftarkan kernel Jupyter untuk venv ini:**

```bash
python -m ipykernel install --user --name "tugas-akhir" --display-name "Python tugas-akhir"
```

> Catatan: Perintah di atas menggunakan Linux (Ubuntu). Untuk Windows, disarankan **WSL2 + Ubuntu**. Lihat bagian _Windows/WSL2_ di bawah.

---

## 3. Verifikasi GPU (NVIDIA)

### 3.1. Cek driver GPU

```bash
nvidia-smi
```

- Jika muncul tabel (nama GPU, versi driver, total mem ~25 GB), driver siap.
- Jika error/command not found → hubungi admin lab.

### 3.2. Cek dari TensorFlow (di dalam venv aktif)

```bash
python - << 'PY'
import tensorflow as tf
print("TF version:", tf.__version__)
print("GPUs:", tf.config.list_physical_devices('GPU'))
PY

python -c "import tensorflow as tf; print('TF version:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"

```

- Jika list GPU **tidak kosong** → TensorFlow mendeteksi GPU ✅
- Jika kosong → lihat **Troubleshooting**.

---

## 4. Struktur Proyek (ringkas)

```
ta-hybrid/
├─ .venv/                      # virtual environment (dibuat lokal)
├─ ta_model_local_tuner.ipynb  # notebook utama (lokal/Colab + GDrive sync + tuner LR)
├─ training_summary.json       # (akan muncul seusai training)
├─ kt_tuning/                  # folder hasil Keras Tuner (akan terbentuk saat tuning)
├─ gdrive_cache_dataset/       # cache dataset jika pakai GDRIVE_SYNC
├─ README.md                   # file panduan (dokumen ini)
└─ ...
```

---

## 5. Pilihan Sumber Dataset

Notebook mendukung 3 mode **DATA_SOURCE**:

- `LOCAL` → pakai folder lokal.
- `COLAB_DRIVE` → mount Google Drive (khusus **Colab**).
- `GDRIVE_SYNC` → **sinkronisasi** folder Google Drive ke lokal (via **PyDrive2**) — cocok untuk **Jupyter lokal** di lab.

Buka notebook **`ta_model_local_tuner.ipynb`** lalu ubah cell **Konfigurasi data & mode**:

```python
DATA_SOURCE = "LOCAL"     # opsi: "LOCAL" | "COLAB_DRIVE" | "GDRIVE_SYNC"

LOCAL_DATA_DIR   = r"./dataset_bayi"         # jika LOCAL, isi path dataset lokal
COLAB_DRIVE_DIR  = "/content/drive/MyDrive/datasets/dataset_bayi"  # jika COLAB_DRIVE
GDRIVE_FOLDER_ID = ""       # jika GDRIVE_SYNC, isi ID folder Google Drive yang berisi subfolder kelas
```

### 5.1. GDRIVE_SYNC (Jupyter lokal)

1. Siapkan `client_secrets.json` (Google OAuth) dari Google Cloud Console → taruh di root proyek (`ta-hybrid/`).
2. Isi `GDRIVE_FOLDER_ID` (lihat URL folder Drive → bagian setelah `folders/`).
3. Jalankan notebook. Pertama kali akan muncul proses login browser. Dataset akan tersalin ke `./gdrive_cache_dataset`.

> Keuntungan GDRIVE_SYNC: tidak perlu “mount” Drive di lab; dataset disalin lokal untuk training stabil & cepat.

---

## 6. Jalankan Jupyter & Pilih Kernel venv

```bash
# Pastikan di folder proyek & venv aktif
cd ~/projects/ta-hybrid
source .venv/bin/activate

# Jalankan Jupyter
jupyter lab
# atau: jupyter notebook
```

Di UI Jupyter:

- **Kernel → Change Kernel → "Python (ta-hybrid)"**

---

## 7. Konfigurasi GPU Ramah Lingkungan (Shared Lab)

Tambahkan **sel paling atas** di notebook (sebelum membuat dataset/model):

```python
import os
os.environ["TF_FORCE_GPU_ALLOW_GROWTH"] = "true"  # TF tidak menghabiskan semua VRAM

import tensorflow as tf

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        # (Opsional) batasi ke satu GPU
        tf.config.set_visible_devices(gpus[0], 'GPU')

        # (Opsional) mixed precision untuk akselerasi (butuh GPU RTX/Ampere+)
        from tensorflow.keras import mixed_precision
        mixed_precision.set_global_policy('mixed_float16')
        print("Mixed precision ON")
    except Exception as e:
        print("GPU config warning:", e)
else:
    print("Tidak ada GPU terdeteksi, training akan menggunakan CPU.")
```

**Tips hemat VRAM & adil di mesin bersama:**

- Gunakan `BATCH_SIZE` **konservatif** (16–32).
- Gunakan callback `ModelCheckpoint` + `EarlyStopping` di training.
- Hindari menjalankan beberapa proses training paralel.

---

## 8. Jalankan Pipeline di Notebook

1. Set **DATA_SOURCE** dan path sesuai kebutuhan.
2. Jalankan sel **Autoencoder (pre-train)** untuk belajar representasi laten.
3. Jalankan **Keras Tuner** untuk mencari **learning rate** terbaik (dan beberapa knob kecil).
4. Jalankan **Training Stage-1** (encoder beku).
5. Jalankan **Fine-tune Stage-2** (unfreeze sebagian encoder, LR lebih kecil).
6. Cek **`training_summary.json`** dan model `.keras` hasil `ModelCheckpoint`.

> Notebook akan membuat folder `kt_tuning/` untuk hasil pencarian hyperparameter dan menyimpan ringkasan hasil evaluasi ke `training_summary.json` — materi ini bisa dipakai untuk Bab Hasil & Pembahasan.

---

## 9. Windows: Setup dengan WSL2 (Recommended untuk GPU)

WSL2 memberikan **performa GPU terbaik** di Windows untuk TensorFlow dengan setup yang lebih mudah.

### 9.1. Install WSL2 Ubuntu

```bash
# PowerShell (Admin)
wsl --install -d Ubuntu-22.04

# Restart komputer jika diminta
# Buka Ubuntu dari Start Menu
```

### 9.2. Install Python di WSL2

```bash
# Update packages
sudo apt update && sudo apt upgrade -y

# Cek versi Python yang tersedia
python3 --version
# Ubuntu 22.04: Python 3.10.x
# Ubuntu 24.04: Python 3.12.x

# Install venv, pip, dan tools development
# Untuk Ubuntu 24.04 dengan Python 3.12:
sudo apt install python3.12-venv python3-pip python3-dev git -y

# Untuk Ubuntu 22.04 dengan Python 3.10:
# sudo apt install python3.10-venv python3-pip python3-dev git -y

# Atau gunakan package generic (otomatis detect versi):
# sudo apt install python3-venv python3-pip python3-dev git -y

# (Opsional) Install Python 3.11 jika diperlukan versi spesifik
# sudo add-apt-repository ppa:deadsnakes/ppa -y
# sudo apt update
# sudo apt install python3.11 python3.11-venv python3.11-dev -y
# curl -sS https://bootstrap.pypa.io/get-pip.py | sudo python3.11

# Set default python (opsional, untuk membuat alias 'python')
sudo update-alternatives --install /usr/bin/python python /usr/bin/python3 1

# Verifikasi
python --version
# Output: Python 3.10.x atau 3.12.x
```

### 9.3. Clone & Setup Proyek

```bash
# Clone ke home directory WSL2 (lebih cepat dari /mnt/c/)
cd ~
git clone https://github.com/nathsteve13/tugas-akhir.git
cd tugas-akhir

# Atau jika sudah ada di /mnt/c/, gunakan path tersebut
# cd /mnt/c/users/natha/tugas_akhir

# Buat venv dengan Python default sistem
python3 -m venv .venv
source .venv/bin/activate

# Atau pakai Python 3.11 spesifik jika sudah install dari PPA
# python3.11 -m venv .venv
# source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r codebase/requirements.txt

# Install TensorFlow GPU (include CUDA otomatis!)
pip install tensorflow[and-cuda]==2.16.2
```

### 9.4. Verifikasi GPU

```bash
# Cek NVIDIA driver
nvidia-smi

# Cek TensorFlow GPU
python -c "import tensorflow as tf; print('TF:', tf.__version__); print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

**Expected output:**

```
TF: 2.16.2
GPUs: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### 9.5. Jalankan Jupyter Lab

```bash
# Di WSL2
source .venv/bin/activate
cd ~/tugas-akhir/codebase/src

jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

**Buka browser Windows:**

- Copy link yang muncul di terminal (misal: `http://127.0.0.1:8888/lab?token=...`)
- Paste di browser Windows

### 9.6. Register Jupyter Kernel

```bash
# Di venv WSL2
python -m ipykernel install --user --name tugas-akhir-wsl --display-name "Python (TA WSL2)"
```

Di Jupyter Lab:

- **Kernel → Change Kernel → "Python (TA WSL2)"**

### 9.7. Transfer Dataset ke WSL2 (Opsional)

Untuk performa terbaik, copy dataset ke WSL2 filesystem:

```bash
# Copy dari Windows ke WSL2
cp -r /mnt/c/users/natha/tugas_akhir/dataset_bayi ~/tugas-akhir/

# Update path di notebook:
# DATA_SOURCE = "LOCAL"
# LOCAL_DATA_DIR = r"/home/<username>/tugas-akhir/dataset_bayi"
```

### 9.8. Perbandingan: Windows Native vs WSL2

| Aspek              | Windows Native                           | WSL2                                          |
| ------------------ | ---------------------------------------- | --------------------------------------------- |
| **GPU Setup**      | Manual install CUDA + cuDNN (~30-60 min) | Otomatis via `tensorflow[and-cuda]` (~10 min) |
| **Performa GPU**   | ⭐⭐⭐                                   | ⭐⭐⭐⭐⭐                                    |
| **Performa I/O**   | ⭐⭐⭐⭐ (jika dataset di C:\)           | ⭐⭐⭐⭐⭐ (jika dataset di ~/)               |
| **Stabilitas**     | ⚠️ DLL conflicts                         | ✅ Isolated environment                       |
| **Kompatibilitas** | TensorFlow 2.10-2.16                     | TensorFlow 2.10-2.18+                         |

**Rekomendasi:** Gunakan **WSL2** untuk development & training.

---

## 10. Troubleshooting

- **`nvidia-smi` OK tetapi TensorFlow tidak melihat GPU (`GPUs: []`)**

  **Di Windows Native:**

  1. Pastikan kamu menjalankan Python dari **venv** ini (lihat prompt `(.venv)`).
  2. Install CUDA Toolkit 12.3 + cuDNN 8.9:
     - CUDA: https://developer.nvidia.com/cuda-12-3-0-download-archive
     - cuDNN: https://developer.nvidia.com/rdp/cudnn-archive
  3. Set environment variable:
     ```powershell
     # PowerShell (Admin)
     [Environment]::SetEnvironmentVariable("CUDA_PATH", "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3", "Machine")
     ```
  4. Reinstall TensorFlow:
     ```bash
     pip uninstall tensorflow
     pip install tensorflow==2.16.2
     ```

  **Di WSL2:**

  1. Pastikan NVIDIA driver Windows sudah terinstall (cek `nvidia-smi` di Windows)
  2. Restart WSL2:
     ```bash
     # PowerShell
     wsl --shutdown
     wsl
     ```
  3. Reinstall TensorFlow:
     ```bash
     pip install --upgrade tensorflow[and-cuda]==2.16.2
     ```

- **VRAM cepat penuh / OOM**

  - Pastikan snippet **allow_growth** diaktifkan (lihat Bagian 7).
  - Kecilkan `BATCH_SIZE` (64 → 32 → 16).
  - Kurangi augmentasi berat atau ukuran gambar.
  - Monitor VRAM:
    ```bash
    # Run di terminal terpisah
    nvidia-smi -l 1
    ```

- **Dataset tidak terbaca / struktur salah**

  - Pastikan struktur folder per kelas: `DATA_DIR/<nama_kelas>/*.jpg|png`.
  - Tidak boleh ada gambar langsung di root `DATA_DIR` (harus di subfolder kelas).
  - Hindari karakter non-ASCII dalam nama file/folder (gunakan `_` bukan spasi).

- **Error UnicodeDecodeError saat load dataset**

  - Ada karakter non-UTF-8 di nama file/folder
  - Rename file dengan karakter aneh:

    ```python
    import os
    import re

    def clean_filename(filename):
        cleaned = re.sub(r'[^\w\s.-]', '', filename, flags=re.ASCII)
        cleaned = re.sub(r'\s+', '_', cleaned)
        return cleaned.strip()
    ```

- **Training lambat di WSL2**
  - Pindahkan dataset dari `/mnt/c/` ke `~/` (WSL2 native filesystem)
  - Enable caching:
    ```python
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    ```

---
