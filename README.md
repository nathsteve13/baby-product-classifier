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

## 9. Troubleshooting

- **`nvidia-smi` OK tetapi TensorFlow tidak melihat GPU (`GPUs: []`)**

  1. Pastikan kamu menjalankan Python dari **venv** ini (lihat prompt `(.venv)`).
  2. Coba TensorFlow versi stabil untuk GPU:
     ```bash
     pip install --upgrade "tensorflow==2.16.*"
     ```
  3. Jika tetap tidak terbaca, koordinasi dengan admin lab (beberapa instalasi butuh CUDA runtime tertentu di host).

- **VRAM cepat penuh / OOM**

  - Pastikan snippet **allow_growth** diaktifkan (lihat Bagian 7).
  - Kecilkan `BATCH_SIZE`.
  - Kurangi augmentasi berat atau ukuran gambar.

- **Dataset tidak terbaca / struktur salah**
  - Pastikan struktur folder per kelas: `DATA_DIR/<nama_kelas>/*.jpg|png`.
  - Tidak boleh ada gambar langsung di root `DATA_DIR` (harus di subfolder kelas).

---
