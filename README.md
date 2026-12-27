# Klasifikasi Kesehatan Koloni Lebah Madu Berbasis Web Menggunakan ResNet50 dan MobileNetV2 dengan Explainable AI (Grad-CAM)

Final Exam (UAP) Machine Learning, Laboratorium Informatika, Universitas Muhammadiyah Malang.

## Project Description
**Latar belakang:** Gangguan seperti tungau varroa, kumbang sarang, dan semut mengancam koloni lebah madu, sedangkan pemeriksaan manual memakan waktu.

**Tujuan:** Membandingkan ResNet50 dan MobileNetV2 untuk klasifikasi kondisi lebah, serta menyediakan aplikasi web dengan penjelasan visual Grad-CAM.
**Dataset:** [The BeeImage Dataset (Kaggle)](https://www.kaggle.com/datasets/jenny18/honey-bee-annotated-images), 5.172 gambar, label dari kolom `health`.

| Kelas | Total | Train | Val | Test |
|---|---|---|---|---|
| healthy | 3384 | 2369 | 508 | 507 |
| few varrao, hive beetles | 579 | 405 | 87 | 87 |
| Varroa, Small Hive Beetles | 472 | 330 | 71 | 71 |
| ant problems | 457 | 320 | 68 | 69 |
| hive being robbed | 251 | 176 | 37 | 38 |
| missing queen | 29 | 20 | 5 | 4 |
| **Total** | **5172** | **3620** | **776** | **776** |

![Distribusi kelas](outputs/distribusi_kelas.png)

## Installation Steps
Dataset tidak disertakan. Untuk menjalankan web saja, langkah 3 bisa dilewati.

1. Clone dan buat virtual environment (perintah Windows):
   ```
   git clone https://github.com/bayuajibagaskara/Klasifikasi-Kesehatan-Koloni-Lebah-Madu.git
   cd Klasifikasi-Kesehatan-Koloni-Lebah-Madu
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Pasang library (PyTorch versi CPU):
   ```
   pip install -r requirements.txt
   ```
3. Untuk training ulang: unduh dataset, letakkan `bee_data.csv` dan folder `bee_imgs` di `data/`, pasang `ipykernel` serta PyTorch versi CUDA (lihat pytorch.org), lalu jalankan notebook `01`, `02`, `03` berurutan.
4. Jalankan web:
   ```
   python dashboard/server.py
   ```
   Buka `http://127.0.0.1:5000`.

## Model Description
Transfer learning dengan bobot pretrained ImageNet; lapisan akhir diganti menjadi 6 kelas.

| Pengaturan | Nilai |
|---|---|
| Input | padding menjadi persegi, resize 224×224, normalisasi ImageNet |
| Augmentasi (train, saat training) | flip horizontal/vertikal, rotasi 20°, color jitter 0,15 |
| Class imbalance | weighted cross-entropy (bobot akar kuadrat dari invers frekuensi) |
| Tahap 1 | hanya head, 3 epoch, AdamW lr 1e-3 |
| Tahap 2 | fine-tuning semua lapisan, maks. 12 epoch, lr 1e-4, early stopping (patience 4) |
| Batch size | 16 |
| Pemilihan model | macro F1 validasi terbaik |

## Results and Analysis
Evaluasi pada 776 data test.

| Model | Accuracy | Macro F1 | Weighted F1 | Parameter | Ukuran | Inferensi CPU |
|---|---|---|---|---|---|---|
| ResNet50 | 97,42% | 96,04% | 97,41% | 23,5 juta | 94,4 MB | 45,4 ms |
| MobileNetV2 | 97,04% | 92,99% | 97,03% | 2,2 juta | 9,2 MB | 13,4 ms |

| Recall per kelas | ResNet50 | MobileNetV2 |
|---|---|---|
| healthy | 99,8% | 99,4% |
| few varrao, hive beetles | 85,1% | 95,4% |
| Varroa, Small Hive Beetles | 91,5% | 78,9% |
| ant problems | 100% | 100% |
| hive being robbed | 100% | 100% |
| missing queen (4 gambar) | 100% | 75% |

![Confusion matrix](outputs/confusion_matrix.png)
![Kurva training](outputs/kurva_training.png)

### Analisis trade-off
- Accuracy hampir setara (selisih 0,38 poin, sekitar 3 gambar).
- Sebagian besar kesalahan terjadi antara dua kelas varroa/beetles.
- Selisih macro F1 sebagian besar berasal dari satu gambar `missing queen`.
- MobileNetV2 sekitar 10 kali lebih kecil dan 3,4 kali lebih cepat, sehingga dipakai sebagai model default di web.

### Explainable AI (Grad-CAM)
![Grad-CAM per kelas](outputs/gradcam_per_kelas.png)
![Grad-CAM pada kesalahan](outputs/gradcam_salah.png)

### Keterbatasan
- Split acak per gambar: gambar dari sesi yang sama bisa berada di train dan test, sehingga skor bisa terlalu optimistis.
- Foto dari luar dataset (misalnya internet) belum diuji secara terukur dan bisa salah ditebak.
- Model selalu memilih satu dari 6 kelas dan bukan alat diagnosis koloni.

## Live Demo
Coba online: https://lebah-madu-bayu.streamlit.app

Live demo memakai Streamlit (`app.py`). Custom web utama berbasis Flask ada di folder `dashboard` dan dijalankan secara lokal. Jika aplikasi sedang tidur, klik tombol untuk membangunkannya dan tunggu sebentar.
