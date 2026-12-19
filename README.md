# UMKM Forecast & GenAI Service

Layanan AI untuk dashboard arus kas UMKM. Layanan ini menyediakan **forecast omzet harian 7 hari ke depan** berbasis machine learning dan **insight dashboard otomatis** berbasis Generative AI. Keduanya disajikan melalui REST API (FastAPI).

## Daftar Isi

1. [Latar Belakang dan Permasalahan](#latar-belakang-dan-permasalahan)
2. [Fitur](#fitur)
3. [Struktur Repositori](#struktur-repositori)
4. [Instalasi](#instalasi)
5. [Penggunaan](#penggunaan)
6. [Data dan Preprocessing](#data-dan-preprocessing)
7. [Pemodelan dan Evaluasi](#pemodelan-dan-evaluasi)
8. [Insight Generative AI](#insight-generative-ai)
9. [REST API](#rest-api)
10. [Deployment](#deployment)
11. [Sumber Data, Library, dan API](#sumber-data-library-dan-api)
12. [Keterbatasan](#keterbatasan)
13. [Keamanan dan Privasi](#keamanan-dan-privasi)

## Latar Belakang dan Permasalahan

Pemilik UMKM warung makan mencatat penjualan setiap hari, tetapi belum dapat memanfaatkan catatan tersebut untuk mengambil keputusan:

- **Perencanaan stok bahan** masih berdasarkan perkiraan. Akibatnya bahan kurang pada hari ramai atau terbuang pada hari sepi.
- **Perencanaan arus kas** sulit dilakukan karena omzet periode berikutnya tidak diketahui.
- **Dashboard memuat banyak angka dan grafik.** Pemilik membutuhkan ringkasan singkat: apakah omzet naik atau turun, menu apa yang paling laku, kapan pembeli paling ramai, dan hal apa yang perlu diperhatikan.

## Fitur

| Fitur | Deskripsi | Teknologi |
|---|---|---|
| Forecast omzet | Prediksi omzet harian 7 hari ke depan beserta rentang 80% | scikit-learn, LightGBM, XGBoost |
| Insight dashboard | Ringkasan 3–4 kalimat: tren omzet, menu terlaris, jam ramai, pembayaran QRIS, laba kotor, hari tidak wajar | Gemini API dengan validasi angka dan cadangan template |
| REST API | Endpoint forecast, insight, informasi model, dan latih ulang | FastAPI, Uvicorn |

## Struktur Repositori

```
umkm-forecast-genai/
├── umkm_ai/                    # paket Python utama
│   ├── config.py               # lokasi file dan environment variable
│   ├── data.py                 # pembacaan data dan preprocessing
│   ├── forecasting.py          # fitur, evaluasi, pemilihan model, prediksi
│   ├── insight.py              # fakta dashboard, prompt, validasi, Gemini API
│   └── api.py                  # REST API (FastAPI)
├── data/raw/                   # dataset dari tim Data Science
├── docs/api_integration.md     # panduan integrasi untuk tim Full-stack
├── examples/                   # contoh body request API
├── models/                     # model hasil pelatihan (dibuat otomatis)
├── notebooks/
│   ├── 01_forecasting.ipynb
│   └── 02_genai_insight.ipynb
├── outputs/                    # hasil pipeline (dibuat otomatis)
├── scripts/
│   ├── run_pipeline.py         # pelatihan, evaluasi, forecast, dan insight
│   └── check_privacy.py        # pemeriksaan data sensitif sebelum push
├── tests/                      # unit test (pytest)
├── Dockerfile
├── pyproject.toml
└── requirements.txt
```

## Instalasi

Membutuhkan Python 3.10 atau lebih baru.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Untuk mengaktifkan Gemini, salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` (gratis melalui Google AI Studio). Tanpa key, insight tetap dibuat dari template.

## Penggunaan

| Tujuan | Perintah |
|---|---|
| Melatih, mengevaluasi, dan menyimpan model | `python scripts/run_pipeline.py` |
| Menggunakan sumber data lain | `python scripts/run_pipeline.py --data data/raw/dataset_ayam_klenger.xlsx` |
| Menjalankan API | `uvicorn umkm_ai.api:app --reload` lalu buka `http://127.0.0.1:8000/docs` |
| Menjalankan unit test | `pytest` |
| Eksplorasi | `notebooks/01_forecasting.ipynb`, `notebooks/02_genai_insight.ipynb` |

Pipeline menghasilkan `outputs/model_comparison.csv`, `outputs/forecast_7_days.csv`, `outputs/dashboard_insight.txt`, dan `models/forecast_model.joblib`.

## Data dan Preprocessing

| File | Isi | Penggunaan |
|---|---|---|
| `omzet_harian.csv` | Omzet per hari, Desember 2023 – Desember 2026 (878 hari) | Pelatihan dan evaluasi forecast, insight |
| `transaksi_bersih.csv` | Item terjual per transaksi, Mei – November 2026 (1.802 baris) | Insight: menu, jam, metode pembayaran |
| `dataset_ayam_klenger.xlsx` | Master menu, transaksi, dan ringkasan 180 hari | Sumber alternatif untuk insight |

Tahapan preprocessing:

1. **Standardisasi skema.** Nama kolom dari CSV, Excel, maupun JSON API diseragamkan. Jenis data (harian atau transaksi) dikenali otomatis dari kolomnya.
2. **Agregasi harian.** Jika hanya tersedia data transaksi, omzet, jumlah transaksi, HPP, dan laba kotor harian dihitung dari transaksi.
3. **Deteksi hari libur.** Hari yang hampir tidak pernah memiliki data (Minggu) ditetapkan sebagai hari libur dan tidak diprediksi.
4. **Penanganan anomali.** Hari dengan omzet di bawah 35% median dikeluarkan dari data latih. Pada dataset ini ada 6 hari, masing-masing Rp28.000.
5. **Tanggal kosong.** Hari tutup dibiarkan kosong. Fitur rata-rata dihitung hanya dari hari yang tersedia.
6. **Rekayasa fitur.** Fitur yang dipakai: hari, tanggal, bulan, tren, rata-rata 7 dan 28 hari, rata-rata hari yang sama selama 4 minggu, dan omzet periode yang sama tahun sebelumnya. Seluruh fitur hanya memakai data minimal 7 hari sebelum tanggal target, sehingga tidak ada kebocoran data untuk horizon 7 hari.
7. **Pembagian data berbasis waktu.** 26 minggu terakhir (Juni – Desember 2026) menjadi data uji. Hyperparameter dipilih dengan `GridSearchCV` dan `TimeSeriesSplit` hanya pada data latih.

## Pemodelan dan Evaluasi

Enam model machine learning dievaluasi dengan data uji dan metrik yang sama.

| Model | MAPE harian | MAE | Bias | MAPE total mingguan |
|---|---:|---:|---:|---:|
| HistGradientBoosting | 13,8% | Rp24.880 | −7,6% | 8,9% |
| LightGBM | 13,8% | Rp24.701 | −6,2% | 8,1% |
| XGBoost | 13,8% | Rp24.648 | −6,7% | 8,3% |
| Random Forest | 14,1% | Rp24.741 | −5,1% | 7,7% |
| Extra Trees | 14,1% | Rp24.942 | −5,9% | 8,3% |
| **Ridge (terpilih)** | **14,9%** | **Rp25.230** | **−1,6%** | **7,4%** |

**Kriteria pemilihan.** Model dengan MAPE terkecil di antara model yang |bias|-nya ≤ 5%. Jika selisih MAPE ≤ 0,5 poin, dipilih model yang paling sederhana.

**Alasan pemilihan Ridge.** Seluruh model memenuhi target MAPE di bawah 20%. Model boosting memiliki MAPE harian sedikit lebih rendah, tetapi prediksinya secara sistematis terlalu rendah 6–8%. Pada perencanaan stok, bias tersebut berisiko menyebabkan kekurangan bahan. Ridge memiliki bias terkecil (−1,6%), error total mingguan terendah (7,4%), serta paling sederhana dan cepat dilatih ulang.

## Insight Generative AI

1. **Perhitungan fakta.** `hitung_fakta()` menghitung seluruh angka dengan Python: omzet 7 hari terakhir dibanding 7 hari sebelumnya, laba kotor, menu terlaris, jam paling ramai, porsi QRIS, hari dengan omzet tidak wajar, dan forecast.
2. **Penyusunan narasi.** Gemini menyusun fakta menjadi 3–4 kalimat dalam bahasa yang mudah dipahami pemilik usaha.
3. **Validasi.** `validasi()` menolak jawaban yang jumlah kalimatnya tidak sesuai atau memuat angka di luar fakta.
4. **Cadangan.** Jika API tidak tersedia atau jawaban ditolak dua kali, insight dibuat dari template.

Data yang dikirim ke Gemini hanya berupa angka ringkasan, bukan data per transaksi.

Contoh keluaran:

> Pada 1–7 Desember 2026 omzet mencapai Rp640.000, turun 35% dibanding 7 hari sebelumnya (Rp980.000), dengan laba kotor Rp279.000 (margin 44%). Pada data transaksi 20–26 November 2026, menu terlaris adalah Paket Hemat - Ayam+Nasi+Lalap+Sambal (17 porsi) dan pembeli paling ramai pukul 11.00–13.00. Omzet sangat rendah pada Sabtu 5 Desember dan Senin 7 Desember (Rp28.000), jadi periksa apakah toko tutup lebih awal atau datanya belum lengkap. Omzet 7 hari ke depan diperkirakan sekitar Rp1.048.000, jadi siapkan stok Paket Hemat - Ayam+Nasi+Lalap+Sambal lebih banyak sebelum pukul 11.00.

## REST API

Model dilatih sekali dan disimpan sebagai `models/forecast_model.joblib`. Back-end dashboard mengambil data terbaru dari database-nya, lalu mengirimkannya ke API dalam format JSON. Tidak ada file yang perlu diunggah.

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | `/health` | Status layanan |
| GET | `/model` | Model aktif dan metrik evaluasinya |
| POST | `/forecast` | Forecast omzet 7 hari ke depan |
| POST | `/insight` | Insight dashboard, fakta, dan forecast |
| POST | `/latih-ulang` | Melatih ulang model dengan riwayat terbaru |

Skema request, contoh, dan alur integrasi dijelaskan di [docs/api_integration.md](docs/api_integration.md). Dokumentasi interaktif tersedia di `/docs` saat API berjalan.

## Deployment

`Dockerfile` melatih model saat proses build, lalu menjalankan API pada port `$PORT` (default 8000). Image ini dapat dijalankan di layanan seperti Render, Railway, atau Google Cloud Run.

| Environment variable | Wajib | Keterangan |
|---|---|---|
| `GEMINI_API_KEY` | Tidak | Mengaktifkan Gemini; tanpa key dipakai template |
| `GEMINI_MODEL` | Tidak | Model Gemini yang dicoba pertama (default `gemini-3.5-flash-lite`) |
| `GEMINI_TIMEOUT` | Tidak | Batas tunggu Gemini dalam detik sebelum mencoba model berikutnya (default 15) |
| `API_TOKEN` | Disarankan | Token yang wajib dikirim pada header `X-API-Key` |
| `MODEL_PATH` | Tidak | Lokasi file model (default `models/forecast_model.joblib`) |

## Sumber Data, Library, dan API

| Item | Sumber | Keterangan |
|---|---|---|
| Dataset (`data/raw/`) | Tim Data Science capstone | Data dummy/simulasi, bukan penjualan aktual |
| Gemini API | Google AI Studio — https://ai.google.dev | Model generatif untuk insight (free tier) |
| pandas, NumPy | https://pandas.pydata.org, https://numpy.org | Pengolahan data |
| scikit-learn | https://scikit-learn.org | Ridge, Random Forest, Extra Trees, HistGradientBoosting, GridSearchCV, TimeSeriesSplit |
| LightGBM | https://lightgbm.readthedocs.io | Model gradient boosting |
| XGBoost | https://xgboost.readthedocs.io | Model gradient boosting |
| FastAPI, Uvicorn | https://fastapi.tiangolo.com, https://www.uvicorn.org | REST API |
| joblib, openpyxl, requests, matplotlib, pytest | https://pypi.org | Penyimpanan model, pembacaan Excel, HTTP, visualisasi, pengujian |

## Keterbatasan

- Seluruh data merupakan data simulasi. Laba yang dihitung adalah laba kotor (omzet − HPP), belum termasuk biaya operasional.
- Ketiga dataset berasal dari simulasi yang berbeda. Angka `omzet_harian.csv` tidak sama dengan data transaksi pada periode yang sama, dan data transaksi berakhir pada 26 November 2026. Karena itu insight menampilkan periode data transaksi secara terpisah. Pada aplikasi nyata, keduanya berasal dari database yang sama.
- Dengan riwayat 180 hari saja (`dataset_ayam_klenger.xlsx`), MAPE harian berada di kisaran 26–31%. Akurasi forecast sangat bergantung pada panjang riwayat data.

## Keamanan dan Privasi

- API key dan token hanya disimpan di `.env` atau environment variable layanan deployment. `.env` tercantum di `.gitignore`.
- Sebelum melakukan push, jalankan:

  ```bash
  python scripts/check_privacy.py --nama "nama_lengkap" "username_perangkat"
  ```

  Skrip ini memeriksa API key, alamat email, nomor telepon, path folder pribadi, dan nama tertentu pada kode, notebook, serta data. Skrip juga memastikan `.env` tidak ikut ter-commit.
