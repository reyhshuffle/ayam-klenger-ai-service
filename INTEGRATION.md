# AI Service Integration Guide — Ayam Klenger

## Overview

Layanan REST API FastAPI untuk prediksi omzet 7 hari (model Ridge Regression) dan business insight menggunakan Gemini API. Repository ini merupakan versi serving ringan; model sudah dilatih dan tidak perlu training ulang. Pengujian lokal endpoint utama telah berhasil dilakukan.

## 1. Installation (Windows CMD)

Python 3.13 (diuji pada 3.13.15) dan Git diperlukan. Pastikan akun GitHub telah memiliki akses ke repository private.

Jalankan perintah satu per satu:

```cmd
git clone https://github.com/reyhshuffle/ayam-klenger-ai-service.git
cd ayam-klenger-ai-service
py -3.13 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## 2. Environment variables

Buat file `.env` di root repository dengan nilai yang telah disepakati tim:

```dotenv
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
API_TOKEN=your_secret_token
```

Ganti placeholder sebelum menjalankan aplikasi. Jangan commit file .env atau menaruh token di frontend. API token bisa dibuat dengan `python -c "import secrets; print(secrets.token_urlsafe(32))"`.

## 3. Run API

```cmd
python -m uvicorn umkm_ai.api:app --host 127.0.0.1 --port 8001
```

- Base URL: http://127.0.0.1:8001
- Swagger UI: http://127.0.0.1:8001/docs

Biarkan terminal berjalan. Di Swagger UI, pilih GET /health, Try it out, isi x-api-key dengan API_TOKEN, lalu Execute. Respons yang diharapkan: HTTP 200 dan {"status":"ok"}. Tanpa token, request harus mendapatkan HTTP 401 jika API_TOKEN sudah diatur.

## 4. Endpoints

| Method | Endpoint | Fungsi |
|---|---|---|
| GET | /health | Health check |
| GET | /model | Model dan metrik evaluasi |
| POST | /forecast | Forecast omzet 7 hari |
| POST | /insight | Generative AI business insight |

Endpoint /latih-ulang tidak digunakan pada versi serving ini.

Untuk seluruh endpoint, kirim API_TOKEN melalui header X-API-Key.

### POST /forecast

Body JSON menggunakan field omzet_harian berupa array. Setiap observasi membutuhkan tanggal (YYYY-MM-DD) dan omzet (number). Contoh bentuk satu record:

```json
{
  "omzet_harian": [
    {"tanggal": "2026-12-07", "omzet": 185000}
  ]
}
```

Contoh tersebut hanya menunjukkan format; forecast membutuhkan minimal 28 observasi valid setelah preprocessing, disarankan 400 hari. Kirim riwayat omzet teragregasi per tanggal dari database. Respons memuat model, total_7_hari dan forecast (tanggal, hari, prediksi, batas_bawah, batas_atas, status). Prediksi dimulai setelah tanggal terakhir input, bukan berdasarkan tanggal komputer.

### POST /insight

Body dapat berisi omzet_harian dan/atau transaksi, serta sertakan_forecast (boolean, default true). Disarankan minimal 14 hari riwayat. Contoh format transaksi:

```json
{
  "transaksi": [
    {
      "tanggal": "2026-11-26",
      "jam": "12:15",
      "id_transaksi": "TRX001",
      "menu": "Paket Hemat",
      "jumlah": 2,
      "total": 30000,
      "metode_pembayaran": "QRIS"
    }
  ],
  "sertakan_forecast": false
}
```

Contoh di atas hanya menjelaskan skema; gunakan riwayat yang cukup untuk perbandingan mingguan. Respons berisi insight, sumber, catatan, fakta, dan forecast (bisa null). Field sumber menunjukkan apakah hasil berasal dari Gemini atau template fallback.

## 5. Integrasi Express.js

Simpan konfigurasi di .env milik backend Express:

```dotenv
AI_BASE_URL=http://127.0.0.1:8001
AI_API_TOKEN=your_secret_token
```

AI_API_TOKEN harus sama dengan API_TOKEN layanan FastAPI. Jalankan contoh pada backend (Node.js dengan fetch tersedia), bukan browser/frontend.

```javascript
async function callAI(endpoint, payload) {
  const response = await fetch(
    `${process.env.AI_BASE_URL}/${endpoint}`,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": process.env.AI_API_TOKEN
      },
      body: JSON.stringify(payload)
    }
  );
  if (!response.ok) {
    throw new Error(`AI API error: ${response.status}`);
  }
  return await response.json();
}

async function getForecast(omzetHarian) {
  return callAI("forecast", { omzet_harian: omzetHarian });
}

async function getInsight(omzetHarian, transaksi) {
  return callAI("insight", {
    omzet_harian: omzetHarian,
    transaksi,
    sertakan_forecast: true
  });
}
```

## 6. Notes

- Dataset dan angka evaluasi pengembangan bersifat simulasi.
- Model tersedia di models/forecast_model.joblib.
- Versi serving tidak menyertakan dataset mentah, notebook, atau pipeline training; eksperimen model tetap ada pada proyek AI asli.
- Jika Gemini tidak tersedia, API dapat menghasilkan insight dari template cadangan. Cek field sumber sebelum menyatakan hasil berasal dari Gemini.
- Hindari pemanggilan Gemini berulang yang dapat menghabiskan kuota.
- API berjalan lokal pada komputer yang sama dengan Express. Akses API online dan integrasi dashboard end-to-end belum diverifikasi.
