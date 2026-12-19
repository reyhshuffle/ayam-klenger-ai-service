"""REST API (FastAPI) untuk forecast omzet dan insight dashboard.

Back-end dashboard mengirim data terbaru dari database-nya dalam bentuk JSON;
tidak perlu mengirim file Excel/CSV.

    uvicorn umkm_ai.api:app --reload      # lokal, dokumentasi di http://127.0.0.1:8000/docs
"""
from __future__ import annotations

from datetime import date

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from . import __version__, config, data, forecasting as fc, insight


# --------------------------------------------------------------------------- skema JSON
class OmzetHarian(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tanggal: date
    omzet: float
    jumlah_transaksi: int | None = None
    total_hpp: float | None = None
    estimasi_keuntungan: float | None = None


class ItemTransaksi(BaseModel):
    model_config = ConfigDict(extra="ignore")
    tanggal: date
    jam: str | None = Field(None, examples=["12:15"])
    id_transaksi: str | None = None
    menu: str
    kategori: str | None = None
    jumlah: int
    total: float
    total_hpp: float | None = None
    estimasi_keuntungan: float | None = None
    metode_pembayaran: str | None = Field(None, examples=["QRIS"])


class ForecastRequest(BaseModel):
    omzet_harian: list[OmzetHarian] = Field(..., description="Riwayat omzet per hari, disarankan 400 hari terakhir")


class InsightRequest(BaseModel):
    omzet_harian: list[OmzetHarian] | None = Field(None, description="Minimal 14 hari terakhir")
    transaksi: list[ItemTransaksi] | None = Field(None, description="Item terjual, minimal 14 hari terakhir")
    sertakan_forecast: bool = True


# --------------------------------------------------------------------------- model
_artefak: dict | None = None


def artefak() -> dict:
    """Muat model tersimpan; jika belum ada, latih dari config.DATA_LATIH lalu simpan."""
    global _artefak
    if _artefak is None:
        if config.MODEL_PATH.exists():
            _artefak = joblib.load(config.MODEL_PATH)
        else:
            _artefak, _ = fc.latih_dari_data(data.muat(config.DATA_LATIH)["harian"])
            config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(_artefak, config.MODEL_PATH)
    return _artefak


def cek_token(x_api_key: str | None = Header(None)):
    """Jika API_TOKEN diatur, setiap request wajib membawa header X-API-Key yang sama."""
    if config.API_TOKEN and x_api_key != config.API_TOKEN:
        raise HTTPException(401, "X-API-Key salah atau tidak ada")


app = FastAPI(title="UMKM Forecast & GenAI API", version=__version__,
              description="Forecast omzet 7 hari dan insight dashboard berbasis Generative AI.",
              dependencies=[Depends(cek_token)])


def _ke_df(baris: list[BaseModel]) -> pd.DataFrame:
    return pd.DataFrame([b.model_dump(exclude_none=True) for b in baris])


def _forecast(harian: pd.DataFrame) -> pd.DataFrame:
    y, _ = fc.siapkan_deret(harian)
    if y.notna().sum() < 28:
        raise HTTPException(422, "Riwayat omzet terlalu pendek: kirim minimal 28 hari (disarankan 400 hari)")
    return fc.prediksi(artefak(), y)


def _json(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    df["tanggal"] = df["tanggal"].dt.strftime("%Y-%m-%d")
    return df.to_dict(orient="records")


# --------------------------------------------------------------------------- endpoint
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/model")
def info_model():
    a = artefak()
    return {"model": a["nama"], "parameter": a["param"], "metrik_uji": a["metrik_uji"],
            "dilatih_sampai": str(a["dilatih_sampai"].date()), "hari_libur": a.get("info_data", {}).get("hari_libur")}


@app.post("/forecast")
def forecast_omzet(req: ForecastRequest):
    harian = data.standar_harian(_ke_df(req.omzet_harian))
    hasil = _forecast(harian)
    return {"model": artefak()["nama"], "total_7_hari": float(hasil["prediksi"].sum()), "forecast": _json(hasil)}


@app.post("/insight")
def insight_dashboard(req: InsightRequest):
    if not req.omzet_harian and not req.transaksi:
        raise HTTPException(422, "Kirim omzet_harian dan/atau transaksi")
    harian = data.standar_harian(_ke_df(req.omzet_harian)) if req.omzet_harian else None
    trx = data.standar_transaksi(_ke_df(req.transaksi)) if req.transaksi else None
    if harian is None:
        harian = data.harian_dari_transaksi(trx)

    ramalan = None
    if req.sertakan_forecast:
        try:
            ramalan = _forecast(harian)
        except HTTPException:
            ramalan = None  # riwayat terlalu pendek: insight tetap dibuat tanpa forecast
    fakta = insight.hitung_fakta(harian, trx, ramalan)
    hasil = insight.buat_insight(fakta)
    return {**hasil, "fakta": fakta["teks"], "forecast": _json(ramalan) if ramalan is not None else None}


@app.post("/latih-ulang")
def latih_ulang(req: ForecastRequest):
    """Latih ulang model dengan data terbaru dari database (mis. dijadwalkan seminggu sekali)."""
    global _artefak
    harian = data.standar_harian(_ke_df(req.omzet_harian))
    if (harian["tanggal"].max() - harian["tanggal"].min()).days < 365:
        raise HTTPException(422, "Latih ulang butuh riwayat minimal 1 tahun (kirim seluruh riwayat omzet)")
    try:
        _artefak, hasil = fc.latih_dari_data(harian)
    except ValueError as e:
        raise HTTPException(422, str(e))
    config.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(_artefak, config.MODEL_PATH)
    return {"model": _artefak["nama"], "metrik_uji": _artefak["metrik_uji"],
            "perbandingan": hasil["tabel"].reset_index().to_dict(orient="records")}
