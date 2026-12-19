"""Lokasi file dan pengaturan dari environment variable / file .env."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "outputs"
MODEL_DIR = ROOT / "models"

FILE_OMZET = DATA_DIR / "omzet_harian.csv"
FILE_TRANSAKSI = DATA_DIR / "transaksi_bersih.csv"
FILE_EXCEL = DATA_DIR / "dataset_ayam_klenger.xlsx"


def muat_env(path: Path = ROOT / ".env") -> None:
    """Baca file .env (jika ada) ke environment tanpa library tambahan."""
    if path.exists():
        for baris in path.read_text(encoding="utf-8").splitlines():
            if "=" in baris and not baris.lstrip().startswith("#"):
                k, v = baris.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


muat_env()
MODEL_PATH = Path(os.getenv("MODEL_PATH", MODEL_DIR / "forecast_model.joblib"))
DATA_LATIH = Path(os.getenv("DATA_LATIH", FILE_OMZET))
API_TOKEN = os.getenv("API_TOKEN") or None
