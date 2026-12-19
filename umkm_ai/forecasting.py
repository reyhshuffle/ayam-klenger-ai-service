"""Forecast omzet harian 7 hari ke depan dengan model machine learning.

Alur: deret harian bersih -> fitur -> uji beberapa model (split waktu) -> pilih model -> forecast.

Semua fitur lag/rata-rata hanya memakai data minimal 7 hari sebelum tanggal target, sehingga
satu model bisa langsung memprediksi 7 hari ke depan tanpa memakai prediksinya sendiri.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import NAMA_HARI, hari_libur, tandai_anomali

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

H = 7  # horizon forecast (hari)
FITUR = ["hari", "tanggal", "bulan", "tren", "rata_7", "rata_28", "rata_hari_sama", "tahun_lalu"]


# --------------------------------------------------------------------------- data & fitur
def siapkan_deret(harian: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Deret omzet per hari kalender. Hari anomali dan hari libur dibuang (jadi NaN)."""
    s = harian.set_index("tanggal")["omzet"].astype(float).sort_index()
    libur = hari_libur(harian["tanggal"])
    anomali = tandai_anomali(s)
    info = {"hari_libur": [NAMA_HARI[h] for h in libur],
            "tanggal_anomali": [f"{d:%Y-%m-%d}" for d in s.index[anomali]]}
    akhir = s.index.max()  # forecast dimulai sehari setelah tanggal terakhir di file
    s = s[~anomali & ~s.index.dayofweek.isin(libur)]
    y = s.reindex(pd.date_range(s.index.min(), akhir))
    info["libur_idx"] = libur
    return y, info


def buat_fitur(y: pd.Series, awal: pd.Timestamp | None = None) -> pd.DataFrame:
    """`awal` = tanggal acuan fitur tren (disimpan bersama model agar konsisten saat prediksi)."""
    idx = y.index
    awal = idx[0] if awal is None else pd.Timestamp(awal)
    lalu = y.shift(H)
    return pd.DataFrame({
        "hari": idx.dayofweek,
        "tanggal": idx.day,
        "bulan": idx.month,
        "tren": (idx - awal).days / 365,
        "rata_7": lalu.rolling(7, min_periods=3).mean(),
        "rata_28": lalu.rolling(28, min_periods=10).mean(),
        "rata_hari_sama": pd.concat([y.shift(k) for k in (7, 14, 21, 28)], axis=1).mean(axis=1),
        "tahun_lalu": y.shift(364 - H).rolling(14, min_periods=5).mean(),
    }, index=idx)


# --------------------------------------------------------------------------- model
def fitur_tersedia(X: pd.DataFrame) -> list[str]:
    """Fitur yang terisi minimal separuh (mis. 'tahun_lalu' tidak dipakai jika data < 1 tahun)."""
    return [c for c in FITUR if X[c].notna().mean() >= 0.5]


def kandidat_model(fitur: list[str] = FITUR) -> dict:
    """Nama -> (estimator, grid hyperparameter). Urutan = dari yang paling sederhana."""
    impute = lambda m: make_pipeline(SimpleImputer(strategy="median"), m)  # noqa: E731
    ridge = make_pipeline(
        ColumnTransformer([
            ("hari", OneHotEncoder(handle_unknown="ignore"), ["hari"]),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             [c for c in fitur if c != "hari"]),
        ]),
        Ridge(),
    )
    m = {
        "Ridge": (ridge, {"ridge__alpha": [1, 10, 30]}),
        "Random Forest": (impute(RandomForestRegressor(200, random_state=0, n_jobs=-1)),
                          {"randomforestregressor__min_samples_leaf": [10, 20],
                           "randomforestregressor__max_features": [0.5, 1.0]}),
        "Extra Trees": (impute(ExtraTreesRegressor(200, random_state=0, n_jobs=-1)),
                        {"extratreesregressor__min_samples_leaf": [10, 20],
                         "extratreesregressor__max_features": [0.5, 1.0]}),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=0),
                                 {"max_depth": [2, 3], "learning_rate": [0.03, 0.06], "max_iter": [150]}),
    }
    if LGBMRegressor is not None:
        m["LightGBM"] = (LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                       random_state=0, verbose=-1),
                         {"num_leaves": [4, 8], "learning_rate": [0.03, 0.06], "n_estimators": [150]})
    if XGBRegressor is not None:
        m["XGBoost"] = (XGBRegressor(subsample=0.8, colsample_bytree=0.8, random_state=0, n_jobs=-1),
                        {"max_depth": [2, 3], "learning_rate": [0.03, 0.06], "n_estimators": [150]})
    return m


def _tuning(estimator, grid, X, y):
    """Pilih hyperparameter dengan validasi deret waktu (maks. 5 lipatan, tiap lipatan 4 minggu)."""
    n_split = min(5, (len(y) - 56) // 28)
    if n_split < 2:
        raise ValueError(f"Data latih terlalu sedikit ({len(y)} hari), minimal sekitar 120 hari")
    cv = TimeSeriesSplit(n_splits=n_split, test_size=28)
    return GridSearchCV(estimator, grid, cv=cv, scoring="neg_mean_absolute_error").fit(X, y)


# --------------------------------------------------------------------------- evaluasi
def metrik(aktual, prediksi, tanggal) -> dict:
    a, p = np.asarray(aktual, float), np.asarray(prediksi, float)
    galat = p - a
    mingguan = (pd.DataFrame({"a": a, "p": p}, index=pd.DatetimeIndex(tanggal))
                .groupby(pd.Grouper(freq="W-SUN")).sum().query("a > 0"))
    return {
        "MAPE (%)": np.mean(np.abs(galat) / a) * 100,
        "MAE (Rp)": np.mean(np.abs(galat)),
        "RMSE (Rp)": np.sqrt(np.mean(galat ** 2)),
        "Bias (%)": galat.sum() / a.sum() * 100,
        "MAPE total mingguan (%)": np.mean(np.abs(mingguan.p - mingguan.a) / mingguan.a) * 100,
    }


def uji_model(y: pd.Series, hari_uji: int | None = None) -> dict:
    """Latih di data lama, uji di `hari_uji` hari terakhir (default: 25% data terakhir, maks. 26 minggu).
    Return tabel metrik, prediksi, parameter terbaik."""
    hari_uji = hari_uji or min(182, len(y) // 4)
    X = buat_fitur(y)
    ada = y.notna()
    batas = y.index.max() - pd.Timedelta(days=hari_uji - 1)
    latih, uji = ada & (y.index < batas), ada & (y.index >= batas)

    X = X[fitur_tersedia(X[latih])]
    baris, prediksi, param = [], {}, {}
    for nama, (est, grid) in kandidat_model(list(X.columns)).items():
        gs = _tuning(est, grid, X[latih], y[latih])
        prediksi[nama] = gs.predict(X[uji])
        param[nama] = gs.best_params_
        baris.append({"Model": nama, **metrik(y[uji], prediksi[nama], y.index[uji])})

    tabel = pd.DataFrame(baris).set_index("Model").round(1).sort_values("MAPE (%)")
    return {"tabel": tabel, "prediksi": pd.DataFrame(prediksi, index=y.index[uji]),
            "aktual": y[uji], "param": param, "mulai_uji": batas}


def pilih_model(tabel: pd.DataFrame, maks_bias: float = 5.0, toleransi: float = 0.5) -> str:
    """MAPE terkecil di antara model yang bias-nya wajar. Jika selisih MAPE <= toleransi,
    pilih model yang lebih sederhana (urutan di kandidat_model)."""
    layak = tabel[tabel["Bias (%)"].abs() <= maks_bias]
    layak = layak if len(layak) else tabel
    setara = layak[layak["MAPE (%)"] <= layak["MAPE (%)"].min() + toleransi].index
    urutan = list(kandidat_model())
    return min(setara, key=urutan.index)


# --------------------------------------------------------------------------- forecast
def latih_final(y: pd.Series, nama_model: str, libur: list[int], hasil_uji: dict | None = None) -> dict:
    """Latih ulang model terpilih dengan semua data. Return artefak yang bisa disimpan (joblib)."""
    X = buat_fitur(y)
    ada = y.notna()
    fitur = fitur_tersedia(X[ada])
    est, grid = kandidat_model(fitur)[nama_model]
    gs = _tuning(est, grid, X.loc[ada, fitur], y[ada])
    interval = None
    if hasil_uji is not None:  # rentang 80% dari galat relatif saat uji
        rel = (hasil_uji["prediksi"][nama_model] / hasil_uji["aktual"] - 1).dropna()
        interval = tuple(float(q) for q in np.quantile(rel, [0.1, 0.9]))
    return {"model": gs.best_estimator_, "nama": nama_model, "param": gs.best_params_, "fitur": fitur,
            "awal": y.index[0], "libur": libur, "interval": interval,
            "dilatih_sampai": y.index.max(), "metrik_uji": None if hasil_uji is None
            else hasil_uji["tabel"].loc[nama_model].to_dict()}


def prediksi(artefak: dict, y: pd.Series) -> pd.DataFrame:
    """Prediksi 7 hari setelah tanggal terakhir di `y` (riwayat omzet terbaru)."""
    depan = pd.date_range(y.index.max() + pd.Timedelta(days=1), periods=H)
    y_ext = y.reindex(y.index.union(depan))
    p = artefak["model"].predict(buat_fitur(y_ext, artefak["awal"]).loc[depan, artefak["fitur"]])

    hasil = pd.DataFrame({"tanggal": depan, "hari": [NAMA_HARI[d.dayofweek] for d in depan],
                          "prediksi": p.round(-3)})
    if artefak.get("interval"):
        bawah, atas = artefak["interval"]
        hasil["batas_bawah"] = (p * (1 + bawah)).round(-3)
        hasil["batas_atas"] = (p * (1 + atas)).round(-3)
    tutup = hasil["tanggal"].dt.dayofweek.isin(artefak["libur"])
    hasil.loc[tutup, [c for c in hasil.columns if c not in ("tanggal", "hari")]] = 0
    hasil["status"] = np.where(tutup, "libur", "buka")
    return hasil


def forecast(y: pd.Series, nama_model: str, libur: list[int], hasil_uji: dict | None = None) -> pd.DataFrame:
    """Latih ulang model terpilih dengan semua data, lalu prediksi 7 hari setelah tanggal terakhir."""
    return prediksi(latih_final(y, nama_model, libur, hasil_uji), y)


def latih_dari_data(harian: pd.DataFrame) -> tuple[dict, dict]:
    """Seluruh alur latih: bersihkan data -> uji semua model -> pilih -> latih ulang. Return (artefak, hasil_uji)."""
    y, info = siapkan_deret(harian)
    hasil = uji_model(y)
    terpilih = pilih_model(hasil["tabel"])
    artefak = latih_final(y, terpilih, info["libur_idx"], hasil)
    artefak["info_data"] = {k: v for k, v in info.items() if k != "libur_idx"}
    return artefak, hasil
