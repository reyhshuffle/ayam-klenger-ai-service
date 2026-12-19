"""Membaca data penjualan dari CSV atau Excel ke dua tabel standar.

- harian    : satu baris per tanggal (tanggal, omzet, opsional jumlah_transaksi, total_hpp, estimasi_keuntungan)
- transaksi : satu baris per item terjual (tanggal, jam, id_transaksi, menu, kategori, jumlah, total, ...)

Format file dikenali dari nama kolomnya, jadi file mana pun (omzet_harian.csv,
transaksi_bersih.csv, atau Dataset_AyamKlenger.xlsx) bisa dipakai.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

# Nama kolom dari berbagai sumber -> nama standar
_ALIAS = {
    "waktu": "jam",
    "nama_menu": "menu",
    "harga_satuan": "harga",
    "subtotal": "total",
    "estimasi_hpp_satuan": "hpp_satuan",
    "estimasi_keuntungan_kotor": "estimasi_keuntungan",
    "jumlah_item_terjual": "jumlah_item",
}


def _rapikan_kolom(df: pd.DataFrame) -> pd.DataFrame:
    kolom = {}
    for c in df.columns:
        k = str(c).strip().lower().replace(" ", "_")
        k = k.removesuffix("_rp")
        kolom[c] = _ALIAS.get(k, k)
    return df.rename(columns=kolom)


def _jenis(df: pd.DataFrame) -> str | None:
    kolom = set(df.columns)
    if {"tanggal", "menu", "jumlah"} <= kolom:
        return "transaksi"
    if {"tanggal", "omzet"} <= kolom:
        return "harian"
    return None


def standar_harian(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.normalize()
    keep = [c for c in ["tanggal", "omzet", "jumlah_transaksi", "jumlah_item", "total_hpp", "estimasi_keuntungan"]
            if c in df.columns]
    return df[keep].dropna(subset=["omzet"]).sort_values("tanggal").reset_index(drop=True)


def standar_transaksi(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"]).dt.normalize()
    # Excel memberi nama menu tanpa kategori; samakan dengan format CSV "Kategori - Menu"
    if "kategori" in df.columns and not df["menu"].astype(str).str.contains(" - ").any():
        df["menu"] = df["kategori"].astype(str) + " - " + df["menu"].astype(str)
    if "total" not in df.columns and "harga" in df.columns:
        df["total"] = df["jumlah"] * df["harga"]
    if "jam" in df.columns:
        df["jam"] = pd.to_datetime(df["jam"].astype(str).str[:5], format="%H:%M", errors="coerce").dt.hour
    keep = [c for c in ["tanggal", "jam", "id_transaksi", "id_menu", "menu", "kategori", "jumlah", "total",
                        "total_hpp", "estimasi_keuntungan", "metode_pembayaran"] if c in df.columns]
    return df[keep].sort_values("tanggal").reset_index(drop=True)


def harian_dari_transaksi(trx: pd.DataFrame) -> pd.DataFrame:
    """Rekap transaksi per item menjadi data harian."""
    agg = {"omzet": ("total", "sum")}
    if "id_transaksi" in trx.columns:
        agg["jumlah_transaksi"] = ("id_transaksi", "nunique")
    agg["jumlah_item"] = ("jumlah", "sum")
    for c in ["total_hpp", "estimasi_keuntungan"]:
        if c in trx.columns:
            agg[c] = (c, "sum")
    return trx.groupby("tanggal").agg(**agg).reset_index()


def muat(path: str | Path) -> dict[str, pd.DataFrame]:
    """Baca satu file. Return {'harian': df, 'transaksi': df}; kunci hanya ada jika datanya ada."""
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        tabel = pd.read_excel(path, sheet_name=None).values()
    else:
        tabel = [pd.read_csv(path)]

    hasil: dict[str, pd.DataFrame] = {}
    for df in tabel:
        df = _rapikan_kolom(df)
        jenis = _jenis(df)
        # Jika ada beberapa sheet sejenis, pakai yang barisnya paling banyak (periode terpanjang)
        if jenis and (jenis not in hasil or len(df) > len(hasil[jenis])):
            hasil[jenis] = df
    if "harian" in hasil:
        hasil["harian"] = standar_harian(hasil["harian"])
    if "transaksi" in hasil:
        hasil["transaksi"] = standar_transaksi(hasil["transaksi"])
    if not hasil:
        raise ValueError(f"Format {path.name} tidak dikenali (butuh kolom tanggal+omzet atau tanggal+menu+jumlah)")
    return hasil


def gabung(*paths: str | Path) -> dict[str, pd.DataFrame]:
    """Baca beberapa file sekaligus. Data harian diambil dari file pertama yang memilikinya;
    jika tidak ada, dihitung dari data transaksi."""
    hasil: dict[str, pd.DataFrame] = {}
    for p in paths:
        for jenis, df in muat(p).items():
            hasil.setdefault(jenis, df)
    if "harian" not in hasil and "transaksi" in hasil:
        hasil["harian"] = harian_dari_transaksi(hasil["transaksi"])
    return hasil


def tandai_anomali(omzet: pd.Series, batas: float = 0.35) -> pd.Series:
    """True untuk hari dengan omzet < `batas` x median (mis. data tidak lengkap atau buka sebentar)."""
    return omzet < batas * omzet.median()


def hari_libur(tanggal: pd.Series, batas: float = 0.2) -> list[int]:
    """Hari dalam seminggu (0=Senin) yang hampir tidak pernah ada datanya, misalnya toko tutup hari Minggu."""
    n = pd.to_datetime(tanggal).dt.dayofweek.value_counts().reindex(range(7), fill_value=0)
    return [int(h) for h in n.index if n[h] < batas * n.max()]
