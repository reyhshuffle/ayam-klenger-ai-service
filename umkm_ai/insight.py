"""Insight otomatis untuk dashboard: ringkasan 3-4 kalimat dari data penjualan.

1. hitung_fakta() : semua angka dihitung di Python (omzet minggu ini vs minggu lalu, menu terlaris,
                    jam ramai, QRIS, laba kotor, hari tidak wajar, forecast).
2. Gemini API     : menyusun fakta menjadi kalimat (free tier, key dari env GEMINI_API_KEY).
3. validasi()     : tolak jawaban yang jumlah kalimatnya salah atau memuat angka di luar fakta.
4. Jika API tidak tersedia / jawaban ditolak -> insight_template() tanpa AI.

Yang dikirim ke API hanya angka agregat, bukan data per transaksi.
"""
from __future__ import annotations

import os
import re

import pandas as pd
import requests

from .data import NAMA_HARI, harian_dari_transaksi, tandai_anomali

NAMA_BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
              "Agustus", "September", "Oktober", "November", "Desember"]
URL_GEMINI = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Model lite paling cepat untuk ringkasan singkat; model lain hanya cadangan.
MODEL_BAWAAN = ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash"]


def daftar_model() -> list[str]:
    """Urutan model yang dicoba. GEMINI_MODEL (jika diisi) dicoba paling awal; dibaca setiap request."""
    pilihan = os.getenv("GEMINI_MODEL")
    return [pilihan] + [m for m in MODEL_BAWAAN if m != pilihan] if pilihan else list(MODEL_BAWAAN)


# --------------------------------------------------------------------------- format
def rupiah(x: float) -> str:
    """1045300 -> 'Rp1.045.000' (dibulatkan ke ribuan)."""
    return "Rp" + f"{int(round(float(x), -3)):,}".replace(",", ".")


def tanggal_id(ts, hari: bool = True) -> str:
    ts = pd.Timestamp(ts)
    teks = f"{ts.day} {NAMA_BULAN[ts.month - 1]}"
    return f"{NAMA_HARI[ts.dayofweek]} {teks}" if hari else teks


def periode(awal, akhir) -> str:
    awal, akhir = pd.Timestamp(awal), pd.Timestamp(akhir)
    if awal.year != akhir.year:
        return f"{tanggal_id(awal, False)} {awal.year}–{tanggal_id(akhir, False)} {akhir.year}"
    if awal.month != akhir.month:
        return f"{tanggal_id(awal, False)}–{tanggal_id(akhir, False)} {akhir.year}"
    return f"{awal.day}–{akhir.day} {NAMA_BULAN[akhir.month - 1]} {akhir.year}"


def _arah(baru: float, lama: float) -> str:
    if not lama:
        return "tidak ada pembanding"
    pct = (baru - lama) / lama * 100
    if abs(pct) < 3:
        return "relatif stabil"
    return f"{'naik' if pct > 0 else 'turun'} {abs(pct):.0f}%"


# --------------------------------------------------------------------------- fakta
def _jendela(df: pd.DataFrame, hari: int):
    akhir = df["tanggal"].max()
    awal = akhir - pd.Timedelta(days=hari - 1)
    ini = df[df["tanggal"] >= awal]
    lalu = df[(df["tanggal"] < awal) & (df["tanggal"] >= awal - pd.Timedelta(days=hari))]
    return ini, lalu, awal, akhir


def hitung_fakta(harian: pd.DataFrame | None = None, transaksi: pd.DataFrame | None = None,
                 forecast: pd.DataFrame | None = None, hari: int = 7) -> dict:
    """Return {'teks': {label: kalimat-angka}, 'raw': {...}}. Semua argumen opsional."""
    if harian is None and transaksi is not None:
        harian = harian_dari_transaksi(transaksi)
    teks, raw = {}, {}

    if harian is not None and len(harian):
        ini, lalu, awal, akhir = _jendela(harian, hari)
        raw.update(periode=(awal, akhir), omzet=ini["omzet"].sum(), omzet_lalu=lalu["omzet"].sum())
        teks["periode"] = periode(awal, akhir)
        teks[f"omzet {hari} hari terakhir"] = rupiah(raw["omzet"])
        teks[f"omzet {hari} hari sebelumnya"] = rupiah(raw["omzet_lalu"])
        teks["perubahan omzet"] = _arah(raw["omzet"], raw["omzet_lalu"])

        if "jumlah_transaksi" in ini:
            n, n_lalu = int(ini["jumlah_transaksi"].sum()), int(lalu["jumlah_transaksi"].sum())
            teks["jumlah transaksi"] = f"{n} transaksi (sebelumnya {n_lalu})"
            if n:
                teks["rata-rata belanja per transaksi"] = rupiah(raw["omzet"] / n)
        if "estimasi_keuntungan" in ini and raw["omzet"]:
            laba = ini["estimasi_keuntungan"].sum()
            teks["laba kotor"] = f"{rupiah(laba)} (margin {laba / raw['omzet'] * 100:.0f}%)"

        top, low = ini.loc[ini["omzet"].idxmax()], ini.loc[ini["omzet"].idxmin()]
        teks["hari omzet tertinggi"] = f"{tanggal_id(top['tanggal'])} ({rupiah(top['omzet'])})"
        teks["hari omzet terendah"] = f"{tanggal_id(low['tanggal'])} ({rupiah(low['omzet'])})"

        aneh = ini[tandai_anomali(harian.set_index("tanggal")["omzet"]).reindex(ini["tanggal"]).values]
        if len(aneh):
            daftar = " dan ".join(tanggal_id(t) for t in aneh["tanggal"])
            teks["hari dengan omzet tidak wajar (sangat rendah)"] = f"{daftar} ({rupiah(aneh['omzet'].min())})"

    if transaksi is not None and len(transaksi):
        ini, lalu, awal, akhir = _jendela(transaksi, hari)
        if "periode" not in teks or raw.get("periode") != (awal, akhir):
            teks["periode data transaksi"] = periode(awal, akhir)

        porsi = ini.groupby("menu")["jumlah"].sum().sort_values(ascending=False)
        teks["menu terlaris"] = f"{porsi.index[0]} ({int(porsi.iloc[0])} porsi)"
        omzet_menu = ini.groupby("menu")["total"].sum().sort_values(ascending=False)
        if omzet_menu.index[0] != porsi.index[0]:
            teks["menu dengan omzet terbesar"] = f"{omzet_menu.index[0]} ({rupiah(omzet_menu.iloc[0])})"

        per_trx = ini.drop_duplicates("id_transaksi") if "id_transaksi" in ini else ini
        if "jam" in per_trx and per_trx["jam"].notna().any():
            jam = per_trx["jam"].value_counts()
            puncak = sorted(int(j) for j in jam.index[jam == jam.max()])
            if puncak == list(range(puncak[0], puncak[-1] + 1)):   # jam berurutan digabung: 11.00–13.00
                rentang = f"pukul {puncak[0]:02d}.00–{puncak[-1] + 1:02d}.00"
            else:
                rentang = " dan ".join(f"pukul {j:02d}.00–{j + 1:02d}.00" for j in puncak)
            per_jam = " per jam" if len(puncak) > 1 else ""
            teks["jam paling ramai"] = f"{rentang} ({int(jam.max())} transaksi{per_jam})"
        if "metode_pembayaran" in per_trx:
            def qris(df):
                return (df["metode_pembayaran"].astype(str).str.upper() == "QRIS").mean() * 100
            lalu_trx = lalu.drop_duplicates("id_transaksi") if "id_transaksi" in lalu else lalu
            pct = f"{qris(per_trx):.0f}% transaksi"
            if len(lalu_trx):
                pct += f" (sebelumnya {qris(lalu_trx):.0f}%)"
            teks["pembayaran QRIS"] = pct
        raw["menu_terlaris"] = porsi.index[0]

    if forecast is not None and len(forecast):
        buka = forecast[forecast["prediksi"] > 0]
        teks[f"perkiraan omzet {len(forecast)} hari ke depan"] = rupiah(buka["prediksi"].sum())
        puncak = buka.loc[buka["prediksi"].idxmax()]
        teks["hari paling ramai (perkiraan)"] = f"{tanggal_id(puncak['tanggal'])} ({rupiah(puncak['prediksi'])})"

    return {"teks": teks, "raw": raw}


# --------------------------------------------------------------------------- LLM
def buat_prompt(fakta: dict, ketat: bool = False) -> str:
    data = "\n".join(f"- {k}: {v}" for k, v in fakta["teks"].items())
    ulang = ("\nJawaban sebelumnya ditolak karena memuat angka di luar DATA atau jumlah kalimatnya salah. "
             "Salin angka persis dari DATA.\n") if ketat else ""
    return f"""Kamu menulis ringkasan dashboard penjualan untuk pemilik warung makan.
Bahasa Indonesia sederhana dan sopan, tanpa istilah teknis. Sapa pembaca dengan "Anda";
jangan memakai kata "kita", salam pembuka (Halo, Hai), atau penutup.

ATURAN:
1. Tepat 3 atau 4 kalimat dalam satu paragraf. Tanpa judul, bullet, emoji, atau markdown.
2. Pakai HANYA angka yang ada di DATA, tulis persis sama. Jangan menghitung atau membuat angka baru.
3. Pilih hal paling penting: perubahan omzet dibanding periode sebelumnya, menu terlaris atau jam ramai,
   lalu hal yang perlu diperhatikan (hari dengan omzet tidak wajar, laba, atau pembayaran QRIS).
4. Kalimat terakhir berisi satu saran tindakan yang praktis.
{ulang}
DATA:
{data}

Ringkasan:"""


_ANGKA = re.compile(r"\d[\d.,]*")
_PERSEN = re.compile(r"\d[\d.,]*\s*%")


def _norm(tok: str) -> str:
    return tok.rstrip(".,").replace(".", "").replace(",", ".")


def pecah_kalimat(teks: str) -> list[str]:
    return [k for k in re.split(r"(?<=[.!?])\s+", teks.strip()) if k.strip()]


def validasi(teks: str, fakta: dict, min_kalimat: int = 3, maks_kalimat: int = 4) -> tuple[bool, str]:
    if not teks or not teks.strip():
        return False, "kosong"
    n = len(pecah_kalimat(teks))
    if not min_kalimat <= n <= maks_kalimat:
        return False, f"{n} kalimat"
    sumber = " ".join(map(str, fakta["teks"].values()))
    boleh = {_norm(t) for t in _ANGKA.findall(sumber)}
    boleh_pct = {_norm(t.rstrip("% ")) for t in _PERSEN.findall(sumber)}
    asing = {_norm(t.rstrip("% ")) + "%" for t in _PERSEN.findall(teks) if _norm(t.rstrip("% ")) not in boleh_pct}
    sisa = _PERSEN.sub(" ", teks)
    for tok in _ANGKA.findall(sisa):
        a = _norm(tok)
        kecil = a.isdigit() and int(a) <= 7 and not re.search(r"Rp\s*" + re.escape(tok), sisa)
        if a not in boleh and not kecil:
            asing.add(a)
    return (False, f"angka di luar data: {sorted(asing)}") if asing else (True, "ok")


def panggil_gemini(prompt: str, api_key: str, model: str, timeout: float | None = None) -> str:
    timeout = timeout or float(os.getenv("GEMINI_TIMEOUT", 15))
    r = requests.post(URL_GEMINI.format(model=model),
                      headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                      json={"contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"temperature": 0.3}},
                      timeout=timeout)
    r.raise_for_status()
    parts = r.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
    return " ".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


# --------------------------------------------------------------------------- fallback
def insight_template(fakta: dict) -> str:
    t = fakta["teks"]
    kal = []
    if "periode" in t:
        ini = next(k for k in t if k.startswith("omzet") and k.endswith("terakhir"))
        lalu = next(k for k in t if k.startswith("omzet") and k.endswith("sebelumnya"))
        k = (f"Pada {t['periode']} omzet mencapai {t[ini]}, {t['perubahan omzet']} "
             f"dibanding {lalu.removeprefix('omzet ')} ({t[lalu]})")
        if "laba kotor" in t:
            k += f", dengan laba kotor {t['laba kotor']}"
        kal.append(k + ".")
    menu = t.get("menu terlaris", "").split(" (")[0]
    jam = t.get("jam paling ramai", "").split(" (")[0]          # "pukul 11.00–12.00"
    if menu:
        k = f"Menu terlaris adalah {t['menu terlaris']}"
        if jam:
            k += f" dan pembeli paling ramai {jam}"
        if "periode data transaksi" in t:
            k = f"Pada data transaksi {t['periode data transaksi']}, " + k[0].lower() + k[1:]
        kal.append(k + ".")
    if "hari dengan omzet tidak wajar (sangat rendah)" in t:
        kal.append(f"Omzet sangat rendah pada {t['hari dengan omzet tidak wajar (sangat rendah)']}, "
                   "jadi periksa apakah toko tutup lebih awal atau datanya belum lengkap.")
    elif "pembayaran QRIS" in t:
        kal.append(f"Pembayaran QRIS mencapai {t['pembayaran QRIS']}.")

    fc = next((k for k in t if k.startswith("perkiraan omzet")), None)
    stok = f"siapkan stok {menu} lebih banyak" if menu else "siapkan bahan lebih banyak"
    if jam:
        stok += f" sebelum {jam.split('–')[0]}"
    if fc:
        kal.append(f"Omzet {fc.removeprefix('perkiraan omzet ')} diperkirakan sekitar {t[fc]}, jadi {stok}.")
    elif menu:
        kal.append(stok[0].upper() + stok[1:] + ".")
    elif "hari omzet tertinggi" in t:
        hari_top = t["hari omzet tertinggi"].split()[0]
        kal.append(f"Siapkan bahan lebih banyak menjelang hari {hari_top}, hari dengan omzet tertinggi minggu ini.")
    return " ".join(kal[:4])


def buat_insight(fakta: dict, api_key: str | None = None, maks_percobaan: int = 2) -> dict:
    """Return {'insight': teks, 'sumber': 'gemini:<model>' | 'template', 'catatan': str}."""
    api_key = api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"insight": insight_template(fakta), "sumber": "template", "catatan": "GEMINI_API_KEY belum diatur"}
    catatan = []
    for model in daftar_model():
        for i in range(maks_percobaan):
            try:
                teks = " ".join(panggil_gemini(buat_prompt(fakta, ketat=i > 0), api_key, model).split())
            except requests.RequestException as e:
                kode = getattr(getattr(e, "response", None), "status_code", type(e).__name__)
                catatan.append(f"{model}: {kode}")
                break  # 404 model tidak ada / 429 kuota habis -> model berikutnya
            ok, alasan = validasi(teks, fakta)
            if ok:
                return {"insight": teks, "sumber": f"gemini:{model}", "catatan": "; ".join(catatan)}
            catatan.append(f"{model}: {alasan}")
    return {"insight": insight_template(fakta), "sumber": "template", "catatan": "; ".join(catatan)}
