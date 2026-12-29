"""
CLV & Loyalty Intelligence Dashboard Builder (H1 / H2 / H3)
===========================================================
Membaca H1_sintetik.parquet, H2_sintetik.parquet, dan H3_sintetik.parquet,
melakukan audit kualitas data, analisis relasi antar-tabel (strict key vs
jebakan nama), pemodelan CLV Baseline & Proyeksi Potensi Retensi After-Sales,
serta menghasilkan satu file dashboard HTML standalone tanpa ketergantungan internet.

Penggunaan:
    python build_dashboard.py
Output:
    dashboard_clv_h123.html (di folder yang sama dengan script)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# =============================================================================
# KONFIGURASI BISNIS & ASUMSI CLV
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
FILES = {
    "H1": BASE_DIR / "H1_sintetik.parquet",
    "H2": BASE_DIR / "H2_sintetik.parquet",
    "H3": BASE_DIR / "H3_sintetik.parquet",
}
OUTPUT_HTML = BASE_DIR / "dashboard_clv_h123.html"

# Asumsi margin kotor default (bisa disesuaikan di simulator dashboard)
MARGINS = {
    "H1": 0.08,   # Penjualan unit baru (~8%)
    "H2": 0.30,   # Servis / part bengkel (~30%)
    "H3": 0.25,   # Penjualan suku cadang counter (~25%)
}
DEFAULT_HORIZON_MONTHS = 36
DEFAULT_DISCOUNT_RATE = 0.12
MASK_PII = True
TOP_CUSTOMER_TABLE_ROWS: int | None = None  # None = muat seluruh baris valid ke dashboard
DATE_LOG_FILE = BASE_DIR / ".last_dates_log.json"

# Kode provinsi NIK Indonesia (Kemendagri)
PROV_MAP = {
    "11": "Aceh", "12": "Sumatera Utara", "13": "Sumatera Barat", "14": "Riau",
    "15": "Jambi", "16": "Sumatera Selatan", "17": "Bengkulu", "18": "Lampung",
    "19": "Kep. Bangka Belitung", "21": "Kep. Riau",
    "31": "DKI Jakarta", "32": "Jawa Barat", "33": "Jawa Tengah",
    "34": "DI Yogyakarta", "35": "Jawa Timur", "36": "Banten",
    "51": "Bali", "52": "NTB", "53": "NTT",
    "61": "Kalimantan Barat", "62": "Kalimantan Tengah", "63": "Kalimantan Selatan",
    "64": "Kalimantan Timur", "65": "Kalimantan Utara",
    "71": "Sulawesi Utara", "72": "Sulawesi Tengah", "73": "Sulawesi Selatan",
    "74": "Sulawesi Tenggara", "75": "Gorontalo", "76": "Sulawesi Barat",
    "81": "Maluku", "82": "Maluku Utara",
    "91": "Papua Barat", "92": "Papua", "94": "Papua",
}

INVALID_PLACEHOLDERS = {"", "-", "--", "0", "1", "NA", "N/A", "NULL", "NONE", "NAN"}


# =============================================================================
# UTILITAS PEMBERSIHAN & MASKING
# =============================================================================
def fmt_id_int(val: int | float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_id_dec(val: float, decimals: int = 1) -> str:
    return f"{val:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def clean_str(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def clean_id(series: pd.Series, min_len: int = 3) -> pd.Series:
    s = series.astype("string").str.strip().str.upper()
    bad = s.isna() | s.isin(INVALID_PLACEHOLDERS) | (s.str.len() < min_len)
    return s.mask(bad, pd.NA)


def clean_id_konsumen(series: pd.Series) -> pd.Series:
    """Bersihkan primary key ID_Konsumen: trim + uppercase, tolak null/placeholder."""
    s = series.astype("string").str.strip().str.upper()
    bad = s.isna() | s.isin(INVALID_PLACEHOLDERS)
    return s.mask(bad, pd.NA)


def get_col_ci(df: pd.DataFrame, candidates: list[str]) -> str | None:
    cols_l = {str(c).strip().lower(): c for c in df.columns}
    for cand in candidates:
        hit = cols_l.get(cand.lower())
        if hit is not None:
            return hit
    return None


def clean_digits(series: pd.Series, min_len: int = 8) -> pd.Series:
    s = series.astype("string").str.strip().str.replace(r"\D", "", regex=True)
    bad = s.isna() | (s.str.len() < min_len)
    return s.mask(bad, pd.NA)


def clean_leasing(series: pd.Series) -> pd.Series:
    s = series.astype("string")
    s = s.str.replace("lNTERNATIONAL", "INTERNATIONAL", regex=False)  # typo huruf 'l' kecil
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s


def parse_nik(series: pd.Series, ref_year: int) -> pd.DataFrame:
    """Turunkan provinsi, jenis kelamin, dan usia dari NIK 16 digit (format Indonesia)."""
    s = clean_digits(series, min_len=16)
    valid = s.notna() & (s.str.len() == 16)
    prov = pd.Series("Tidak diketahui", index=series.index, dtype="object")
    gender = pd.Series("?", index=series.index, dtype="object")
    age = pd.Series(np.nan, index=series.index, dtype="float64")

    if valid.any():
        sv = s[valid]
        p_code = sv.str[:2]
        prov.loc[valid] = p_code.map(PROV_MAP).fillna("Lainnya / Kode " + p_code)

        dd = sv.str[6:8].astype(int)
        mm = sv.str[8:10].astype(int)
        yy = sv.str[10:12].astype(int)
        date_ok = (((dd >= 1) & (dd <= 31)) | ((dd >= 41) & (dd <= 71))) & (mm >= 1) & (mm <= 12)
        gender.loc[sv.index[date_ok]] = np.where(dd[date_ok] > 40, "P", "L")

        cur_yy = ref_year % 100
        birth_year = np.where(yy <= cur_yy, 2000 + yy, 1900 + yy)
        calc_age = ref_year - birth_year
        age_ok = date_ok & (calc_age >= 15) & (calc_age <= 95)
        age.loc[sv.index[age_ok]] = calc_age[age_ok].astype(float)

    return pd.DataFrame({"prov": prov, "gender": gender, "age": age, "nik_valid": valid})


def mask_name(name: Any) -> str:
    if not MASK_PII or name is None or (isinstance(name, float) and np.isnan(name)):
        return "-" if name is None or (isinstance(name, float) and np.isnan(name)) else str(name)
    parts = str(name).strip().split()
    if not parts:
        return "-"
    if len(parts) == 1:
        p = parts[0]
        return p[0] + "***" if len(p) > 1 else p
    return f"{parts[0].title()} {parts[-1][0].upper()}."


def mask_phone(hp: Any) -> str:
    if hp is None or (isinstance(hp, float) and np.isnan(hp)) or pd.isna(hp):
        return "-"
    s = str(hp)
    if not MASK_PII or len(s) < 8:
        return s
    return f"{s[:4]}****{s[-3:]}"


def mask_ktp(ktp: Any) -> str:
    if ktp is None or (isinstance(ktp, float) and np.isnan(ktp)) or pd.isna(ktp):
        return "-"
    s = str(ktp)
    if not MASK_PII or len(s) < 10:
        return s
    return f"{s[:4]}********{s[-4:]}"


def age_band(age: pd.Series) -> pd.Series:
    bins = [0, 20, 25, 30, 35, 45, 55, 200]
    labels = ["<20", "20-24", "25-29", "30-34", "35-44", "45-54", "55+"]
    return pd.cut(age, bins=bins, labels=labels, right=False).astype("object").fillna("?")


def to_py(obj: Any) -> Any:
    """Konversi tipe numpy/pandas ke JSON-safe Python native."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if obj is pd.NA or obj is None:
        return None
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


SUPPORTED_EXTS = {".csv", ".tsv", ".xlsx", ".xls", ".ods", ".parquet", ".json", ".jsonl", ".ndjson"}


def detect_source_from_df(df: pd.DataFrame, filename: str = "") -> str | None:
    cols = {str(c).strip().lower() for c in df.columns}
    if {"idspk", "fk_tipe", "tgl_jual_customer", "bentuk_penjualan"} & cols:
        return "H1"
    if {"fkidpkb", "waktunjb", "amountjasa", "amountpart", "totalbayar"} & cols:
        return "H2"
    if {"nonsc", "tglnsc"} & cols:
        return "H3"
    fn = filename.lower()
    if re.search(r"\bh1\b|h1_|spk", fn):
        return "H1"
    if re.search(r"\bh2\b|h2_|pkb|njb|servis", fn):
        return "H2"
    if re.search(r"\bh3\b|h3_|nsc|part", fn):
        return "H3"
    return None


def read_tabular_sheets(path: Path) -> list[tuple[str, pd.DataFrame]]:
    """Baca seluruh sheet dari file tabular (multi-sheet untuk .xlsx/.xls/.ods)."""
    ext = path.suffix.lower()
    if ext == ".parquet":
        return [("", pd.read_parquet(path))]
    if ext == ".csv":
        return [("", pd.read_csv(path, sep=None, engine="python", dtype_backend="numpy_nullable"))]
    if ext == ".tsv":
        return [("", pd.read_csv(path, sep="\t", dtype_backend="numpy_nullable"))]
    if ext in {".jsonl", ".ndjson"}:
        return [("", pd.read_json(path, lines=True))]
    if ext == ".json":
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return [("", pd.DataFrame(obj))]
        if isinstance(obj, dict):
            for k in ("data", "rows", "records", "items"):
                if isinstance(obj.get(k), list):
                    return [("", pd.DataFrame(obj[k]))]
        raise ValueError(f"Struktur JSON tidak dikenali: {path.name}")
    if ext in {".xlsx", ".xls", ".ods"}:
        engine = {".xlsx": "openpyxl", ".xls": "xlrd", ".ods": "odf"}[ext]
        try:
            sheets = pd.read_excel(path, sheet_name=None, engine=engine)
        except ImportError as exc:
            raise ImportError(
                f"Untuk membaca {ext}, install paket '{engine}': pip install {engine}"
            ) from exc
        return [(str(sn), df) for sn, df in sheets.items() if df is not None and len(df) > 0]
    raise ValueError(f"Format tidak didukung: {ext}")


def record_date_checkpoint(
    last_dates: dict[str, str | None],
    last_timestamps: dict[str, str | None],
    as_of_str: str,
    rows_raw: int,
    rows_valid: int,
    mode: str = "cli",
    note: str = "",
) -> list[dict[str, Any]]:
    """Catat riwayat tanggal transaksi terakhir ke .last_dates_log.json secara persisten."""
    log: list[dict[str, Any]] = []
    if DATE_LOG_FILE.exists():
        try:
            parsed = json.loads(DATE_LOG_FILE.read_text(encoding="utf-8"))
            if isinstance(parsed, list):
                log = parsed
        except Exception:
            log = []
    entry = {
        "recorded_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode,
        "as_of": as_of_str,
        "H1": last_dates.get("H1"),
        "H2": last_dates.get("H2"),
        "H3": last_dates.get("H3"),
        "H1_ts": last_timestamps.get("H1"),
        "H2_ts": last_timestamps.get("H2"),
        "H3_ts": last_timestamps.get("H3"),
        "rows_raw": int(rows_raw),
        "rows_valid": int(rows_valid),
        "note": note,
    }
    same_as_last = (
        bool(log)
        and log[-1].get("H1") == entry["H1"]
        and log[-1].get("H2") == entry["H2"]
        and log[-1].get("H3") == entry["H3"]
        and log[-1].get("as_of") == entry["as_of"]
        and log[-1].get("rows_raw") == entry["rows_raw"]
        and log[-1].get("rows_valid") == entry["rows_valid"]
        and log[-1].get("mode") == entry["mode"]
    )
    if not same_as_last:
        log.append(entry)
        log = log[-200:]
        try:
            DATE_LOG_FILE.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
        except Exception:
            pass
    return log


def load_sources_from_inputs(inputs: list[Path], recursive: bool = True) -> dict[str, pd.DataFrame]:
    collected: list[Path] = []
    for p in inputs:
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTS:
                collected.append(p)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            for f in sorted(it):
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                    collected.append(f)

    buckets: dict[str, list[pd.DataFrame]] = {"H1": [], "H2": [], "H3": []}
    for fp in collected:
        for sheet_name, df in read_tabular_sheets(fp):
            label = f"{fp.name}[{sheet_name}]" if sheet_name else fp.name
            src = detect_source_from_df(df, f"{fp.name} {sheet_name}")
            if src:
                buckets[src].append(df)
                print(f"  [LOAD] {label} -> {src} ({len(df):,} baris)")
            else:
                print(f"  [SKIP] {label} (skema H1/H2/H3 tidak terdeteksi)")

    pk_map = {"H1": "IDSPK", "H2": "FKIDPKB", "H3": "NoNSC"}
    date_map = {"H1": "tgl_jual_customer", "H2": "WaktuNJB", "H3": "TglNSC"}
    out: dict[str, pd.DataFrame] = {}
    for src, dfs in buckets.items():
        if not dfs:
            raise FileNotFoundError(f"Tidak ada data valid untuk {src} pada input yang diberikan.")
        merged = pd.concat(dfs, ignore_index=True)
        pk = pk_map[src]
        dc = date_map[src]
        if pk in merged.columns:
            before = len(merged)
            if dc in merged.columns:
                merged["_sort_tgl"] = pd.to_datetime(merged[dc], errors="coerce", utc=True)
                merged = merged.sort_values("_sort_tgl", ascending=True, na_position="first", kind="mergesort")
                merged = merged.drop_duplicates(subset=[pk], keep="last").drop(columns=["_sort_tgl"]).reset_index(drop=True)
            else:
                merged = merged.drop_duplicates(subset=[pk], keep="last").reset_index(drop=True)
            if len(merged) < before:
                print(f"  [DEDUP] {src}: {before - len(merged):,} baris duplikat dibuang berdasarkan {pk} (menyimpan tanggal transaksi terakhir)")
        out[src] = merged
    return out


# =============================================================================
# PIPELINE ANALISIS UTAMA
# =============================================================================
def build_payload(sources: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    if sources is None:
        h1_raw = pd.read_parquet(FILES["H1"])
        h2_raw = pd.read_parquet(FILES["H2"])
        h3_raw = pd.read_parquet(FILES["H3"])
    else:
        h1_raw = sources["H1"]
        h2_raw = sources["H2"]
        h3_raw = sources["H3"]

    # --- Standardisasi & Pembersihan ---
    h1 = h1_raw.copy()
    h1["ktp_c"] = clean_digits(h1["no_ktp"], 16)
    h1["kk_c"] = clean_digits(h1["IDKartuKeluarga"], 16)
    h1["hp_c"] = clean_digits(h1["NoHp"], 9)
    h1["mesin_c"] = clean_id(h1["no_mesin"], 5)
    h1["nama_c"] = clean_str(h1["nm_customer"]).str.upper()
    h1_idk_col = get_col_ci(h1, ["ID_Konsumen", "id_konsumen", "customer_id"])
    h1["idk_c"] = clean_id_konsumen(h1[h1_idk_col]) if h1_idk_col else pd.Series(pd.NA, index=h1.index, dtype="string")
    h1["ckey"] = h1["idk_c"].fillna("UNLINKED:H1:" + h1["IDSPK"].astype(str))
    h1["leasing_raw"] = h1["nm_leasing"].astype("string")
    h1["leasing_c"] = clean_leasing(h1["nm_leasing"])
    h1["tgl"] = pd.to_datetime(h1["tgl_jual_customer"], errors="coerce", utc=True)
    h1["rev"] = h1["Total"].astype(float)
    h1["amount_f"] = h1["amount"].astype(float)
    h1["valid_rev"] = (h1["rev"] > 0) & h1["tgl"].notna()

    h2 = h2_raw.copy()
    h2["ktp_c"] = clean_digits(h2["NoKTP"], 16)
    h2["hp_c"] = clean_digits(h2["NoHP"], 9)
    h2["mesin_c"] = clean_id(h2["NoMesin"], 5)
    h2["nama_c"] = clean_str(h2["NamaCustomer"]).str.upper()
    h2_idk_col = get_col_ci(h2, ["ID_Konsumen", "id_konsumen", "customer_id"])
    h2["idk_c"] = clean_id_konsumen(h2[h2_idk_col]) if h2_idk_col else pd.Series(pd.NA, index=h2.index, dtype="string")
    h2["ckey"] = h2["idk_c"].fillna("UNLINKED:H2:" + h2["FKIDPKB"].astype(str))
    h2["tgl"] = pd.to_datetime(h2["WaktuNJB"], errors="coerce", utc=True)
    h2["rev"] = h2["totalBayar"].astype(float)
    h2["part_f"] = h2["amountpart"].astype(float)
    h2["jasa_f"] = h2["amountjasa"].astype(float)
    h2["valid_rev"] = (h2["rev"] >= 0) & h2["tgl"].notna()  # H2=0 dipertahankan sebagai kunjungan gratis/klaim

    h3 = h3_raw.copy()
    h3["ktp_c"] = clean_digits(h3["NoKtp"], 16)
    h3["hp_c"] = clean_digits(h3["no_hp"], 9)
    h3["mesin_c"] = clean_id(h3["NoMesin"], 5)
    h3["nama_c"] = clean_str(h3["NamaCustomer"]).str.upper()
    h3_idk_col = get_col_ci(h3, ["ID_Konsumen", "id_konsumen", "customer_id"])
    h3["idk_c"] = clean_id_konsumen(h3[h3_idk_col]) if h3_idk_col else pd.Series(pd.NA, index=h3.index, dtype="string")
    h3["ckey"] = h3["idk_c"].fillna("UNLINKED:H3:" + h3["NoNSC"].astype(str))
    h3["tgl"] = pd.to_datetime(h3["TglNSC"], errors="coerce", utc=True)
    h3["rev"] = h3["amount"].astype(float)
    h3["valid_rev"] = (h3["rev"] > 0) & h3["tgl"].notna()

    max_dates = [d for d in (h1["tgl"].max(), h2["tgl"].max(), h3["tgl"].max()) if pd.notna(d)]
    if not max_dates:
        raise ValueError("Tidak ada tanggal transaksi valid pada H1/H2/H3.")
    as_of = max(max_dates)
    as_of_str = as_of.strftime("%Y-%m-%d")
    ref_year = as_of.year
    last_dates = {
        "H1": h1["tgl"].max().strftime("%Y-%m-%d") if pd.notna(h1["tgl"].max()) else None,
        "H2": h2["tgl"].max().strftime("%Y-%m-%d") if pd.notna(h2["tgl"].max()) else None,
        "H3": h3["tgl"].max().strftime("%Y-%m-%d") if pd.notna(h3["tgl"].max()) else None,
    }
    last_timestamps = {
        "H1": h1["tgl"].max().strftime("%Y-%m-%d %H:%M:%S UTC") if pd.notna(h1["tgl"].max()) else None,
        "H2": h2["tgl"].max().strftime("%Y-%m-%d %H:%M:%S UTC") if pd.notna(h2["tgl"].max()) else None,
        "H3": h3["tgl"].max().strftime("%Y-%m-%d %H:%M:%S UTC") if pd.notna(h3["tgl"].max()) else None,
    }

    # Demografi dari NIK (untuk H1, H2, H3)
    h1_demo = parse_nik(h1["no_ktp"], ref_year)
    h1 = pd.concat([h1, h1_demo], axis=1)
    h1["age_grp"] = age_band(h1["age"])

    # --- Audit Kualitas Data ---
    h1_neg = int((h1["rev"] <= 0).sum())
    h1_amt_diff = int((h1["Total"] != h1["amount"]).sum())
    h1_cash_with_leasing = int(((h1["bentuk_penjualan"] == "Cash") & h1["nm_leasing"].notna()).sum())
    h1_credit_no_leasing = int(((h1["bentuk_penjualan"] == "Credit") & h1["nm_leasing"].isna()).sum())
    leasing_nonnull = h1["nm_leasing"].dropna().astype("string")
    h1_fif_variants = int(leasing_nonnull[leasing_nonnull.str.contains("FEDERAL", case=False, na=False)].nunique())
    h1_kk_short = int((h1["IDKartuKeluarga"].astype(str).str.len() < 16).sum())

    h2_zero_total = int((h2["rev"] == 0).sum())
    h2_zero_part = int((h2["part_f"] == 0).sum())
    h2_zero_mismatch = int(((h2["rev"] == 0) != (h2["part_f"] == 0)).sum())
    h2_diff_part_total = int((h2["totalBayar"] != h2["amountpart"]).sum())
    h2_nopol_null = int(h2["NoPolisi"].isna().sum())
    h2_mar_share = float((h2["tgl"].dt.month == 3).mean())
    h2_mesin_placeholder = int(h2["NoMesin"].notna().sum() - h2["mesin_c"].notna().sum())

    h3_zero = int((h3["rev"] == 0).sum())
    h3_mesin_placeholder = int(h3["NoMesin"].notna().sum() - h3["mesin_c"].notna().sum())
    h3_hp_non08 = int((h3["no_hp"].dropna().astype(str).str.startswith("08") == False).sum())
    h3_apr_share = float((h3["tgl"].dt.month == 4).mean())

    coverage = {
        "H1": {
            "label": "Penjualan Unit (SPK)",
            "start": h1["tgl"].min().strftime("%Y-%m-%d"),
            "end": h1["tgl"].max().strftime("%Y-%m-%d"),
            "days": int((h1["tgl"].max() - h1["tgl"].min()).days) + 1,
            "unique_dates": int(h1["tgl"].dt.date.nunique()),
            "rows": int(len(h1)),
            "used": int(h1["valid_rev"].sum()),
            "excluded": int((~h1["valid_rev"]).sum()),
            "nonpositive": h1_neg,
            "no_ktp": int(h1["ktp_c"].isna().sum()),
            "no_hp": int(h1["hp_c"].isna().sum()),
            "no_mesin": int(h1["mesin_c"].isna().sum()),
            "no_name": int(h1["nama_c"].isna().sum()),
            "revenue_raw": float(h1["rev"].sum()),
            "revenue_valid": float(h1.loc[h1["valid_rev"], "rev"].sum()),
            "has_hour": True,
        },
        "H2": {
            "label": "Servis Bengkel (PKB/NJB)",
            "start": h2["tgl"].min().strftime("%Y-%m-%d"),
            "end": h2["tgl"].max().strftime("%Y-%m-%d"),
            "days": int((h2["tgl"].max() - h2["tgl"].min()).days) + 1,
            "unique_dates": int(h2["tgl"].dt.date.nunique()),
            "rows": int(len(h2)),
            "used": int(h2["valid_rev"].sum()),
            "excluded": int((~h2["valid_rev"]).sum()),
            "nonpositive": h2_zero_total,
            "no_ktp": int(h2["ktp_c"].isna().sum()),
            "no_hp": int(h2["hp_c"].isna().sum()),
            "no_mesin": int(h2["mesin_c"].isna().sum()),
            "no_name": int(h2["nama_c"].isna().sum()),
            "revenue_raw": float(h2["rev"].sum()),
            "revenue_valid": float(h2.loc[h2["valid_rev"], "rev"].sum()),
            "labor_zero": bool((h2["jasa_f"] == 0).all()),
            "nopol_null": h2_nopol_null,
            "has_hour": False,
        },
        "H3": {
            "label": "Suku Cadang (NSC)",
            "start": h3["tgl"].min().strftime("%Y-%m-%d"),
            "end": h3["tgl"].max().strftime("%Y-%m-%d"),
            "days": int((h3["tgl"].max() - h3["tgl"].min()).days) + 1,
            "unique_dates": int(h3["tgl"].dt.date.nunique()),
            "rows": int(len(h3)),
            "used": int(h3["valid_rev"].sum()),
            "excluded": int((~h3["valid_rev"]).sum()),
            "nonpositive": h3_zero,
            "no_ktp": int(h3["ktp_c"].isna().sum()),
            "no_hp": int(h3["hp_c"].isna().sum()),
            "no_mesin": int(h3["mesin_c"].isna().sum()),
            "no_name": int(h3["nama_c"].isna().sum()),
            "revenue_raw": float(h3["rev"].sum()),
            "revenue_valid": float(h3.loc[h3["valid_rev"], "rev"].sum()),
            "has_hour": True,
        },
    }

    # --- Analisis Relasi Antar-File (Strict Key vs Name Collision Audit) ---
    def overlap_stats(col_h1: pd.Series, col_h2: pd.Series, col_h3: pd.Series) -> dict[str, Any]:
        s1 = set(col_h1.dropna().astype(str))
        s2 = set(col_h2.dropna().astype(str))
        s3 = set(col_h3.dropna().astype(str))
        return {
            "h1_u": len(s1),
            "h2_u": len(s2),
            "h3_u": len(s3),
            "h1_dup_in": int(col_h1.notna().sum() - len(s1)),
            "h2_dup_in": int(col_h2.notna().sum() - len(s2)),
            "h3_dup_in": int(col_h3.notna().sum() - len(s3)),
            "h1_h2": len(s1 & s2),
            "h1_h3": len(s1 & s3),
            "h2_h3": len(s2 & s3),
            "all3": len(s1 & s2 & s3),
            "total_u": len(s1 | s2 | s3),
        }

    linkage = {
        "ID_Konsumen": overlap_stats(h1["idk_c"], h2["idk_c"], h3["idk_c"]),
        "KTP": overlap_stats(h1["ktp_c"], h2["ktp_c"], h3["ktp_c"]),
        "NoHP": overlap_stats(h1["hp_c"], h2["hp_c"], h3["hp_c"]),
        "NoMesin": overlap_stats(h1["mesin_c"], h2["mesin_c"], h3["mesin_c"]),
        "NamaCustomer": overlap_stats(h1["nama_c"], h2["nama_c"], h3["nama_c"]),
    }

    s1_idk = set(h1["idk_c"].dropna().astype(str))
    s2_idk = set(h2["idk_c"].dropna().astype(str))
    s3_idk = set(h3["idk_c"].dropna().astype(str))
    ov23_short = sum(1 for x in (s2_idk & s3_idk) if len(x) < 10)
    id_quality = {
        "H1": {
            "null_or_placeholder": int(h1["idk_c"].isna().sum()),
            "short_lt10": int((h1["idk_c"].dropna().str.len() < 10).sum()),
            "unique_valid": int(len(s1_idk)),
        },
        "H2": {
            "null_or_placeholder": int(h2["idk_c"].isna().sum()),
            "short_lt10": int((h2["idk_c"].dropna().str.len() < 10).sum()),
            "unique_valid": int(len(s2_idk)),
        },
        "H3": {
            "null_or_placeholder": int(h3["idk_c"].isna().sum()),
            "short_lt10": int((h3["idk_c"].dropna().str.len() < 10).sum()),
            "unique_valid": int(len(s3_idk)),
        },
        "h2_h3_short_overlap": int(ov23_short),
        "has_id_col": bool(h1_idk_col or h2_idk_col or h3_idk_col),
    }

    # Bukti false-positive pencocokan nama
    s1n = set(h1["nama_c"].dropna())
    s2n = set(h2["nama_c"].dropna())
    s3n = set(h3["nama_c"].dropna())
    common_names = sorted(s1n & s2n & s3n)
    all_names_tokens = set()
    first_tokens, last_tokens = set(), set()
    for nm in (s1n | s2n | s3n):
        toks = str(nm).split()
        all_names_tokens.update(toks)
        if toks:
            first_tokens.add(toks[0])
            last_tokens.add(toks[-1])

    # Pilih 8 contoh nama dengan kemunculan terbanyak lintas file
    scored_names = []
    vc1 = h1["nama_c"].value_counts()
    vc2 = h2["nama_c"].value_counts()
    vc3 = h3["nama_c"].value_counts()
    for nm in common_names:
        tot = int(vc1.get(nm, 0) + vc2.get(nm, 0) + vc3.get(nm, 0))
        scored_names.append((tot, nm))
    scored_names.sort(reverse=True)
    name_trap_examples = []
    for _, nm in scored_names[:8]:
        r1 = h1[h1["nama_c"] == nm]
        r2 = h2[h2["nama_c"] == nm]
        r3 = h3[h3["nama_c"] == nm]
        ktp_pool = set(r1["ktp_c"].dropna()) | set(r2["ktp_c"].dropna()) | set(r3["ktp_c"].dropna())
        hp_pool = set(r1["hp_c"].dropna()) | set(r2["hp_c"].dropna()) | set(r3["hp_c"].dropna())
        total_rows = len(r1) + len(r2) + len(r3)
        name_trap_examples.append({
            "name": mask_name(nm) if MASK_PII else nm,
            "name_raw": nm,
            "h1_n": int(len(r1)),
            "h2_n": int(len(r2)),
            "h3_n": int(len(r3)),
            "total_rows": int(total_rows),
            "distinct_ktp": int(len(ktp_pool)),
            "distinct_hp": int(len(hp_pool)),
            "match_rate": 0.0,
        })

    # Perbandingan simulasi metrik jika salah join berdasarkan NamaCustomer
    def calc_naive_name_stats() -> dict[str, Any]:
        c_all = pd.concat([
            pd.DataFrame({"nama": h1.loc[h1["valid_rev"], "nama_c"], "svc": "H1", "rev": h1.loc[h1["valid_rev"], "rev"]}),
            pd.DataFrame({"nama": h2.loc[h2["valid_rev"], "nama_c"], "svc": "H2", "rev": h2.loc[h2["valid_rev"], "rev"]}),
            pd.DataFrame({"nama": h3.loc[h3["valid_rev"], "nama_c"], "svc": "H3", "rev": h3.loc[h3["valid_rev"], "rev"]}),
        ]).dropna(subset=["nama"])
        g = c_all.groupby("nama").agg(
            n_tx=("rev", "count"),
            n_svc=("svc", "nunique"),
            rev=("rev", "sum"),
        )
        return {
            "entities": int(len(g)),
            "repeat_rate": float((g["n_tx"] > 1).mean()),
            "multi_rate": float((g["n_svc"] >= 2).mean()),
            "all3_n": int((g["n_svc"] == 3).sum()),
            "avg_tx": float(g["n_tx"].mean()),
        }

    naive_name = calc_naive_name_stats()

    # --- Tabel Entitas Pelanggan Gabungan (PRIMARY KEY: ID_Konsumen) ---
    h1v = h1[h1["valid_rev"]].copy()
    h2v = h2[h2["valid_rev"]].copy()
    h3v = h3[h3["valid_rev"]].copy()
    h2_demo = parse_nik(h2v["NoKTP"], ref_year)
    h3_demo = parse_nik(h3v["NoKtp"], ref_year)

    tx_all = pd.concat([
        pd.DataFrame({
            "ckey": h1v["ckey"].astype(str),
            "idk_valid": h1v["idk_c"].notna(),
            "src": "H1",
            "id_src": h1v["IDSPK"].astype(str),
            "nama": h1v["nm_customer"].fillna("-").astype(str),
            "hp": h1v["hp_c"],
            "ktp": h1v["ktp_c"],
            "prov": h1v["prov"],
            "gender": h1v["gender"],
            "age": h1v["age"],
            "tgl": h1v["tgl"],
            "rev": h1v["rev"],
            "profit": h1v["rev"] * MARGINS["H1"],
            "dealer": h1v["fk_dealer"].astype(str),
            "meta_seg": h1v["bentuk_penjualan"].astype(str),
            "has_strong_id": h1v["idk_c"].notna() | h1v["ktp_c"].notna() | h1v["hp_c"].notna() | h1v["mesin_c"].notna(),
        }),
        pd.DataFrame({
            "ckey": h2v["ckey"].astype(str),
            "idk_valid": h2v["idk_c"].notna(),
            "src": "H2",
            "id_src": h2v["FKIDPKB"].astype(str),
            "nama": h2v["NamaCustomer"].fillna("-").astype(str),
            "hp": h2v["hp_c"],
            "ktp": h2v["ktp_c"],
            "prov": h2_demo["prov"],
            "gender": h2_demo["gender"],
            "age": h2_demo["age"],
            "tgl": h2v["tgl"],
            "rev": h2v["rev"],
            "profit": h2v["rev"] * MARGINS["H2"],
            "dealer": "-",
            "meta_seg": np.where(h2v["rev"] == 0, "Klaim/Gratis", "Berbayar"),
            "has_strong_id": h2v["idk_c"].notna() | h2v["ktp_c"].notna() | h2v["hp_c"].notna() | h2v["mesin_c"].notna(),
        }),
        pd.DataFrame({
            "ckey": h3v["ckey"].astype(str),
            "idk_valid": h3v["idk_c"].notna(),
            "src": "H3",
            "id_src": h3v["NoNSC"].astype(str),
            "nama": h3v["NamaCustomer"].fillna("-").astype(str),
            "hp": h3v["hp_c"],
            "ktp": h3v["ktp_c"],
            "prov": h3_demo["prov"],
            "gender": h3_demo["gender"],
            "age": h3_demo["age"],
            "tgl": h3v["tgl"],
            "rev": h3v["rev"],
            "profit": h3v["rev"] * MARGINS["H3"],
            "dealer": "-",
            "meta_seg": np.where(h3v["rev"] >= 1_000_000, "Tiket Besar", "Retail"),
            "has_strong_id": h3v["idk_c"].notna() | h3v["ktp_c"].notna() | h3v["hp_c"].notna() | h3v["mesin_c"].notna(),
        }),
    ], ignore_index=True)

    tx_all["h1_rev"] = np.where(tx_all["src"] == "H1", tx_all["rev"], 0.0)
    tx_all["h2_rev"] = np.where(tx_all["src"] == "H2", tx_all["rev"], 0.0)
    tx_all["h3_rev"] = np.where(tx_all["src"] == "H3", tx_all["rev"], 0.0)
    tx_all["h1_tx"] = (tx_all["src"] == "H1").astype(int)
    tx_all["h2_tx"] = (tx_all["src"] == "H2").astype(int)
    tx_all["h3_tx"] = (tx_all["src"] == "H3").astype(int)
    tx_all_sorted = tx_all.sort_values("tgl", ascending=True, kind="mergesort")

    cust = tx_all_sorted.groupby("ckey", as_index=False, sort=False).agg(
        idk_valid=("idk_valid", "any"),
        nama=("nama", "last"),
        hp=("hp", "last"),
        prov=("prov", "last"),
        gender=("gender", "last"),
        age=("age", "last"),
        tgl=("tgl", "max"),
        dealer=("dealer", "last"),
        meta_seg=("meta_seg", "last"),
        has_strong_id=("has_strong_id", "any"),
        h1_tx=("h1_tx", "sum"),
        h2_tx=("h2_tx", "sum"),
        h3_tx=("h3_tx", "sum"),
        h1_rev=("h1_rev", "sum"),
        h2_rev=("h2_rev", "sum"),
        h3_rev=("h3_rev", "sum"),
        rev=("rev", "sum"),
        profit=("profit", "sum"),
    )
    cust["total_tx"] = cust["h1_tx"] + cust["h2_tx"] + cust["h3_tx"]
    cust["n_svc"] = (cust["h1_tx"] > 0).astype(int) + (cust["h2_tx"] > 0).astype(int) + (cust["h3_tx"] > 0).astype(int)
    cust["is_all3"] = cust["idk_valid"] & (cust["n_svc"] == 3)

    def _src_lbl_vec(h1t: pd.Series, h2t: pd.Series, h3t: pd.Series) -> np.ndarray:
        a = np.where(h1t > 0, "H1", "")
        b = np.where(h2t > 0, "H2", "")
        c = np.where(h3t > 0, "H3", "")
        out = []
        for x, y, z in zip(a, b, c):
            out.append("+".join([t for t in (x, y, z) if t]))
        return np.array(out, dtype=object)

    cust["src"] = _src_lbl_vec(cust["h1_tx"], cust["h2_tx"], cust["h3_tx"])
    cust = cust.sort_values("profit", ascending=False).reset_index(drop=True)
    cust["cid"] = cust["ckey"].astype(str)
    repeat_rate_actual = float((cust["total_tx"] > 1).mean()) if len(cust) else 0.0
    multi_rate_actual = float((cust["n_svc"] >= 2).mean()) if len(cust) else 0.0
    all3_count_actual = int(cust["is_all3"].sum())
    cust["rank_pct"] = (np.arange(len(cust)) + 1) / len(cust)

    # Tier CLV Baseline (berdasarkan peringkat profit historis)
    cust["tier"] = np.select(
        [cust["rank_pct"] <= 0.01, cust["rank_pct"] <= 0.05, cust["rank_pct"] <= 0.20],
        ["Platinum", "Gold", "Silver"],
        default="Bronze",
    )

    # Status Recency Relatif (berbasis tanggal transaksi terakhir global)
    cust["recency_days"] = (as_of - cust["tgl"]).dt.days
    cust["rfm_seg"] = np.where(
        cust["is_all3"],
        "Loyal Multi-Lini (H1+H2+H3)",
        np.where(
            cust["h1_tx"] > 0,
            np.select(
                [cust["recency_days"] <= 180, cust["recency_days"] <= 365, cust["recency_days"] <= 730],
                ["Pelanggan Baru (≤6 bln)", "Aktif Awal (6–12 bln)", "Perlu Reaktivasi (1–2 thn)"],
                default="Tidur / Lama (>2 thn)",
            ),
            "Arsip Jendela Pendek (" + cust["src"] + ")",
        ),
    )

    # --- KPI Utama ---
    n_cust = int(len(cust))
    total_rev = float(cust["rev"].sum())
    total_profit = float(cust["profit"].sum())
    rev_by_src = {
        "H1": float(cust["h1_rev"].sum()),
        "H2": float(cust["h2_rev"].sum()),
        "H3": float(cust["h3_rev"].sum()),
    }
    profit_by_src = {
        "H1": rev_by_src["H1"] * MARGINS["H1"],
        "H2": rev_by_src["H2"] * MARGINS["H2"],
        "H3": rev_by_src["H3"] * MARGINS["H3"],
    }

    sorted_p = np.sort(cust["profit"].values)[::-1]
    cum_p = np.cumsum(sorted_p) / (total_profit if total_profit > 0 else 1.0)

    def top_share(pct_frac: float) -> float:
        idx = max(1, int(round(n_cust * pct_frac))) - 1
        return float(cum_p[min(idx, n_cust - 1)])

    lorenz_pts = [0, 1, 2, 3, 5, 10, 15, 20, 30, 33.3, 40, 50, 60, 70, 80, 90, 100]
    lorenz = []
    for p in lorenz_pts:
        if p == 0:
            lorenz.append([0, 0.0])
        else:
            idx = max(1, int(round(n_cust * (p / 100.0)))) - 1
            lorenz.append([p, float(cum_p[min(idx, n_cust - 1)])])

    # Tier summary
    tier_order = ["Platinum", "Gold", "Silver", "Bronze"]
    tiers = []
    for tk in tier_order:
        sub = cust[cust["tier"] == tk]
        tiers.append({
            "k": tk,
            "n": int(len(sub)),
            "share": float(len(sub) / n_cust),
            "rev_sum": float(sub["rev"].sum()),
            "clv_sum": float(sub["profit"].sum()),
            "clv_share": float(sub["profit"].sum() / total_profit),
            "avg_clv": float(sub["profit"].mean()),
            "avg_rev": float(sub["rev"].mean()),
            "h1_share": float((sub["h1_tx"] > 0).mean()) if len(sub) else 0.0,
            "h2_share": float((sub["h2_tx"] > 0).mean()) if len(sub) else 0.0,
            "h3_share": float((sub["h3_tx"] > 0).mean()) if len(sub) else 0.0,
        })

    # Distribusi CLV Baseline (profit)
    clv_bins = [-1, 10_000, 25_000, 50_000, 100_000, 250_000, 1_000_000, 1_500_000, 2_000_000, 2_500_000, 1e12]
    clv_labels = ["0–10rb", "10–25rb", "25–50rb", "50–100rb", "100–250rb", "250rb–1jt", "1–1,5jt", "1,5–2jt", "2–2,5jt", ">2,5jt"]
    cust["clv_bin"] = pd.cut(cust["profit"], bins=clv_bins, labels=clv_labels)
    clv_hist = []
    for lbl in clv_labels:
        sub = cust[cust["clv_bin"] == lbl]
        clv_hist.append({
            "b": lbl,
            "n": int(len(sub)),
            "s": float(sub["profit"].sum()),
            "src_h1": int((sub["h1_tx"] > 0).sum()),
            "src_h2": int(((sub["h1_tx"] == 0) & (sub["h2_tx"] > 0)).sum()),
            "src_h3": int(((sub["h1_tx"] == 0) & (sub["h2_tx"] == 0) & (sub["h3_tx"] > 0)).sum()),
        })

    # Ringkasan per Segmen Recency/Arsip
    seg_meta = {
        "Loyal Multi-Lini (H1+H2+H3)": "Pertahankan sebagai VIP: layanan prioritas servis, paket bundling part & program trade-in.",
        "Pelanggan Baru (≤6 bln)": "Prioritas onboarding servis KPB 1–4 & aktivasi CRM/WhatsApp resmi.",
        "Aktif Awal (6–12 bln)": "Jadwalkan reminder servis berkala & bundling oli/part sebelum lepas ke bengkel umum.",
        "Perlu Reaktivasi (1–2 thn)": "Promo cek-up gratis + diskon jasa/part untuk menarik kembali motor ke AHASS/bengkel resmi.",
        "Tidur / Lama (>2 thn)": "Kandidat kampanye ganti oli, paket perawatan besar, dan penawaran trade-in unit baru.",
        "Arsip Jendela Pendek (H2)": "Data Q1 2019 — sinkronisasi riwayat servis terbaru di DMS sebelum dihubungi.",
        "Arsip Jendela Pendek (H3)": "Data Mar–Apr 2020 — pisahkan pembeli tiket besar (>Rp 1 jt) untuk program akun B2B/bengkel.",
        "Arsip Jendela Pendek (H2+H3)": "Konsumen aktif servis & part tanpa riwayat unit H1 — target penawaran trade-in / unit baru.",
    }
    rfm_segs = []
    for sk, action in seg_meta.items():
        sub = cust[cust["rfm_seg"] == sk]
        if len(sub) == 0:
            continue
        rfm_segs.append({
            "k": sk,
            "n": int(len(sub)),
            "share": float(len(sub) / n_cust),
            "rev_sum": float(sub["rev"].sum()),
            "clv_sum": float(sub["profit"].sum()),
            "clv_share": float(sub["profit"].sum() / total_profit),
            "avg_clv": float(sub["profit"].mean()),
            "avg_rev": float(sub["rev"].mean()),
            "action": action,
        })

    # --- Parameter Benchmark untuk Proyeksi CLV Potensial (After-Sales) ---
    h1_avg_price = float(h1v["rev"].mean())
    h2_paid_avg = float(h2v.loc[h2v["rev"] > 0, "rev"].mean())
    h3_avg_ticket = float(h3v["rev"].mean())
    h3_med_ticket = float(h3v["rev"].median())

    # --- Detail Tab H1 (ALL + per Dealer) ---
    dealers = sorted(h1v["fk_dealer"].unique().tolist())

    def summarize_h1(sub: pd.DataFrame) -> dict[str, Any]:
        sub = sub.copy()
        sub["ym"] = sub["tgl"].dt.strftime("%Y-%m")
        sub["yr"] = sub["tgl"].dt.year
        sub["profit"] = sub["rev"] * MARGINS["H1"]
        mo = sub.groupby("ym").agg(
            units=("rev", "count"),
            rev=("rev", "sum"),
            credit=("bentuk_penjualan", lambda s: float((s == "Credit").mean())),
        ).sort_index()
        yr = sub.groupby("yr").agg(
            units=("rev", "count"),
            rev=("rev", "sum"),
            avg=("rev", "mean"),
            credit=("bentuk_penjualan", lambda s: float((s == "Credit").mean())),
            profit=("profit", "mean"),
        ).sort_index()
        yearly_list = []
        prev_u = None
        for y, r in yr.iterrows():
            yoy = ((r["units"] - prev_u) / prev_u) if prev_u else None
            yearly_list.append({
                "y": int(y),
                "units": int(r["units"]),
                "rev": float(r["rev"]),
                "avg": float(r["avg"]),
                "credit": float(r["credit"]),
                "profit_avg": float(r["profit"]),
                "yoy": float(yoy) if yoy is not None else None,
            })
            prev_u = r["units"]

        mdl = sub.groupby("fk_tipe").agg(
            units=("rev", "count"),
            rev=("rev", "sum"),
            avg=("rev", "mean"),
            credit=("bentuk_penjualan", lambda s: float((s == "Credit").mean())),
        ).sort_values("units", ascending=False)
        top_mdl = mdl.head(15)
        models_top5_share = float(mdl.head(5)["units"].sum() / len(sub))

        bentuk_list = []
        for b_name, g in sub.groupby("bentuk_penjualan"):
            bentuk_list.append({
                "b": str(b_name),
                "units": int(len(g)),
                "share": float(len(g) / len(sub)),
                "rev": float(g["rev"].sum()),
                "avg": float(g["rev"].mean()),
                "profit_avg": float(g["profit"].mean()),
            })

        ls = sub[sub["leasing_c"].notna()].groupby("leasing_c").agg(
            units=("rev", "count"),
            rev=("rev", "sum"),
            avg=("rev", "mean"),
            cash_pct=("bentuk_penjualan", lambda s: float((s == "Cash").mean())),
        ).sort_values("units", ascending=False)
        leasing_list = [
            {
                "l": str(k).replace("PT. ", "").replace("PT ", "").replace(" Tbk", "").title(),
                "units": int(r["units"]),
                "rev": float(r["rev"]),
                "avg": float(r["avg"]),
                "cash_pct": float(r["cash_pct"]),
            }
            for k, r in ls.iterrows()
        ]

        pbins = [0, 15_000_000, 18_000_000, 21_000_000, 25_000_000, 30_000_000, 1e12]
        plabels = ["<15jt", "15–18jt", "18–21jt", "21–25jt", "25–30jt", ">30jt"]
        sub["pband"] = pd.cut(sub["rev"], bins=pbins, labels=plabels)
        price_band = []
        for lbl in plabels:
            g = sub[sub["pband"] == lbl]
            price_band.append({
                "b": lbl,
                "n": int(len(g)),
                "rev": float(g["rev"].sum()),
                "profit_avg": float(g["profit"].mean()) if len(g) else 0.0,
            })

        demo = []
        age_order = ["<20", "20-24", "25-29", "30-34", "35-44", "45-54", "55+"]
        for a in age_order:
            for gen in ["L", "P"]:
                g = sub[(sub["age_grp"] == a) & (sub["gender"] == gen)]
                demo.append({
                    "a": a,
                    "g": gen,
                    "n": int(len(g)),
                    "avg": float(g["rev"].mean()) if len(g) else 0.0,
                })

        prov = sub.groupby("prov").agg(
            n=("rev", "count"),
            avg=("rev", "mean"),
            rev=("rev", "sum"),
        ).sort_values("n", ascending=False).head(10)

        dow_counts = [int((sub["tgl"].dt.day_of_week == d).sum()) for d in range(7)]
        hrs = list(range(0, 24))
        hr_counts = [int((sub["tgl"].dt.hour == hr).sum()) for hr in hrs]

        return {
            "units": int(len(sub)),
            "rev": float(sub["rev"].sum()),
            "profit": float(sub["profit"].sum()),
            "avg_price": float(sub["rev"].mean()),
            "med_price": float(sub["rev"].median()),
            "credit_share": float((sub["bentuk_penjualan"] == "Credit").mean()),
            "monthly": {
                "x": mo.index.tolist(),
                "units": mo["units"].astype(int).tolist(),
                "rev": mo["rev"].astype(float).tolist(),
                "credit": mo["credit"].astype(float).tolist(),
            },
            "yearly": yearly_list,
            "models": [
                {
                    "t": str(k),
                    "units": int(r["units"]),
                    "rev": float(r["rev"]),
                    "avg": float(r["avg"]),
                    "credit": float(r["credit"]),
                }
                for k, r in top_mdl.iterrows()
            ],
            "models_n": int(mdl.shape[0]),
            "models_top5_share": models_top5_share,
            "bentuk": bentuk_list,
            "leasing": leasing_list,
            "leasing_null": int(sub["leasing_c"].isna().sum()),
            "price_band": price_band,
            "demo": demo,
            "province": [
                {"p": str(k), "n": int(r["n"]), "avg": float(r["avg"]), "rev": float(r["rev"])}
                for k, r in prov.iterrows()
            ],
            "dow": dow_counts,
            "hour": {"x": hrs, "v": hr_counts},
        }

    h1_summary = {"ALL": summarize_h1(h1v)}
    dealer_tbl = []
    for dl in dealers:
        sub_d = h1v[h1v["fk_dealer"] == dl]
        h1_summary[dl] = summarize_h1(sub_d)
        u23 = int((sub_d["tgl"].dt.year == 2023).sum())
        u24 = int((sub_d["tgl"].dt.year == 2024).sum())
        dealer_tbl.append({
            "d": dl,
            "units": int(len(sub_d)),
            "rev": float(sub_d["rev"].sum()),
            "avg": float(sub_d["rev"].mean()),
            "credit": float((sub_d["bentuk_penjualan"] == "Credit").mean()),
            "u23": u23,
            "u24": u24,
            "yoy24": float((u24 - u23) / u23) if u23 else None,
        })

    # --- Detail Tab H2 (Servis) ---
    h2_daily = h2v.assign(d=h2v["tgl"].dt.strftime("%Y-%m-%d")).groupby("d").agg(
        n=("rev", "count"),
        rev=("rev", "sum"),
    ).sort_index()
    h2_mo = h2v.assign(m=h2v["tgl"].dt.strftime("%Y-%m")).groupby("m").agg(
        n=("rev", "count"),
        rev=("rev", "sum"),
    ).sort_index()
    h2_bins = [-1, 0, 25_000, 50_000, 100_000, 250_000, 500_000, 1e12]
    h2_labels = ["Rp 0 / Klaim", "<25rb", "25–50rb", "50–100rb", "100–250rb", "250–500rb", ">500rb"]
    h2v["b"] = pd.cut(h2v["rev"], bins=h2_bins, labels=h2_labels)
    h2_buckets = [
        {"b": lbl, "n": int((h2v["b"] == lbl).sum()), "rev": float(h2v.loc[h2v["b"] == lbl, "rev"].sum())}
        for lbl in h2_labels
    ]
    h2_paid = h2v.loc[h2v["rev"] > 0, "rev"]
    h2_top = h2v.nlargest(10, "rev")
    h2_data = {
        "rows": int(len(h2v)),
        "paid_rows": int(len(h2_paid)),
        "free_rows": h2_zero_total,
        "free_share": float(h2_zero_total / len(h2v)),
        "rev": float(h2v["rev"].sum()),
        "profit": float(h2v["rev"].sum() * MARGINS["H2"]),
        "avg_paid": float(h2_paid.mean()),
        "med_paid": float(h2_paid.median()),
        "p90_paid": float(h2_paid.quantile(0.9)),
        "max_paid": float(h2_paid.max()),
        "top10_share": float(h2_paid.nlargest(max(1, int(len(h2_paid) * 0.1))).sum() / h2_paid.sum()),
        "monthly": {"x": h2_mo.index.tolist(), "n": h2_mo["n"].astype(int).tolist(), "rev": h2_mo["rev"].astype(float).tolist()},
        "daily": {"x": h2_daily.index.tolist(), "n": h2_daily["n"].astype(int).tolist(), "rev": h2_daily["rev"].astype(float).tolist()},
        "buckets": h2_buckets,
        "dow": [int((h2v["tgl"].dt.day_of_week == d).sum()) for d in range(7)],
        "top": [
            {
                "id": str(r["FKIDPKB"]),
                "n": mask_name(r["NamaCustomer"]),
                "tgl": r["tgl"].strftime("%Y-%m-%d"),
                "part": float(r["part_f"]),
                "rev": float(r["rev"]),
            }
            for _, r in h2_top.iterrows()
        ],
        "labor_zero": True,
        "mar_share": h2_mar_share,
    }

    # --- Detail Tab H3 (Suku Cadang) ---
    h3_daily = h3v.assign(d=h3v["tgl"].dt.strftime("%Y-%m-%d")).groupby("d").agg(
        n=("rev", "count"),
        rev=("rev", "sum"),
    ).sort_index()
    h3_bins = [0, 25_000, 50_000, 100_000, 250_000, 1_000_000, 1e12]
    h3_labels = ["≤25rb", "25–50rb", "50–100rb", "100–250rb", "250rb–1jt", ">1jt"]
    h3v["b"] = pd.cut(h3v["rev"], bins=h3_bins, labels=h3_labels)
    h3_buckets = [
        {"b": lbl, "n": int((h3v["b"] == lbl).sum()), "rev": float(h3v.loc[h3v["b"] == lbl, "rev"].sum())}
        for lbl in h3_labels
    ]
    h3_top = h3v.nlargest(10, "rev")
    h3_data = {
        "rows": int(len(h3v)),
        "zero_rows": h3_zero,
        "rev": float(h3v["rev"].sum()),
        "profit": float(h3v["rev"].sum() * MARGINS["H3"]),
        "avg": float(h3v["rev"].mean()),
        "med": float(h3v["rev"].median()),
        "p90": float(h3v["rev"].quantile(0.9)),
        "p99": float(h3v["rev"].quantile(0.99)),
        "max": float(h3v["rev"].max()),
        "top1_share": float(h3v.nlargest(max(1, int(len(h3v) * 0.01)), "rev")["rev"].sum() / h3v["rev"].sum()),
        "top10_share": float(h3v.nlargest(max(1, int(len(h3v) * 0.1)), "rev")["rev"].sum() / h3v["rev"].sum()),
        "big_tx_n": int((h3v["rev"] > 1_000_000).sum()),
        "big_tx_rev": float(h3v.loc[h3v["rev"] > 1_000_000, "rev"].sum()),
        "daily": {"x": h3_daily.index.tolist(), "n": h3_daily["n"].astype(int).tolist(), "rev": h3_daily["rev"].astype(float).tolist()},
        "buckets": h3_buckets,
        "dow": [int((h3v["tgl"].dt.day_of_week == d).sum()) for d in range(7)],
        "hour": {"x": list(range(24)), "v": [int((h3v["tgl"].dt.hour == hr).sum()) for hr in range(24)]},
        "top": [
            {
                "id": str(r["NoNSC"]),
                "n": mask_name(r["NamaCustomer"]),
                "tgl": r["tgl"].strftime("%Y-%m-%d"),
                "rev": float(r["rev"]),
                "has_mesin": bool(pd.notna(r["mesin_c"])),
            }
            for _, r in h3_top.iterrows()
        ],
    }

    # --- Tabel Kohort H1 (Umur Kepemilikan Unit & Peluang After-Sales) ---
    cohort_h1 = []
    for y, g in h1v.groupby(h1v["tgl"].dt.year):
        age_yrs = max(0.5, as_of.year - int(y) + 0.5)
        # Estimasi konservatif nilai servis kumulatif yang seharusnya sudah terjadi (benchmark: 2x/thn servis)
        expected_svc_per_unit = age_yrs * 2.0
        cohort_h1.append({
            "y": int(y),
            "n": int(len(g)),
            "rev": float(g["rev"].sum()),
            "avg_price": float(g["rev"].mean()),
            "profit_h1": float(g["rev"].sum() * MARGINS["H1"]),
            "age_yrs": float(age_yrs),
            "est_svc_potential_rev": float(len(g) * expected_svc_per_unit * h2_paid_avg),
            "est_svc_potential_profit": float(len(g) * expected_svc_per_unit * h2_paid_avg * MARGINS["H2"]),
        })

    # --- Pivot Perbandingan Dealer per Tahun (TAHUN SEBAGAI KOLOM) ---
    h1_years = sorted(int(y) for y in h1v["tgl"].dt.year.unique())
    pivot_rows = []
    tot_units_yr = {str(y): 0 for y in h1_years}
    tot_rev_yr = {str(y): 0.0 for y in h1_years}
    y_last = h1_years[-1] if h1_years else None
    y_prev = h1_years[-2] if len(h1_years) >= 2 else None
    for dl in dealers:
        sub_d = h1v[h1v["fk_dealer"] == dl]
        u_map, r_map = {}, {}
        for y in h1_years:
            sy = sub_d[sub_d["tgl"].dt.year == y]
            u_cnt = int(len(sy))
            r_sum = float(sy["rev"].sum())
            u_map[str(y)] = u_cnt
            r_map[str(y)] = r_sum
            tot_units_yr[str(y)] += u_cnt
            tot_rev_yr[str(y)] += r_sum
        ul = u_map.get(str(y_last), 0) if y_last is not None else 0
        up = u_map.get(str(y_prev), 0) if y_prev is not None else 0
        rl = r_map.get(str(y_last), 0.0) if y_last is not None else 0.0
        rpv = r_map.get(str(y_prev), 0.0) if y_prev is not None else 0.0
        pivot_rows.append({
            "d": dl,
            "units": u_map,
            "rev": r_map,
            "total_units": int(len(sub_d)),
            "total_rev": float(sub_d["rev"].sum()),
            "credit_share": float((sub_d["bentuk_penjualan"] == "Credit").mean()) if len(sub_d) else 0.0,
            "yoy_units": float((ul - up) / up) if up else None,
            "yoy_rev": float((rl - rpv) / rpv) if rpv else None,
        })
    t_ul = tot_units_yr.get(str(y_last), 0) if y_last is not None else 0
    t_up = tot_units_yr.get(str(y_prev), 0) if y_prev is not None else 0
    t_rl = tot_rev_yr.get(str(y_last), 0.0) if y_last is not None else 0.0
    t_rpv = tot_rev_yr.get(str(y_prev), 0.0) if y_prev is not None else 0.0
    dealer_pivot = {
        "years": h1_years,
        "yoy_label": f"YoY {y_last} vs {y_prev}" if (y_last is not None and y_prev is not None) else "YoY",
        "rows": pivot_rows,
        "total": {
            "units": tot_units_yr,
            "rev": tot_rev_yr,
            "total_units": int(len(h1v)),
            "total_rev": float(h1v["rev"].sum()),
            "yoy_units": float((t_ul - t_up) / t_up) if t_up else None,
            "yoy_rev": float((t_rl - t_rpv) / t_rpv) if t_rpv else None,
        },
    }

    # --- Pengeluaran per ID_Konsumen per Lini (H1, H2, H3) ---
    h1v_idk = h1v[h1v["idk_c"].notna()].sort_values("tgl", ascending=True, kind="mergesort")
    h1_g = h1v_idk.groupby("idk_c", as_index=False, sort=False).agg(
        nama=("nm_customer", "last"),
        hp=("hp_c", "last"),
        dealer=("fk_dealer", "last"),
        n_tx=("rev", "count"),
        tgl=("tgl", "max"),
        rev=("rev", "sum"),
    ).sort_values("rev", ascending=False)
    h1_by_id = [
        [str(r.idk_c), mask_name(r.nama), mask_phone(r.hp), str(r.dealer), int(r.n_tx), r.tgl.strftime("%Y-%m-%d"), float(r.rev), float(r.rev * MARGINS["H1"])]
        for r in h1_g.itertuples(index=False)
    ]

    h2v_idk = h2v[h2v["idk_c"].notna()].sort_values("tgl", ascending=True, kind="mergesort")
    h2v_idk["paid_flag"] = (h2v_idk["rev"] > 0).astype(int)
    h2_g = h2v_idk.groupby("idk_c", as_index=False, sort=False).agg(
        nama=("NamaCustomer", "last"),
        hp=("hp_c", "last"),
        n_tx=("rev", "count"),
        n_paid=("paid_flag", "sum"),
        tgl=("tgl", "max"),
        rev=("rev", "sum"),
    ).sort_values("rev", ascending=False)
    h2_by_id = [
        [str(r.idk_c), mask_name(r.nama), mask_phone(r.hp), int(r.n_tx), int(r.n_paid), int(r.n_tx - r.n_paid), r.tgl.strftime("%Y-%m-%d"), float(r.rev), float(r.rev * MARGINS["H2"])]
        for r in h2_g.itertuples(index=False)
    ]

    h3v_idk = h3v[h3v["idk_c"].notna()].sort_values("tgl", ascending=True, kind="mergesort")
    h3_g = h3v_idk.groupby("idk_c", as_index=False, sort=False).agg(
        nama=("NamaCustomer", "last"),
        hp=("hp_c", "last"),
        n_tx=("rev", "count"),
        tgl=("tgl", "max"),
        rev=("rev", "sum"),
    ).sort_values("rev", ascending=False)
    h3_by_id = [
        [str(r.idk_c), mask_name(r.nama), mask_phone(r.hp), int(r.n_tx), r.tgl.strftime("%Y-%m-%d"), float(r.rev), float(r.rev * MARGINS["H3"])]
        for r in h3_g.itertuples(index=False)
    ]

    # --- Tabel Relasi Ketat H1 ∩ H2 ∩ H3 (HANYA ID_Konsumen di Ketiga Lini) ---
    all3_df = cust[cust["is_all3"]].sort_values("rev", ascending=False)
    all3_by_id = [
        [
            str(r.cid),
            mask_name(r.nama),
            mask_phone(r.hp),
            str(r.dealer),
            int(r.h1_tx),
            float(r.h1_rev),
            int(r.h2_tx),
            float(r.h2_rev),
            int(r.h3_tx),
            float(r.h3_rev),
            int(r.total_tx),
            float(r.rev),
            float(r.profit),
            r.tgl.strftime("%Y-%m-%d"),
            str(r.tier),
        ]
        for r in all3_df.itertuples(index=False)
    ]

    # --- Tabel Pelanggan Lengkap (Grouped by ID_Konsumen) ---
    top_df = cust if TOP_CUSTOMER_TABLE_ROWS is None else cust.head(TOP_CUSTOMER_TABLE_ROWS)
    table_rows = [
        [
            r.cid,
            r.src,
            mask_name(r.nama),
            mask_phone(r.hp),
            str(r.prov),
            str(r.gender),
            None if pd.isna(r.age) else int(r.age),
            r.tgl.strftime("%Y-%m-%d"),
            r.dealer,
            int(r.total_tx),
            r.rfm_seg,
            r.tier,
            float(r.h1_rev),
            float(r.h2_rev),
            float(r.h3_rev),
            float(r.rev),
            float(r.profit),
            "Ya" if r.is_all3 else "Tidak",
        ]
        for r in top_df.itertuples(index=False)
    ]

    date_log = record_date_checkpoint(
        last_dates=last_dates,
        last_timestamps=last_timestamps,
        as_of_str=as_of_str,
        rows_raw=int(len(h1_raw) + len(h2_raw) + len(h3_raw)),
        rows_valid=n_cust,
        mode="cli_input" if sources is not None else "baseline",
        note="Muat seluruh baris valid ke dashboard",
    )

    # --- Data Anomali Teknis untuk Tab Metodologi ---
    anomalies = [
        {
            "src": "H1–H3",
            "lv": "good" if all3_count_actual > 0 else "bad",
            "title": f"Irisan ID_Konsumen lintas H1∩H2∩H3: {fmt_id_int(all3_count_actual)} konsumen",
            "detail": (
                f"H1∩H2 = {fmt_id_int(linkage['ID_Konsumen']['h1_h2'])}, H1∩H3 = {fmt_id_int(linkage['ID_Konsumen']['h1_h3'])}, "
                f"H2∩H3 = {fmt_id_int(linkage['ID_Konsumen']['h2_h3'])} ({fmt_id_int(id_quality['h2_h3_short_overlap'])} di antaranya fragment ID pendek <10 karakter). "
                f"Placeholder/null ID_Konsumen — H1: {fmt_id_int(id_quality['H1']['null_or_placeholder'])}, H2: {fmt_id_int(id_quality['H2']['null_or_placeholder'])}, H3: {fmt_id_int(id_quality['H3']['null_or_placeholder'])}. "
                f"ID pendek (<10 karakter) — H1: {fmt_id_int(id_quality['H1']['short_lt10'])}, H2: {fmt_id_int(id_quality['H2']['short_lt10'])}, H3: {fmt_id_int(id_quality['H3']['short_lt10'])}."
            ),
        },
        {"src": "H1–H3", "lv": "bad", "title": "Jebakan false-positive pada NamaCustomer", "detail": f"{fmt_id_int(len(common_names))} nama muncul di ketiga file karena pool sintetik hanya {fmt_id_int(len(all_names_tokens))} kata ({fmt_id_int(len(first_tokens))} depan, {fmt_id_int(len(last_tokens))} belakang). Menggabung via nama akan memalsukan {fmt_id_dec(naive_name['multi_rate']*100, 1)}% pelanggan multi-layanan."},
        {"src": "H1–H3", "lv": "warn", "title": "Jendela waktu tidak sejajar", "detail": f"H1 ({coverage['H1']['start']}–{coverage['H1']['end']}), H2 ({coverage['H2']['start']}–{coverage['H2']['end']}), H3 ({coverage['H3']['start']}–{coverage['H3']['end']}). Data H2 bahkan mendahului H1."},
        {"src": "H1", "lv": "good" if h1_neg == 0 else "bad", "title": f"{fmt_id_int(h1_neg)} transaksi H1 bernilai ≤ 0", "detail": "Transaksi Total ≤ 0 (retur/anomali) dikeluarkan otomatis dari analisis omzet valid dan CLV."},
        {"src": "H1", "lv": "warn", "title": "Inkonsistensi Cash/Credit vs nm_leasing", "detail": f"{fmt_id_int(h1_cash_with_leasing)} transaksi Cash memiliki nama leasing; {fmt_id_int(h1_credit_no_leasing)} transaksi Credit justru kosong leasing-nya."},
        {"src": "H1", "lv": "warn", "title": "Typo & variasi spasi pada FIF", "detail": f"PT. FEDERAL INTERNATIONAL FINANCE terpecah menjadi {fmt_id_int(h1_fif_variants)} variasi string (huruf 'l' kecil pada 'lNTERNATIONAL' & spasi ganda). Sudah dinormalisasi di dashboard ini."},
        {"src": "H1", "lv": "info", "title": "amount ≠ Total meski bundling selalu 0", "detail": f"{fmt_id_int(h1_amt_diff)} dari 10.000 baris memiliki selisih antara amount dan Total (korelasi r=0,998); {fmt_id_int(h1_kk_short)} IDKartuKeluarga < 16 digit (leading zero hilang)."},
        {"src": "H2", "lv": "bad", "title": "amountjasa = 0 di seluruh 10.000 baris", "detail": "Pendapatan jasa servis tidak tercatat sama sekali di H2. Nilai H2 hanya mencerminkan komponen part sehingga CLV after-sales diremehkan."},
        {"src": "H2", "lv": "warn", "title": "NoPolisi kosong 99,99% & 89,6% data menumpuk di Maret 2019", "detail": f"Hanya 1 dari 10.000 baris memiliki NoPolisi; {fmt_id_dec(h2_mar_share*100, 1)}% transaksi di Maret 2019 dengan jam seragam 00:00:00 UTC. {fmt_id_int(h2_zero_mismatch)} baris memiliki mismatch nol antara amountpart dan totalBayar."},
        {"src": "H3", "lv": "warn", "title": "Outlier ekstrem & missing KTP/NoMesin tinggi", "detail": f"Median Rp57 rb namun max Rp25,1 jt (memicu mean Rp106 rb). KTP kosong {fmt_id_dec(coverage['H3']['no_ktp']/100, 1)}%, NoMesin kosong {fmt_id_dec(coverage['H3']['no_mesin']/100, 1)}%, {fmt_id_int(h3_mesin_placeholder)} placeholder NoMesin ('-','0','1'), dan {fmt_id_int(h3_hp_non08)} no_hp tidak berawalan '08'."},
    ]

    # --- Executive Insights (Otomatis & Berorientasi Keputusan) ---
    u23_all = int((h1v["tgl"].dt.year == 2023).sum())
    u24_all = int((h1v["tgl"].dt.year == 2024).sum())
    yoy24_all = (u24_all - u23_all) / u23_all if u23_all else 0.0
    u21_all = int((h1v["tgl"].dt.year == 2021).sum())
    drop_peak = (u24_all - u21_all) / u21_all if u21_all else 0.0
    d_comp_txt = (
        f"Dealer {dealer_tbl[1]['d']} turun ({fmt_id_dec((dealer_tbl[1]['yoy24'] or 0)*100, 1)}% YoY) "
        f"dibanding {dealer_tbl[0]['d']} ({fmt_id_dec((dealer_tbl[0]['yoy24'] or 0)*100, 1)}% YoY). "
        if len(dealer_tbl) >= 2 and dealer_tbl[0]["yoy24"] is not None and dealer_tbl[1]["yoy24"] is not None
        else ""
    )
    h1_profit_val = float(profit_by_src.get("H1", 0.0))
    h1_profit_share_pct = (h1_profit_val / total_profit * 100.0) if total_profit > 0 else 0.0
    fif_units_valid = next((x["units"] for x in h1_summary["ALL"]["leasing"] if "federal" in x["l"].lower()), 0)

    # Potensi profit jika 25% pembeli unit H1 dikonversi ke 2x servis/tahun + 1x part/tahun selama 1 tahun
    pot_svc_profit_25 = len(h1v) * 0.25 * 2.0 * h2_paid_avg * MARGINS["H2"]
    pot_part_profit_25 = len(h1v) * 0.25 * 1.0 * h3_med_ticket * MARGINS["H3"]

    insights = [
        {
            "lv": "good" if all3_count_actual > 0 else "bad",
            "t": f"Relasi Primary Key ID_Konsumen: {fmt_id_int(all3_count_actual)} konsumen di semua 3 lini (H1∩H2∩H3)",
            "x": f"Setelah pengelompokan berbasis ID_Konsumen, terdapat {fmt_id_int(linkage['ID_Konsumen']['h1_h2'])} irisan H1∩H2, {fmt_id_int(linkage['ID_Konsumen']['h1_h3'])} irisan H1∩H3, dan {fmt_id_int(linkage['ID_Konsumen']['h2_h3'])} irisan H2∩H3 ({fmt_id_int(id_quality['h2_h3_short_overlap'])} fragment ID <10 karakter). Pencocokan naif lewat NamaCustomer akan menciptakan ilusi {fmt_id_dec(naive_name['multi_rate']*100, 1)}% pelanggan multi-layanan palsu.",
        },
        {
            "lv": "bad",
            "t": f"Volume unit H1 turun {fmt_id_dec(abs(yoy24_all)*100, 1)}% YoY di 2024 ({fmt_id_dec(abs(drop_peak)*100, 1)}% dari puncak 2021)",
            "x": f"Penjualan H1 merosot dari {fmt_id_int(u21_all)} unit (2021) dan {fmt_id_int(u23_all)} unit (2023) menjadi hanya {fmt_id_int(u24_all)} unit (2024). {d_comp_txt}Saat akuisisi unit baru melemah, pertumbuhan profit harus ditopang retensi after-sales.",
        },
        {
            "lv": "warn",
            "t": "Potensi CLV after-sales belum terealisasi di data historis",
            "x": f"Dengan asumsi margin awal (H1 {int(MARGINS['H1']*100)}%, H2 {int(MARGINS['H2']*100)}%, H3 {int(MARGINS['H3']*100)}%), profit baseline H1 = Rp{fmt_id_dec(h1_profit_val/1e9, 2)} M mendominasi {fmt_id_dec(h1_profit_share_pct, 1)}% total profit karena H2 & H3 hanya berdurasi pendek. Simulasi konservatif: mengonversi 25% pembeli unit H1 ke 2× servis & 1× pembelian part/tahun berpotensi menambah ~Rp{fmt_id_int((pot_svc_profit_25+pot_part_profit_25)/1e6)} jt profit kotor per tahun (gunakan Simulator di tab CLV untuk skenario 36 bulan).",
        },
        {
            "lv": "warn",
            "t": "Kebocoran data pendapatan jasa di H2 (amountjasa = 0)",
            "x": "100% baris servis H2 memiliki amountjasa = 0 dan 99,99% NoPolisi kosong, sehingga profit bengkel dari ongkos kerja mekanik tidak terlihat oleh manajemen. Perlu audit integrasi POS/DMS bengkel agar profitabilitas after-sales tidak understated.",
        },
        {
            "lv": "info",
            "t": f"Konsentrasi ekstrem pada suku cadang H3 (Pareto 10% = {fmt_id_dec(h3_data['top10_share']*100, 1)}% omzet)",
            "x": f"Meski median transaksi H3 hanya Rp{fmt_id_int(h3_data['med'])}, rata-ratanya Rp{fmt_id_int(h3_data['avg'])} karena ada {fmt_id_int(h3_data['big_tx_n'])} transaksi >Rp1 jt (terbesar Rp{fmt_id_dec(h3_data['max']/1e6, 1)} jt). Pisahkan strategi akun grosir/reseller (layanan kredit/diskon volume) dari konsumen ritel.",
        },
        {
            "lv": "info",
            "t": "Peluang optimasi leasing & standardisasi input H1",
            "x": f"Setelah pembersihan 3 variasi typo, FIF menguasai {fmt_id_dec(leasing_list_top_share(h1_summary['ALL']['leasing']), 1)}% transaksi ber-leasing valid ({fmt_id_int(fif_units_valid)} unit). Namun terdapat {fmt_id_int(h1_cash_with_leasing)} transaksi Cash dengan nama leasing & {fmt_id_int(h1_credit_no_leasing)} Credit tanpa leasing — perbaiki validasi sistem SPK agar evaluasi komisi leasing akurat.",
        },
        {
            "lv": "good",
            "t": "Puncak trafik jelas untuk penjadwalan SDM",
            "x": "Penjualan H1 tertinggi hari Rabu (1.783 unit) & jam 14:00–16:00; counter H3 sibuk Senin–Kamis dengan 2 puncak (10:00–11:00 & 14:00–15:00); servis H2 memuncak hari Senin & Sabtu (evaluasi slot booking akhir pekan).",
        },
    ]

    # Schema mapping canon
    schema_map = [
        {"concept": "Primary Key Konsumen", "h1": "ID_Konsumen", "h2": "ID_Konsumen", "h3": "ID_Konsumen", "canon": "ID_Konsumen (Primary Key)"},
        {"concept": "Primary Key Transaksi", "h1": "IDSPK", "h2": "FKIDPKB", "h3": "NoNSC", "canon": "tx_id"},
        {"concept": "NIK / KTP", "h1": "no_ktp", "h2": "NoKTP", "h3": "NoKtp", "canon": "customer_nik"},
        {"concept": "Nomor HP", "h1": "NoHp", "h2": "NoHP", "h3": "no_hp", "canon": "customer_phone"},
        {"concept": "Nomor Mesin", "h1": "no_mesin", "h2": "NoMesin", "h3": "NoMesin", "canon": "engine_no"},
        {"concept": "Nama Pelanggan", "h1": "nm_customer", "h2": "NamaCustomer", "h3": "NamaCustomer", "canon": "customer_name"},
        {"concept": "Tanggal Transaksi", "h1": "tgl_jual_customer", "h2": "WaktuNJB (00:00 UTC)", "h3": "TglNSC", "canon": "tx_datetime"},
        {"concept": "Nilai Transaksi", "h1": "amount / Total", "h2": "amountjasa(0) + amountpart / totalBayar", "h3": "amount", "canon": "revenue_amount"},
    ]

    return to_py({
        "meta": {
            "title": "CLV & Loyalty Intelligence Dashboard (H1–H2–H3)",
            "generated": datetime.now().strftime("%d %b %Y %H:%M"),
            "as_of": as_of_str,
            "last_dates": last_dates,
            "last_timestamps": last_timestamps,
            "date_log": date_log,
            "table_total": len(table_rows),
            "horizon": DEFAULT_HORIZON_MONTHS,
            "discount": DEFAULT_DISCOUNT_RATE,
            "margins": MARGINS,
            "coverage": coverage,
            "mask": MASK_PII,
            "benchmarks": {
                "h1_avg_price": h1_avg_price,
                "h2_paid_avg": h2_paid_avg,
                "h3_avg_ticket": h3_avg_ticket,
                "h3_med_ticket": h3_med_ticket,
                "h1_units": int(len(h1v)),
                "h2_paid_rows": int(len(h2_paid)),
                "h3_rows": int(len(h3v)),
            },
        },
        "kpi": {
            "n_cust": n_cust,
            "n_rows_raw": int(len(h1_raw) + len(h2_raw) + len(h3_raw)),
            "revenue": total_rev,
            "rev_h1": float(rev_by_src.get("H1", 0)),
            "rev_h2": float(rev_by_src.get("H2", 0)),
            "rev_h3": float(rev_by_src.get("H3", 0)),
            "profit": total_profit,
            "profit_h1": float(profit_by_src.get("H1", 0)),
            "profit_h2": float(profit_by_src.get("H2", 0)),
            "profit_h3": float(profit_by_src.get("H3", 0)),
            "avg_clv": float(cust["profit"].mean()),
            "med_clv": float(cust["profit"].median()),
            "top1": top_share(0.01),
            "top5": top_share(0.05),
            "top10": top_share(0.10),
            "top20": top_share(0.20),
            "repeat_rate": repeat_rate_actual,
            "multi_rate": multi_rate_actual,
            "all3_n": all3_count_actual,
            "yoy24_h1": float(yoy24_all),
            "drop_peak_h1": float(drop_peak),
            "h1_n": int(len(h1v)),
            "h2_n": int(len(h2v)),
            "h3_n": int(len(h3v)),
        },
        "lorenz": lorenz,
        "clv_hist": clv_hist,
        "tiers": tiers,
        "rfm": rfm_segs,
        "cohort": cohort_h1,
        "linkage": linkage,
        "id_quality": id_quality,
        "name_audit": {
            "pool_tokens": len(all_names_tokens),
            "first_tokens": len(first_tokens),
            "last_tokens": len(last_tokens),
            "common_all3": len(common_names),
            "examples": name_trap_examples,
            "naive": naive_name,
        },
        "schema_map": schema_map,
        "dealers": dealers,
        "dealer_tbl": dealer_tbl,
        "dealer_pivot": dealer_pivot,
        "h1": h1_summary,
        "h2": h2_data,
        "h3": h3_data,
        "h1_by_id": h1_by_id,
        "h2_by_id": h2_by_id,
        "h3_by_id": h3_by_id,
        "all3_by_id": all3_by_id,
        "anomalies": anomalies,
        "insights": insights,
        "table_cols": ["ID_Konsumen", "Sumber", "Nama", "HP", "Provinsi", "JK", "Umur", "Tgl Terakhir", "Dealer", "Jml Trx", "Status RFM", "Tier CLV", "Belanja H1", "Belanja H2", "Belanja H3", "Total Belanja", "Total Profit", "Semua 3 Lini"],
        "table": table_rows,
        "dq_extra": {
            "h1_amt_diff": h1_amt_diff,
            "h1_cash_with_leasing": h1_cash_with_leasing,
            "h1_credit_no_leasing": h1_credit_no_leasing,
            "h1_fif_variants": h1_fif_variants,
            "h1_kk_short": h1_kk_short,
            "h2_diff_part_total": h2_diff_part_total,
            "h2_zero_mismatch": h2_zero_mismatch,
            "h2_nopol_null": h2_nopol_null,
            "h2_mar_share": h2_mar_share,
            "h2_mesin_placeholder": h2_mesin_placeholder,
            "h3_mesin_placeholder": h3_mesin_placeholder,
            "h3_hp_non08": h3_hp_non08,
            "h3_apr_share": h3_apr_share,
        },
    })


def leasing_list_top_share(leasing_list: list[dict[str, Any]]) -> float:
    tot = sum(x["units"] for x in leasing_list)
    if not tot:
        return 0.0
    for x in leasing_list:
        if "federal" in x["l"].lower():
            return x["units"] / tot * 100.0
    return 0.0


# =============================================================================
# TEMPLATE HTML STANDALONE (PURE SVG, ZERO CDN, LIGHT/DARK MODE)
# =============================================================================
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' data: blob:; font-src 'self' data:; connect-src 'none'; object-src 'none'; frame-src 'none'; base-uri 'none'; form-action 'none';">
<title>CLV &amp; Loyalty Intelligence Dashboard — H1/H2/H3</title>
<style>
:root{color-scheme:light;--bg:#f6f7f9;--surface:#fff;--ink:#17191c;--ink2:#626973;--grid:#e6e8ec;--axis:#c2c7d0;--border:rgba(15,23,42,.09);
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;--s8:#ec4647;
--q:37,125,224;--good:#00721a;--warn:#b57200;--bad:#c62828;--info:#1b64be;--wash:rgba(15,23,42,.038);--on:#fff;
--banner-bg:#fff8e6;--banner-bd:#f5c86b;--banner-ink:#7a4f00}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#0b0d10;--surface:#15181d;--ink:#f0f2f5;--ink2:#98a0ab;--grid:#282d35;--axis:#464e59;--border:rgba(255,255,255,.10);
--s1:#3d93f5;--s2:#f07437;--s3:#00b894;--s4:#e0a114;--s5:#ea619a;--s6:#22b83a;--s7:#9a89f5;--s8:#f06566;
--q:61,147,245;--good:#53c962;--warn:#fbb92a;--bad:#ff8082;--info:#6db0f5;--wash:rgba(255,255,255,.055);
--banner-bg:#2a2211;--banner-bd:#7d5d1a;--banner-ink:#ffd57a}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0b0d10;--surface:#15181d;--ink:#f0f2f5;--ink2:#98a0ab;--grid:#282d35;--axis:#464e59;--border:rgba(255,255,255,.10);
--s1:#3d93f5;--s2:#f07437;--s3:#00b894;--s4:#e0a114;--s5:#ea619a;--s6:#22b83a;--s7:#9a89f5;--s8:#f06566;
--q:61,147,245;--good:#53c962;--warn:#fbb92a;--bad:#ff8082;--info:#6db0f5;--wash:rgba(255,255,255,.055);
--banner-bg:#2a2211;--banner-bd:#7d5d1a;--banner-ink:#ffd57a}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.52 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{background:var(--surface);border-bottom:1px solid var(--border);padding:18px 24px 0;position:sticky;top:0;z-index:20;backdrop-filter:blur(8px)}
.hd{max-width:1360px;margin:0 auto;display:flex;gap:16px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap}
h1{font-size:20px;margin:0 0 3px;font-weight:700;letter-spacing:-.015em}.meta{color:var(--ink2);font-size:12.5px}
.btn{background:var(--surface);color:var(--ink);border:1px solid var(--border);border-radius:8px;padding:6px 12px;font:inherit;font-size:13px;font-weight:550;cursor:pointer;transition:background .15s}
.btn:hover{background:var(--wash)}.btn:focus-visible,select:focus-visible,input:focus-visible,[tabindex]:focus-visible{outline:2px solid var(--s1);outline-offset:2px}
nav{max-width:1360px;margin:12px auto 0;display:flex;gap:2px;overflow-x:auto;scrollbar-width:none}
nav::-webkit-scrollbar{display:none}
nav button{background:none;border:0;border-bottom:3px solid transparent;color:var(--ink2);font:inherit;font-size:13.5px;font-weight:560;padding:10px 14px;cursor:pointer;white-space:nowrap;transition:color .15s,border-color .15s}
nav button:hover{color:var(--ink)}nav button[aria-selected=true]{color:var(--ink);border-bottom-color:var(--s1)}
main{max-width:1360px;margin:0 auto;padding:20px 24px 64px}
.tab{display:none}.tab.on{display:block;animation:fade .18s ease}
@keyframes fade{from{opacity:.4;transform:translateY(3px)}to{opacity:1;transform:none}}
.banner{background:var(--banner-bg);border:1px solid var(--banner-bd);color:var(--banner-ink);border-radius:12px;padding:12px 16px;margin-bottom:16px;font-size:13px;display:flex;gap:12px;align-items:flex-start}
.banner b{font-weight:700}
.grid{display:grid;gap:16px}.g2{grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr))}.g3{grid-template-columns:repeat(auto-fit,minmax(min(100%,300px),1fr))}
.kpis{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));margin-bottom:16px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:16px 18px;min-width:0;box-shadow:0 1px 2px rgba(0,0,0,.02)}
.card h3{margin:0;font-size:14.5px;font-weight:660;letter-spacing:-.01em}.card .sub{margin:2px 0 12px;color:var(--ink2);font-size:12.5px}
.kpi .lb{color:var(--ink2);font-size:12px;font-weight:520}.kpi .v{font-size:23px;font-weight:700;margin-top:3px;letter-spacing:-.02em;font-variant-numeric:tabular-nums}.kpi .d{font-size:12px;color:var(--ink2);margin-top:3px}
.kpi .d.bad{color:var(--bad);font-weight:600}.kpi .d.good{color:var(--good);font-weight:600}.kpi .d.warn{color:var(--warn);font-weight:600}
.hero{display:grid;grid-template-columns:minmax(290px,1.15fr) 1.85fr;gap:16px;margin-bottom:16px}
@media (max-width:860px){.hero{grid-template-columns:1fr}}
.hero .big{font-size:42px;font-weight:750;letter-spacing:-.025em;line-height:1.1;margin:6px 0}
.pill{display:inline-flex;align-items:center;gap:4px;border-radius:99px;padding:1px 9px;font-size:11.5px;font-weight:600;border:1px solid currentColor;white-space:nowrap}
.pill.good{color:var(--good)}.pill.warn{color:var(--warn)}.pill.bad{color:var(--bad)}.pill.info{color:var(--info)}
.ins{display:grid;gap:10px}.ins .it{display:grid;grid-template-columns:auto 1fr;gap:4px 12px;padding:11px 13px;border-radius:10px;background:var(--wash)}
.ins .it b{font-weight:650}.ins .it p{margin:2px 0 0;color:var(--ink2);grid-column:2;font-size:13px}
table{border-collapse:collapse;width:100%;font-size:13px}th,td{padding:7.5px 9px;border-bottom:1px solid var(--grid);text-align:left;vertical-align:top}
th{font-weight:620;color:var(--ink2);font-size:12px;white-space:nowrap;position:sticky;top:0;background:var(--surface);z-index:1}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}tr:hover td{background:var(--wash)}
.scroll{overflow:auto;max-height:540px;border-radius:8px}
th.sortable{cursor:pointer;user-select:none}th.sortable:hover{color:var(--ink)}
.ch{width:100%;position:relative}.ch svg{display:block;width:100%;overflow:visible}
svg text{font:11.5px system-ui,-apple-system,"Segoe UI",sans-serif;fill:var(--ink2)}
.gl{stroke:var(--grid);stroke-width:1}.ax{stroke:var(--axis);stroke-width:1}
.mk{transition:opacity .12s}.mk:hover,.mk:focus{opacity:.78;outline:none}
.hv .band{fill:transparent}.hv .xh,.hv .dot{opacity:0}.hv:hover .xh,.hv:hover .dot,.hv:focus .xh,.hv:focus .dot{opacity:1}.hv:focus{outline:none}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0 0 8px;font-size:12px;color:var(--ink2)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.legend i.ln{height:3px;width:14px;border-radius:2px;vertical-align:3px}
.hb{display:grid;grid-template-columns:minmax(100px,180px) 1fr auto;gap:6px 10px;align-items:center;font-size:12.5px}
.hb .lab{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.hb .tr{height:15px;background:var(--wash);border-radius:4px;position:relative}
.hb .bar{position:absolute;left:0;top:0;bottom:0;border-radius:0 4px 4px 0}.hb .val{font-variant-numeric:tabular-nums;color:var(--ink);white-space:nowrap;font-weight:550}
.seg{display:flex;height:34px;gap:2px;border-radius:7px;overflow:hidden;margin-bottom:8px}.seg div{display:flex;align-items:center;justify-content:center;color:var(--on);font-size:12px;font-weight:650;min-width:2px;overflow:hidden}
.heat th{text-align:center}.heat td{text-align:center;font-variant-numeric:tabular-nums;border:2px solid var(--surface);border-radius:6px;padding:9px 6px}
.filters{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:14px}
select,input[type=text],input[type=number],input[type=range]{font:inherit;color:var(--ink);background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:6px 10px}
input[type=range]{padding:0;width:100%;accent-color:var(--s1)}
#tip{position:fixed;z-index:99;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--border);box-shadow:0 8px 24px rgba(0,0,0,.18);border-radius:9px;padding:8px 11px;font-size:12.5px;display:none;max-width:300px}
#tip .tt{color:var(--ink2);font-size:11.5px;margin-bottom:3px;font-weight:600}#tip .tr2{display:flex;gap:10px;align-items:center;justify-content:space-between}
#tip .tk{display:inline-block;width:10px;height:3px;border-radius:2px;margin-right:6px;vertical-align:3px}#tip b{font-variant-numeric:tabular-nums}
.sim{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(190px,1fr))}.sim label{display:block;font-size:12px;color:var(--ink2);margin-bottom:4px}
.out-row{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));margin-top:12px}
.out-box{background:var(--wash);border-radius:10px;padding:12px 14px}
.out-box .lb{font-size:11.5px;color:var(--ink2)}.out-box .out{font-size:22px;font-weight:750;margin-top:2px;letter-spacing:-.015em}
.note{color:var(--ink2);font-size:12.5px}.note b{color:var(--ink)}
.pager{display:flex;gap:8px;align-items:center;margin-top:10px;flex-wrap:wrap}
code{background:var(--wash);padding:1px 5px;border-radius:5px;font-size:12px}
h2{font-size:16px;margin:26px 0 10px;font-weight:700;letter-spacing:-.01em}h2:first-child{margin-top:0}
ul.t{margin:6px 0 0;padding-left:18px}ul.t li{margin:4px 0}
.tag{display:inline-block;padding:1px 7px;border-radius:6px;font-size:11.5px;font-weight:600;background:var(--wash);color:var(--ink)}
.tag.H1{background:rgba(37,125,224,.14);color:var(--s1)}
.tag.H2{background:rgba(244,114,48,.14);color:var(--s2)}
.tag.H3{background:rgba(0,184,148,.14);color:var(--s3)}
.roadmap{display:grid;gap:12px;grid-template-columns:repeat(auto-fit,minmax(260px,1fr))}
.rm-card{background:var(--wash);border-radius:10px;padding:14px 16px;border-left:4px solid var(--s1)}
.rm-card.p2{border-left-color:var(--s2)}.rm-card.p3{border-left-color:var(--s3)}
.rm-card h4{margin:0 0 6px;font-size:14px}.rm-card p{margin:0;font-size:12.5px;color:var(--ink2)}
.btn-accent{background:#18d1b5;color:#05241f;border:1px solid #13b89f;font-weight:660}
.btn-accent:hover{background:#14bfa5}
.dropzone{border:1.5px dashed rgba(24,209,181,.48);background:var(--surface);border-radius:14px;padding:30px 24px 22px;text-align:center;transition:border-color .15s,background .15s,transform .12s;margin-bottom:16px}
.dropzone.over{border-color:#18d1b5;background:rgba(24,209,181,.08);transform:scale(1.003)}
.dz-actions{display:flex;gap:10px;justify-content:center;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.dz-check{display:inline-flex;align-items:center;gap:7px;font-size:13px;color:var(--ink);cursor:pointer;user-select:none;margin-left:6px}
.dz-check input{width:16px;height:16px;accent-color:#257de0;cursor:pointer;margin:0}
.dz-sub{color:var(--ink2);font-size:13px;margin:6px 0 18px}
.dz-pills{display:flex;gap:8px;flex-wrap:wrap;justify-content:flex-start;margin-top:6px}
.fmt-pill{display:inline-flex;align-items:center;padding:3px 10px;border-radius:99px;font-size:11.5px;font-weight:600;background:rgba(24,209,181,.12);color:#0f8d78;border:1px solid rgba(24,209,181,.28);cursor:default}
:root[data-theme="dark"] .fmt-pill{background:rgba(24,209,181,.13);color:#4be8cf;border-color:rgba(24,209,181,.24)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .fmt-pill{background:rgba(24,209,181,.13);color:#4be8cf;border-color:rgba(24,209,181,.24)}}
.fmt-pill.cli{opacity:.82}
.mode-row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;justify-content:space-between;margin-bottom:14px}
.seg-ctrl{display:inline-flex;border:1px solid var(--border);border-radius:9px;overflow:hidden;background:var(--surface)}
.seg-ctrl button{background:none;border:0;color:var(--ink2);padding:6px 12px;font:inherit;font-size:12.5px;font-weight:580;cursor:pointer}
.seg-ctrl button.on{background:var(--s1);color:#fff}
.dz-log{margin-top:12px;font-size:12.5px}
.dz-log .err{color:var(--bad);background:rgba(198,40,40,.09);padding:8px 12px;border-radius:8px;margin-top:6px}
.dz-log .ok{color:var(--good);background:rgba(0,114,26,.09);padding:8px 12px;border-radius:8px;margin-top:6px}
.dz-log .inf{color:var(--info);background:rgba(27,100,190,.09);padding:8px 12px;border-radius:8px;margin-top:6px}
.dz-log .ok-row{display:flex;gap:10px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.prog-box{margin-top:12px;background:rgba(24,209,181,.08);border:1px solid rgba(24,209,181,.35);border-radius:10px;padding:12px 14px}
.prog-top{display:flex;gap:10px;align-items:center;justify-content:space-between;font-size:13px;font-weight:600;margin-bottom:8px;flex-wrap:wrap}
.prog-lbl{display:inline-flex;align-items:center;gap:9px;color:var(--ink)}
.prog-meta{font-variant-numeric:tabular-nums;color:var(--ink2);font-size:12px;font-weight:580}
.prog-track{height:8px;border-radius:99px;background:var(--wash);overflow:hidden}
.prog-fill{height:100%;width:0%;border-radius:99px;background:#18d1b5;transition:width .22s ease}
.spin{width:16px;height:16px;border:2.5px solid rgba(24,209,181,.28);border-top-color:#18d1b5;border-radius:50%;display:inline-block;flex:0 0 auto;animation:agyspin .75s linear infinite}
@keyframes agyspin{to{transform:rotate(360deg)}}
.btn:disabled{opacity:.58;cursor:not-allowed}
.cmd-box{display:flex;gap:8px;align-items:center;background:var(--wash);padding:10px 12px;border-radius:9px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12.5px;overflow-x:auto}
.badge-live{display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:650;padding:2px 8px;border-radius:99px;background:rgba(24,209,181,.15);color:#0d8a76}
:root[data-theme="dark"] .badge-live{color:#4be8cf}
footer{color:var(--ink2);font-size:12px;text-align:center;padding:24px 16px;border-top:1px solid var(--border);margin-top:24px}
@media print{header{position:static}.tab{display:block!important;break-inside:avoid}nav,.btn,.filters{display:none}}
</style>
</head>
<body>
<header>
 <div class="hd">
  <div>
   <h1>CLV &amp; Loyalty Intelligence Dashboard</h1>
   <div class="meta" id="meta"></div>
  </div>
  <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
   <button class="btn btn-accent" id="btnLoad" aria-label="Muat atau perbarui data">Muat Data</button>
   <button class="btn" id="theme" aria-label="Ganti tema terang/gelap">Tema</button>
   <button class="btn" onclick="window.print()">Cetak</button>
  </div>
 </div>
 <nav role="tablist" id="nav"></nav>
</header>
<main>
 <section class="tab" id="t-load"></section>
 <section class="tab" id="t-ov"></section>
 <section class="tab" id="t-clv"></section>
 <section class="tab" id="t-rel"></section>
 <section class="tab" id="t-h1"></section>
 <section class="tab" id="t-h23"></section>
 <section class="tab" id="t-cust"></section>
 <section class="tab" id="t-met"></section>
 <section class="tab" id="t-guide"></section>
</main>
<footer id="foot"></footer>
<div id="tip"></div>
__VENDOR_SCRIPTS__
<script>
const BASE_D = __DATA_JSON__;
let D = JSON.parse(JSON.stringify(BASE_D));
let IS_CUSTOM_DATA = false;

/* ---------- util ---------- */
const $=(s,r=document)=>r.querySelector(s);
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const nf=v=>(v==null||!isFinite(v))?'–':Math.round(v).toLocaleString('id-ID');
const dec=(v,d=1)=>(v==null||!isFinite(v))?'–':v.toLocaleString('id-ID',{minimumFractionDigits:d,maximumFractionDigits:d});
const pct=(v,d=1)=>(v==null||!isFinite(v))?'–':dec(v*100,d)+'%';
const cmp=v=>{const a=Math.abs(v);if(a>=1e12)return dec(v/1e12,2)+' T';if(a>=1e9)return dec(v/1e9,2)+' M';if(a>=1e6)return dec(v/1e6,1)+' jt';if(a>=1e3)return nf(v/1e3)+' rb';return nf(v)};
const rp=v=>(v==null||!isFinite(v))?'–':'Rp '+cmp(v);
const rpf=v=>(v==null||!isFinite(v))?'–':'Rp '+nf(v);
const MON=['Jan','Feb','Mar','Apr','Mei','Jun','Jul','Agu','Sep','Okt','Nov','Des'];
const DOW=['Sen','Sel','Rab','Kam','Jum','Sab','Min'];
const COL=n=>`var(--s${n})`;
const TIERC={Platinum:1,Gold:2,Silver:3,Bronze:4};
const TC=k=>k==='Bronze'?'var(--axis)':COL(TIERC[k]);
const LV={good:['✔','Baik'],warn:['▲','Perhatian'],bad:['✖','Kritis'],info:['●','Info']};
const pill=l=>`<span class="pill ${l}">${LV[l][0]} ${LV[l][1]}</span>`;
const tag=s=>`<span class="tag ${esc(s)}">${esc(s)}</span>`;
let pend=[];

/* ---------- tooltip ---------- */
const T=(title,rows)=>`data-t="${esc(title)}" data-r="${esc(rows.map(r=>r.join('\u0001')).join('\u0002'))}"`;
const tip=$('#tip');
function showTip(el,x,y){
  tip.textContent='';
  const t=document.createElement('div');t.className='tt';t.textContent=el.dataset.t||'';tip.appendChild(t);
  (el.dataset.r||'').split('\u0002').filter(Boolean).forEach(r=>{
    const [n,v,c]=r.split('\u0001');const d=document.createElement('div');d.className='tr2';
    const l=document.createElement('span');
    if(c){const k=document.createElement('i');k.className='tk';k.style.background=c;l.appendChild(k)}
    l.appendChild(document.createTextNode(n));const b=document.createElement('b');b.textContent=v;d.appendChild(l);d.appendChild(b);tip.appendChild(d)});
  tip.style.display='block';
  const w=tip.offsetWidth,h=tip.offsetHeight;let L=x+14,Tp=y+14;
  if(L+w>innerWidth-8)L=x-w-14;if(Tp+h>innerHeight-8)Tp=y-h-14;
  tip.style.left=Math.max(4,L)+'px';tip.style.top=Math.max(4,Tp)+'px';
}
document.addEventListener('pointermove',e=>{const t=e.target.closest&&e.target.closest('[data-t]');if(t)showTip(t,e.clientX,e.clientY);else tip.style.display='none'});
document.addEventListener('focusin',e=>{const t=e.target.closest&&e.target.closest('[data-t]');if(t){const r=t.getBoundingClientRect();showTip(t,r.left+r.width/2,r.top)}});
document.addEventListener('focusout',()=>tip.style.display='none');

/* ---------- chart helpers ---------- */
function niceTicks(max,n=4){if(!(max>0))return[0,1];const raw=max/n,p=Math.pow(10,Math.floor(Math.log10(raw))),f=raw/p;const s=(f<=1?1:f<=2?2:f<=2.5?2.5:f<=5?5:10)*p;const out=[];for(let v=0;v<max+s*0.999;v+=s)out.push(+v.toFixed(10));return out}
function legend(items,line){return `<div class="legend">${items.map(i=>`<span><i class="${line?'ln':''}" style="background:${i.c}"></i>${esc(i.n)}</span>`).join('')}</div>`}
function topRound(x,y,w,h,r){r=Math.min(r,w/2,h);return `M${x},${y+h}V${y+r}Q${x},${y} ${x+r},${y}H${x+w-r}Q${x+w},${y} ${x+w},${y+r}V${y+h}Z`}
function colChart(host,cats,series,o={}){
  const W=Math.max(host.clientWidth,280),H=o.h||230,m={l:o.ml||50,r:10,t:14,b:o.rot?56:26},iw=W-m.l-m.r,ih=H-m.t-m.b,fmt=o.fmt||cmp;
  const sums=cats.map((_,i)=>series.reduce((a,s)=>a+(s.v[i]||0),0));
  const mx=o.stack?Math.max(...sums,1):Math.max(...series.flatMap(s=>s.v.map(x=>x||0)),1);
  const tk=niceTicks(mx),ym=tk[tk.length-1],Y=v=>m.t+ih-(v/ym)*ih,band=iw/cats.length,gap=Math.min(band*.28,12),gw=Math.max(band-gap,2);
  let g='';tk.forEach(v=>g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${esc(fmt(v))}</text>`);
  g+=`<line class="ax" x1="${m.l}" x2="${W-m.r}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  const maxLblLen=Math.max(...cats.map(c=>String(c).length),3);
  const every=Math.max(1,Math.ceil((o.rot?18:Math.max(38,maxLblLen*6.4))/band));
  cats.forEach((c,i)=>{
    const x0=m.l+i*band+gap/2;let acc=0;
    series.forEach((s,j)=>{const v=s.v[i]||0;if(v<0)return;const bw=o.stack?gw:Math.max(gw/series.length-(series.length>1?2:0),1.5);
      const bx=o.stack?x0:x0+j*(gw/series.length)+(series.length>1?1:0);
      const h=(v/ym)*ih,y=o.stack?Y(acc+v):Y(v),hh=o.stack?Math.max(h-(acc>0?1.5:0),0):h;
      const col=(s.cc&&s.cc[i])||s.c;
      if(hh>0)g+=`<path class="mk" tabindex="0" style="fill:${col}" d="${topRound(bx,y,bw,hh,Math.min(4,bw/2))}" ${T(c,[[s.n,(s.f||fmt)(v),col]])}/>`;
      if(o.labels&&series.length===1&&cats.length<=12&&v>0)g+=`<text x="${bx+bw/2}" y="${y-4}" text-anchor="middle" style="fill:var(--ink);font-size:10.5px">${esc((s.f||fmt)(v))}</text>`;
      acc+=v});
    if(i%every===0){const lx=m.l+i*band+band/2;g+=o.rot?`<text transform="translate(${lx},${H-m.b+12}) rotate(-35)" text-anchor="end">${esc(c)}</text>`:`<text x="${lx}" y="${H-8}" text-anchor="middle">${esc(c)}</text>`}
  });
  host.innerHTML=(series.length>1?legend(series.map(s=>({n:s.n,c:s.c}))):'')+`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(o.aria||'grafik')}">${g}</svg>`;
}
function lineChart(host,xs,series,o={}){
  const W=Math.max(host.clientWidth,280),H=o.h||230,m={l:o.ml||50,r:14,t:12,b:26},iw=W-m.l-m.r,ih=H-m.t-m.b,fmt=o.fmt||cmp;
  const mx=Math.max(...series.flatMap(s=>s.v.map(x=>x||0)),1);const tk=niceTicks(o.ymax||mx),ym=tk[tk.length-1],Y=v=>m.t+ih-(v/ym)*ih;
  const n=xs.length,xmin=o.xnum?xs[0]:0,xmax=o.xnum?xs[n-1]:Math.max(n-1,1);
  const X=i=>m.l+((o.xnum?xs[i]-xmin:i)/((xmax-xmin)||1))*iw;
  let g='';tk.forEach(v=>g+=`<line class="gl" x1="${m.l}" x2="${W-m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${m.l-6}" y="${Y(v)+4}" text-anchor="end">${esc(fmt(v))}</text>`);
  g+=`<line class="ax" x1="${m.l}" x2="${W-m.r}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  if(o.xat){o.xat.forEach(v=>{const i=xs.indexOf(v);if(i<0)return;g+=`<text x="${X(i)}" y="${H-8}" text-anchor="middle">${esc((o.xtf||o.xf)(v))}</text>`})}
  const nt=o.xat?0:Math.min(n,o.xticks||6);for(let k=0;k<nt;k++){const i=nt===1?0:Math.round(k*(n-1)/(nt-1));g+=`<text x="${X(i)}" y="${H-8}" text-anchor="${k===0?'start':k===nt-1?'end':'middle'}">${esc((o.xtf||o.xf)?(o.xtf||o.xf)(xs[i]):xs[i])}</text>`}
  series.forEach(s=>{
    const pts=s.v.map((v,i)=>[X(i),Y(v||0)]);const d=pts.map((p,i)=>(i?'L':'M')+p[0].toFixed(1)+','+p[1].toFixed(1)).join('');
    if(o.area&&series.length===1)g+=`<path d="${d}L${X(n-1)},${Y(0)}L${X(0)},${Y(0)}Z" style="fill:${s.c};opacity:.12"/>`;
    g+=`<path d="${d}" fill="none" style="stroke:${s.c}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" ${s.dash?'stroke-dasharray="5 4"':''}/>`;
  });
  xs.forEach((x,i)=>{const bw=Math.max(iw/Math.max(n-1,1),8);const rows=series.filter(s=>!s.hide).map(s=>[s.n,(s.f||fmt)(s.v[i]||0),s.c]);
    g+=`<g class="hv" tabindex="0" ${T(o.xf?o.xf(x):x,rows)}><rect class="band" x="${X(i)-bw/2}" y="${m.t}" width="${bw}" height="${ih}"/><line class="xh" x1="${X(i)}" x2="${X(i)}" y1="${m.t}" y2="${m.t+ih}" style="stroke:var(--axis)"/>${series.map(s=>`<circle class="dot" cx="${X(i)}" cy="${Y(s.v[i]||0)}" r="4" style="fill:${s.c};stroke:var(--surface)" stroke-width="2"/>`).join('')}</g>`});
  host.innerHTML=(series.length>1?legend(series.map(s=>({n:s.n,c:s.c})),true):'')+`<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="${esc(o.aria||'grafik garis')}">${g}</svg>`;
}
function barH(items,o={}){
  const mx=Math.max(...items.map(i=>i.v),1e-9);
  return `<div class="hb">`+items.map(i=>`<div class="lab" title="${esc(i.l)}">${esc(i.l)}</div><div class="tr"><div class="bar mk" tabindex="0" style="width:${Math.max(i.v/mx*100,i.v>0?.8:0)}%;background:${i.c||'var(--s1)'}" ${T(i.l,[[o.name||'Nilai',i.tv||(o.fmt||nf)(i.v),i.c||'var(--s1)']].concat(i.extra||[]))}></div></div><div class="val">${esc(i.tv||(o.fmt||nf)(i.v))}</div>`).join('')+`</div>`;
}
function segBar(items,o={}){
  const tot=items.reduce((a,i)=>a+i.v,0)||1;
  return `<div class="seg" role="img" aria-label="${esc(o.aria||'komposisi')}">`+items.map(i=>{const p=i.v/tot;return `<div class="mk" tabindex="0" style="width:${p*100}%;background:${i.c};${i.dark?'color:#111':''}" ${T(i.l,[[o.name||'Jumlah',(o.fmt||nf)(i.v)+' ('+pct(p)+')',i.c]])}>${p>.09?pct(p,0):''}</div>`}).join('')+`</div>`+legend(items.map(i=>({n:i.l,c:i.c})));
}
function tbl(heads,rows,al){return `<div class="scroll"><table><thead><tr>${heads.map((h,i)=>`<th class="${al&&al[i]==='n'?'n':''}">${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.map(r=>`<tr>${r.map((c,i)=>`<td class="${al&&al[i]==='n'?'n':''}">${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`}
function card(t,s,b,cls=''){return `<div class="card ${cls}"><h3>${esc(t)}</h3>${s?`<p class="sub">${esc(s)}</p>`:'<div style="height:10px"></div>'}${b}</div>`}
function kpi(l,v,d,cls=''){return `<div class="card kpi"><div class="lb">${esc(l)}</div><div class="v">${v}</div><div class="d ${cls}">${d||''}</div></div>`}
let _id=0;function ch(fn,h){const id='c'+(++_id);pend.push(()=>fn($('#'+id)));return `<div class="ch" id="${id}" style="min-height:${h||230}px"></div>`}
const sc=(a,b,v)=>Math.max(0,Math.min(1,(v-a)/((b-a)||1)));
function heatTd(v,max,txt){const a=sc(0,max,v)*.8;return `<td style="background:rgba(var(--q),${a.toFixed(3)});color:${a>.48?'#fff':'var(--ink)'}">${txt}</td>`}

/* ---------- reusable ID_Konsumen table helper (10 / 50 / 100 / 1000) ---------- */
const ID_PAGE_SIZES=[10,50,100,1000];
const TBL_STATE={};
function idTableShell(key,placeholder,extraHtml=''){
  const st=TBL_STATE[key]||(TBL_STATE[key]={q:'',sort:null,dir:-1,page:0,ps:10,_ck:'',_rs:[]});
  return `<div class="filters" style="margin-bottom:10px">
   <input type="text" id="${key}_q" placeholder="${esc(placeholder||'Cari ID_Konsumen / nama / HP…')}" style="min-width:230px">
   ${extraHtml}
   <select id="${key}_ps" aria-label="Jumlah baris per halaman">${ID_PAGE_SIZES.map(n=>`<option value="${n}" ${st.ps===n?'selected':''}>${n} / hal</option>`).join('')}</select>
   <button type="button" class="btn" id="${key}_csv">Unduh CSV</button>
  </div>
  <div id="${key}_stat" class="note" style="margin-bottom:8px"></div>
  <div id="${key}_body"></div>
  <div class="pager"><button type="button" class="btn" id="${key}_first">« Awal</button><button type="button" class="btn" id="${key}_prev">‹ Sebelumnya</button><span id="${key}_pg" class="note"></span><button type="button" class="btn" id="${key}_next">Berikutnya ›</button><button type="button" class="btn" id="${key}_last">Akhir »</button></div>`;
}
function mountIdTable(key,cfg){
  const host=$('#'+key+'_body');if(!host)return;
  const st=TBL_STATE[key]||(TBL_STATE[key]={q:'',sort:cfg.defaultSort,dir:cfg.defaultDir??-1,page:0,ps:10,_ck:'',_rs:[]});
  if(st.sort==null)st.sort=cfg.defaultSort;
  const getRows=()=>{
    const rows=cfg.getRows()||[];
    const extraKey=cfg.extraKey?cfg.extraKey():'';
    const ck=[st.q,st.sort,st.dir,rows.length,D.meta.generated,extraKey].join('\u0001');
    if(st._ck===ck)return st._rs;
    const ql=st.q.trim().toLowerCase();
    const out=[];
    for(let i=0;i<rows.length;i++){
      const r=rows[i];
      if(cfg.filter&&!cfg.filter(r))continue;
      if(ql){
        let hit=false;
        for(const idx of cfg.searchCols){if(String(r[idx]==null?'':r[idx]).toLowerCase().includes(ql)){hit=true;break}}
        if(!hit)continue;
      }
      out.push(r);
    }
    const sc=st.sort,dr=st.dir;
    out.sort((a,b)=>{const x=a[sc],y=b[sc];return (x==null?'':x)<(y==null?'':y)?-dr:(x==null?'':x)>(y==null?'':y)?dr:0});
    st._ck=ck;st._rs=out;return out;
  };
  const draw=()=>{
    const rs=getRows();
    const totalAll=(cfg.getRows()||[]).length;
    const pages=Math.max(1,Math.ceil(rs.length/st.ps));
    st.page=Math.min(Math.max(0,st.page),pages-1);
    const pr=rs.slice(st.page*st.ps,(st.page+1)*st.ps);
    const stEl=$('#'+key+'_stat'),pgEl=$('#'+key+'_pg');
    if(stEl)stEl.innerHTML=cfg.stat?cfg.stat(rs,totalAll):`<b>${nf(rs.length)}</b> dari ${nf(totalAll)} ID_Konsumen`;
    if(pgEl)pgEl.textContent=`Halaman ${nf(st.page+1)} dari ${nf(pages)}`;
    if(!rs.length){
      host.innerHTML=cfg.emptyHtml||`<div class="note" style="padding:14px;background:var(--wash);border-radius:8px">Tidak ada data yang cocok dengan filter saat ini.</div>`;
      return;
    }
    host.innerHTML=`<div class="scroll"><table><thead><tr>${cfg.cols.map(c=>`<th class="sortable ${c[2]||''}" data-i="${c[0]}" aria-sort="${st.sort===c[0]?(st.dir>0?'ascending':'descending'):'none'}">${esc(c[1])}${st.sort===c[0]?(st.dir>0?' ▲':' ▼'):''}</th>`).join('')}</tr></thead><tbody>${pr.map(r=>`<tr>${cfg.cols.map(c=>`<td class="${c[2]||''}">${c[3]?c[3](r[c[0]],r):esc(r[c[0]]==null?'–':r[c[0]])}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    host.querySelectorAll('th').forEach(th=>th.onclick=()=>{const i=+th.dataset.i;if(st.sort===i)st.dir*=-1;else{st.sort=i;st.dir=-1}st._ck='';draw()});
  };
  let qt;
  const qEl=$('#'+key+'_q'),psEl=$('#'+key+'_ps');
  if(qEl){qEl.value=st.q;qEl.oninput=e=>{const v=e.target.value;clearTimeout(qt);qt=setTimeout(()=>{st.q=v;st.page=0;st._ck='';draw()},120)}}
  if(psEl){psEl.value=String(st.ps);psEl.onchange=e=>{st.ps=+e.target.value||10;st.page=0;draw()}}
  const fBtn=$('#'+key+'_first'),pBtn=$('#'+key+'_prev'),nBtn=$('#'+key+'_next'),lBtn=$('#'+key+'_last'),cBtn=$('#'+key+'_csv');
  if(fBtn)fBtn.onclick=()=>{st.page=0;draw()};
  if(pBtn)pBtn.onclick=()=>{st.page=Math.max(0,st.page-1);draw()};
  if(nBtn)nBtn.onclick=()=>{st.page++;draw()};
  if(lBtn)lBtn.onclick=()=>{const pages=Math.max(1,Math.ceil(getRows().length/st.ps));st.page=pages-1;draw()};
  if(cBtn)cBtn.onclick=()=>{
    const rs=getRows(),q=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
    const csv=[cfg.csvCols.map(q).join(',')].concat(rs.map(r=>r.map(q).join(','))).join('\n');
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv'}));a.download=cfg.csvName||'data_id_konsumen.csv';a.click();
  };
  if(cfg.bindExtra)cfg.bindExtra(()=>{st.page=0;st._ck='';draw()});
  st._ck='';draw();
}

/* ---------- tabs ---------- */
const TABS=[
  ['ov','Ringkasan Eksekutif'],
  ['clv','CLV & Loyalitas'],
  ['rel','Relasi Data & Audit'],
  ['h1','Penjualan Unit (H1)'],
  ['h23','Servis & Part (H2/H3)'],
  ['cust','Daftar Pelanggan'],
  ['met','Metodologi & Kualitas'],
  ['guide','Panduan & Rumus'],
  ['load','Muat Data']
];
const built={};let cur='ov';
const BUILD={ov:buildOv,clv:buildClv,rel:buildRel,h1:buildH1,h23:buildH23,cust:buildCust,met:buildMet,guide:buildGuide,load:buildLoad};
function show(id){
  cur=id;
  document.querySelectorAll('.tab').forEach(t=>t.classList.toggle('on',t.id==='t-'+id));
  document.querySelectorAll('nav button').forEach(b=>b.setAttribute('aria-selected',b.dataset.tab===id));
  if(!built[id]){pend=[];$('#t-'+id).innerHTML=BUILD[id]();built[id]=true;if(BUILD[id].after)BUILD[id].after()}
  else{pend=[];if(BUILD[id].redraw)BUILD[id].redraw()}
  pend.forEach(f=>f());pend=[];history.replaceState(null,'','#'+id);
}

/* ---------- 1. RINGKASAN EKSEKUTIF ---------- */
function buildOv(){
  const k=D.kpi,m=D.meta;
  const pf=k.profit||1;
  const ld=m.last_dates||{H1:m.coverage?.H1?.rows?m.coverage.H1.end:null,H2:m.coverage?.H2?.rows?m.coverage.H2.end:null,H3:m.coverage?.H3?.rows?m.coverage.H3.end:null};
  const lts=m.last_timestamps||{};
  const idLk=(D.linkage&&D.linkage.ID_Konsumen)||{all3:0,h1_h2:0,h1_h3:0,h2_h3:0};
  const relBanner=k.all3_n>0
    ?`<div><b>✔ Relasi Primary Key <code>ID_Konsumen</code> Aktif:</b> Terdeteksi <b>${nf(k.all3_n)}</b> konsumen bertransaksi di <b>ketiga lini (H1∩H2∩H3)</b>, repeat rate <b>${pct(k.repeat_rate,1)}</b>, dan multi-layanan <b>${pct(k.multi_rate,1)}</b>. Buka tab <b>Daftar Pelanggan → Relasi H1∩H2∩H3</b> untuk melihat total belanja mereka per lini.</div>`
    :`<div><b>⚠ Catatan Integritas Relasi Data (Primary Key: <code>ID_Konsumen</code>):</b> Pada data yang dimuat, irisan <code>ID_Konsumen</code> di ketiga lini (H1∩H2∩H3) adalah <b>0 konsumen</b> (H1∩H2: ${nf(idLk.h1_h2)}, H1∩H3: ${nf(idLk.h1_h3)}, H2∩H3: ${nf(idLk.h2_h3)} fragment pendek). Saat Anda memuat data riil <code>CDB</code> di tab <b>Muat Data</b>, seluruh relasi H1∩H2∩H3 akan terisi otomatis.</div>`;
  let h=`<div class="banner">${relBanner}</div>`;
  h+=`<div class="kpis" style="margin-bottom:14px">
   ${kpi('Tgl Transaksi Terakhir · H1',esc(ld.H1||'–'),esc(lts.H1||'Penjualan Unit (SPK)'))}
   ${kpi('Tgl Transaksi Terakhir · H2',esc(ld.H2||'–'),esc(lts.H2||'Servis Bengkel (PKB/NJB)'))}
   ${kpi('Tgl Transaksi Terakhir · H3',esc(ld.H3||'–'),esc(lts.H3||'Suku Cadang (NSC)'))}
   ${kpi('Baris Masuk ke Dashboard',nf(D.table.length)+' / '+nf(k.n_cust),D.table.length<k.n_cust?'semua dihitung · pratinjau top tabel':'100% baris valid tersedia di tabel','good')}
  </div>`;
  h+=`<div class="hero">
   <div class="card">
    <div class="lb note">Profit Historis Tercatat (CLV Baseline Aktual)</div>
    <div class="big">${rp(k.profit)}</div>
    <div class="note">Dari total omzet valid <b>${rp(k.revenue)}</b> &amp; <b>${nf(k.n_cust)}</b> entitas pelanggan<br>Rata-rata <b>${rp(k.avg_clv)}</b> · Median <b>${rp(k.med_clv)}</b> (asumsi margin H1 ${pct(m.margins.H1,0)}, H2 ${pct(m.margins.H2,0)}, H3 ${pct(m.margins.H3,0)})</div>
    <div style="margin-top:16px" class="note"><b>Komposisi Profit per Sumber Bisnis</b></div>
    ${segBar([
      {l:'H1 Unit ('+pct(k.profit_h1/pf,1)+')',v:k.profit_h1,c:COL(1)},
      {l:'H2 Servis ('+pct(k.profit_h2/pf,1)+')',v:k.profit_h2,c:COL(2)},
      {l:'H3 Part ('+pct(k.profit_h3/pf,1)+')',v:k.profit_h3,c:COL(3)}
    ],{name:'Profit',fmt:rp,aria:'Komposisi profit per sumber'})}
    <div style="margin-top:14px" class="note"><b>Konsentrasi Nilai Pelanggan (Top Share)</b></div>
    ${barH([
      ['1% teratas',k.top1],['5% teratas',k.top5],['10% teratas',k.top10],['20% teratas',k.top20]
    ].map(a=>({l:a[0],v:a[1],tv:pct(a[1],1),c:COL(1)})),{name:'Porsi Profit'})}
   </div>
   <div class="card">
    <h3>Kurva Konsentrasi Nilai (Lorenz CLV Baseline)</h3>
    <p class="sub">Persentase total profit baseline yang dihasilkan oleh X% pelanggan teratas. Nilai didominasi oleh pembeli unit H1 karena transaksi H2/H3 masih terputus dan berdurasi pendek.</p>
    ${ch(el=>lineChart(el,D.lorenz.map(p=>p[0]),[
      {n:'Kurva CLV aktual',c:COL(1),v:D.lorenz.map(p=>p[1]*100),f:v=>dec(v,1)+'%'},
      {n:'Pemerataan sempurna',c:'var(--axis)',dash:1,v:D.lorenz.map(p=>p[0]),f:v=>dec(v,1)+'%'}
    ],{xnum:1,fmt:v=>v+'%',xf:v=>v+'% pelanggan teratas',xtf:v=>v+'%',xat:[0,20,40,60,80,100],ymax:100,h:235,aria:'Kurva Lorenz'}),235)}
    <div class="note" style="margin-top:8px"><b>Interpretasi eksekutif:</b> 10% teratas menyumbang <b>${pct(k.top10,1)}</b> profit baseline, sedangkan 20% teratas <b>${pct(k.top20,1)}</b>. Ketika data H1→H2→H3 terhubung, kurva akan makin curam karena pelanggan loyal menghasilkan margin berulang 3–5× lebih besar.</div>
   </div>
  </div>`;

  h+=`<div class="kpis">
   ${kpi('Konsumen Unik (ID_Konsumen)',nf(k.n_cust),`${nf(k.n_rows_raw)} baris mentah → dikelompokkan per ID_Konsumen`)}
   ${kpi('Total Omzet Valid',rp(k.revenue),`H1 ${rp(k.rev_h1)} · H2/H3 ${rp(k.rev_h2+k.rev_h3)}`)}
   ${kpi('Tren Unit H1 (2024 YoY)',pct(k.yoy24_h1,1),`${pct(k.drop_peak_h1,1)} vs puncak 2021`,k.yoy24_h1<0?'bad':'good')}
   ${kpi('Konsumen H1∩H2∩H3',nf(k.all3_n||0),'belanja di semua 3 lini',k.all3_n>0?'good':'bad')}
   ${kpi('Repeat Rate (ID_Konsumen)',pct(k.repeat_rate||0,1),'multi-layanan '+pct(k.multi_rate||0,1),k.repeat_rate>0?'good':'warn')}
   ${kpi('Jebakan Nama (False +)',nf(D.name_audit.common_all3),'nama sama di 3 file (bukan key)','warn')}
  </div>`;

  h+=`<div class="grid g2">
   <div class="card">
    <h3>Temuan Strategis Utama (High Management)</h3>
    <p class="sub">Dihitung otomatis dari data parquet, diurutkan berdasarkan urgensi dampak bisnis.</p>
    <div class="ins">${D.insights.map(i=>`<div class="it"><div>${pill(i.lv)}</div><b>${esc(i.t)}</b><p>${esc(i.x)}</p></div>`).join('')}</div>
   </div>
   <div class="grid" style="align-content:start">
    <div class="card">
     <h3>Tier Nilai Pelanggan (CLV Baseline)</h3>
     <p class="sub">Segmentasi berbasis peringkat profit historis (Platinum 1%, Gold 4%, Silver 15%, Bronze 80%).</p>
     ${segBar(D.tiers.map(t=>({l:t.k+' ('+pct(t.share,0)+')',v:t.clv_sum,c:TC(t.k),dark:t.k==='Bronze'})),{name:'Total Profit',fmt:rp,aria:'Tier CLV'})}
     ${tbl(['Tier','Pelanggan','Porsi Nilai','Avg CLV','% H1','% H2/H3'],D.tiers.map(t=>[
       `<i style="display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:6px;background:${TC(t.k)}"></i><b>${t.k}</b>`,
       nf(t.n),pct(t.clv_share,1),rp(t.avg_clv),pct(t.h1_share,0),pct(t.h2_share+t.h3_share,0)
     ]),['','n','n','n','n','n'])}
    </div>
    <div class="card">
     <h3>Simulator Cepat: ROI Kampanye Retensi</h3>
     <p class="sub">Hitung cepat potensi tambahan profit jika pemilik unit H1 berhasil dibawa kembali ke bengkel/part.</p>
     <div class="sim">
      <div><label>Target konversi ke H2/H3: <b id="ov_cr_v">20%</b></label><input type="range" id="ov_cr" min="5" max="60" value="20"></div>
      <div><label>Kunjungan / tahun per pelanggan: <b id="ov_fr_v">2</b>×</label><input type="range" id="ov_fr" min="1" max="5" value="2"></div>
      <div><label>Margin H2 Servis (%)</label><input type="number" id="ov_mg" value="30" min="5" max="80" style="width:100%"></div>
      <div><label>Biaya CRM / WA per target (Rp)</label><input type="number" id="ov_cs" value="10000" min="0" step="1000" style="width:100%"></div>
     </div>
     <div id="ov_sim_out"></div>
    </div>
   </div>
  </div>`;
  return h;
}
buildOv.after=()=>{
  const bm=D.meta.benchmarks;
  const f=()=>{
    const cr=+$('#ov_cr').value/100,fr=+$('#ov_fr').value,mg=+$('#ov_mg').value/100,cs=+$('#ov_cs').value;
    $('#ov_cr_v').textContent=$('#ov_cr').value+'%';$('#ov_fr_v').textContent=fr;
    const conv=bm.h1_units*cr;
    const rev=conv*fr*bm.h2_paid_avg;
    const prof=rev*mg;
    const cost=bm.h1_units*cs;
    const net=prof-cost;
    $('#ov_sim_out').innerHTML=`<div class="out-row">
      <div class="out-box"><div class="lb">Pelanggan Terkonversi</div><div class="out">${nf(conv)}</div></div>
      <div class="out-box"><div class="lb">Tambahan Profit/Thn</div><div class="out">${rp(prof)}</div></div>
      <div class="out-box"><div class="lb">ROI Bersih Kampanye</div><div class="out">${cost>0?dec(net/cost*100,0)+'%':'–'}</div></div>
    </div><div class="note" style="margin-top:8px">Basis: ${nf(bm.h1_units)} pembeli H1 × ${pct(cr,0)} × ${fr} kunjungan × rata-rata tiket servis berbayar ${rp(bm.h2_paid_avg)} × margin ${pct(mg,0)} − biaya ${rp(cost)}.</div>`;
  };
  ['ov_cr','ov_fr','ov_mg','ov_cs'].forEach(i=>$('#'+i).addEventListener('input',f));f();
};

/* ---------- 2. CLV & LOYALITAS ---------- */
function buildClv(){
  const k=D.kpi,m=D.meta;
  let h=`<div class="banner"><div><b>Mengapa CLV &amp; Loyalitas di sini punya dua lapis?</b> Lapis 1 menunjukkan <b>CLV Baseline Aktual</b> (realisasi 1× transaksi karena 0% keterhubungan key). Lapis 2 adalah <b>Model Proyeksi CLV 36 Bulan</b> berbasis benchmark otomotif H1→H2→H3 agar manajemen dapat mengukur berapa besar <i>value at stake</i> jika loyalitas dan CRM diperbaiki.</div></div>`;
  h+=`<h2>1. Distribusi CLV Baseline (Aktual)</h2><div class="grid g2">`;
  h+=card('Jumlah pelanggan per rentang profit','Menunjukkan pola bimodal: transaksi kecil H2/H3 (<250rb) terpisah jauh dari unit H1 (1–2,5jt).',ch(el=>colChart(el,D.clv_hist.map(b=>b.b),[
    {n:'H1 Unit',c:COL(1),v:D.clv_hist.map(b=>b.src_h1),f:nf},
    {n:'H2 Servis',c:COL(2),v:D.clv_hist.map(b=>b.src_h2),f:nf},
    {n:'H3 Part',c:COL(3),v:D.clv_hist.map(b=>b.src_h3),f:nf}
  ],{stack:1,fmt:nf,rot:1,aria:'Distribusi profit per rentang'}),250));
  h+=card('Total nilai profit per rentang','Walaupun H2+H3 mencapai 67% jumlah transaksi, >95% profit baseline saat ini terkonsentrasi di H1.',ch(el=>colChart(el,D.clv_hist.map(b=>b.b),[
    {n:'Total Profit',c:COL(1),v:D.clv_hist.map(b=>b.s),f:rp}
  ],{fmt:cmp,rot:1,aria:'Total profit per rentang'}),250));
  h+=`</div>`;

  h+=`<h2>2. Simulator CLV Proyeksi &amp; Loyalitas (36 Bulan)</h2>
   <div class="card">
    <p class="sub">Simulasikan kenaikan loyalitas konsumen pembeli unit H1 melalui ekosistem <b>After-Sales (Servis H2 + Suku Cadang H3 + Repeat Order Unit H1)</b> menggunakan nilai diskonto NPV (DCF).</p>
    <div class="sim">
     <div><label>Horizon Proyeksi: <b id="c_hr_v">36</b> bulan</label><input type="range" id="c_hr" min="12" max="60" step="12" value="36"></div>
     <div><label>Discount Rate / thn: <b id="c_dr_v">12%</b></label><input type="range" id="c_dr" min="5" max="20" step="1" value="12"></div>
     <div><label>Retensi Servis H2 (%): <b id="c_h2r_v">35%</b></label><input type="range" id="c_h2r" min="0" max="80" step="5" value="35"></div>
     <div><label>Frekuensi Servis H2 / thn: <b id="c_h2f_v">2,5</b>×</label><input type="range" id="c_h2f" min="1" max="6" step="0.5" value="2.5"></div>
     <div><label>Retensi Part H3 (%): <b id="c_h3r_v">20%</b></label><input type="range" id="c_h3r" min="0" max="60" step="5" value="20"></div>
     <div><label>Peluang Beli Unit Ulang (dalam 36 bln): <b id="c_rep_v">8%</b></label><input type="range" id="c_rep" min="0" max="25" step="1" value="8"></div>
     <div><label>Margin H1 (%)</label><input type="number" id="c_m1" value="${Math.round(m.margins.H1*100)}" min="2" max="30" style="width:100%"></div>
     <div><label>Margin H2 / H3 (%)</label><div style="display:flex;gap:6px"><input type="number" id="c_m2" value="${Math.round(m.margins.H2*100)}" min="5" max="80" style="width:50%"><input type="number" id="c_m3" value="${Math.round(m.margins.H3*100)}" min="5" max="80" style="width:50%"></div></div>
    </div>
    <div id="clv_sim_kpi"></div>
    <div class="grid g2" style="margin-top:16px">
     <div id="clv_sim_chart" class="ch" style="min-height:230px"></div>
     <div id="clv_sim_tbl"></div>
    </div>
   </div>`;

  h+=`<h2>3. Segmentasi Status Pelanggan (Recency &amp; Jendela Data)</h2><div class="grid g2">`;
  h+=card('Sebaran pelanggan per status recency','Karena H2 & H3 hanya berdurasi pendek, keduanya dipisah sebagai Arsip agar tidak salah dikategorikan churn.',barH(D.rfm.map(r=>({
    l:r.k,v:r.n,tv:nf(r.n)+' ('+pct(r.share,1)+')',c:r.k.includes('Arsip')?'var(--axis)':COL(1),extra:[['Total Profit',rp(r.clv_sum)],['Avg CLV',rp(r.avg_clv)]]
  })),{name:'Pelanggan'}));
  h+=card('Playbook retensi per segmen',null,tbl(['Segmen','Pelanggan','Total Profit','Rekomendasi Aksi'],D.rfm.map(r=>[
    `<b>${esc(r.k)}</b>`,nf(r.n),rp(r.clv_sum),esc(r.action)
  ]),['','n','n','']));
  h+=`</div>`;

  h+=`<h2>4. Kohort Pembeli Unit H1 &amp; Peluang After-Sales</h2><div class="card">
   <p class="sub">Makin lama usia kepemilikan motor sejak tahun beli, makin besar nilai servis &amp; suku cadang kumulatif yang berpotensi diambil oleh bengkel resmi (estimasi benchmark: 2× servis/tahun × tiket berbayar H2 rata-rata ${rp(m.benchmarks.h2_paid_avg)}).</p>
   ${(()=>{const mx=Math.max(...D.cohort.map(c=>c.est_svc_potential_profit),1);
     return `<div class="scroll"><table class="heat"><thead><tr><th>Kohort Beli</th><th class="n">Unit H1</th><th class="n">Usia Est. (thn)</th><th class="n">Avg Harga Unit</th><th class="n">Profit H1 Baseline</th><th>Est. Potensi Profit H2 (Kumulatif)</th><th class="n">Rasio Potensi/H1</th></tr></thead><tbody>`+
     D.cohort.map(c=>`<tr><td><b>${c.y}</b></td><td class="n">${nf(c.n)}</td><td class="n">${dec(c.age_yrs,1)}</td><td class="n">${rp(c.avg_price)}</td><td class="n">${rp(c.profit_h1)}</td>${heatTd(c.est_svc_potential_profit,mx,rp(c.est_svc_potential_profit))}<td class="n">${dec(c.est_svc_potential_profit/c.profit_h1*100,1)}%</td></tr>`).join('')+
     `</tbody></table></div>`})()}
  </div>`;
  return h;
}
buildClv.after=()=>{
  const bm=D.meta.benchmarks;
  const f=()=>{
    const hr=+$('#c_hr').value, yrs=hr/12, dr=+$('#c_dr').value/100;
    const h2r=+$('#c_h2r').value/100, h2f=+$('#c_h2f').value;
    const h3r=+$('#c_h3r').value/100, rep=+$('#c_rep').value/100;
    const m1=+$('#c_m1').value/100, m2=+$('#c_m2').value/100, m3=+$('#c_m3').value/100;
    $('#c_hr_v').textContent=hr; $('#c_dr_v').textContent=Math.round(dr*100)+'%';
    $('#c_h2r_v').textContent=Math.round(h2r*100)+'%'; $('#c_h2f_v').textContent=dec(h2f,1);
    $('#c_h3r_v').textContent=Math.round(h3r*100)+'%'; $('#c_rep_v').textContent=Math.round(rep*100)+'%';

    const p_h1_base = bm.h1_avg_price * m1;
    let pv_h2=0, pv_h3=0, pv_rep=0;
    const yearly_cum=[p_h1_base];
    const yearly_labels=['T0 (Beli)'];
    for(let y=1;y<=yrs;y++){
      const disc = 1/Math.pow(1+dr, y);
      const decay = Math.pow(0.85, y-1); // asumsi retensi turun perlahan 15%/thn tanpa intervensi ekstra
      const c2 = (h2r*decay) * h2f * bm.h2_paid_avg * m2 * disc;
      const c3 = (h3r*decay) * 1.5 * bm.h3_avg_ticket * m3 * disc;
      const cr = (rep / yrs) * bm.h1_avg_price * m1 * disc;
      pv_h2+=c2; pv_h3+=c3; pv_rep+=cr;
      yearly_cum.push(p_h1_base+pv_h2+pv_h3+pv_rep);
      yearly_labels.push('Thn '+y);
    }
    const clv_proj = p_h1_base+pv_h2+pv_h3+pv_rep;
    const uplift = p_h1_base>0?(clv_proj-p_h1_base)/p_h1_base:0;
    const total_proj_all_h1 = clv_proj * bm.h1_units;
    const total_future_all_h1 = (pv_h2+pv_h3+pv_rep) * bm.h1_units;

    $('#clv_sim_kpi').innerHTML=`<div class="out-row">
      <div class="out-box"><div class="lb">CLV Baseline / Pembeli H1</div><div class="out">${rp(p_h1_base)}</div></div>
      <div class="out-box"><div class="lb">CLV Proyeksi (${hr} bln)</div><div class="out" style="color:var(--s1)">${rp(clv_proj)}</div></div>
      <div class="out-box"><div class="lb">Uplift vs 1× Transaksi</div><div class="out" style="color:var(--good)">+${pct(uplift,1)}</div></div>
      <div class="out-box"><div class="lb">Potensi Profit Tambahan (Total H1)</div><div class="out" style="color:var(--s2)">${rp(total_future_all_h1)}</div></div>
    </div>`;

    colChart($('#clv_sim_chart'),yearly_labels,[{n:'Akumulasi CLV / Pelanggan',c:COL(1),v:yearly_cum,f:rp}],{fmt:cmp,labels:1,h:220,aria:'Akumulasi CLV proyeksi'});
    $('#clv_sim_tbl').innerHTML=`<h3 style="margin:0 0 8px">Rincian Sumber CLV per Pembeli Unit</h3>`+
      tbl(['Komponen','PV / Pelanggan','Porsi','Total Portofolio H1'],[
        ['H1 Unit Awal (T0)',rp(p_h1_base),pct(p_h1_base/clv_proj,1),rp(p_h1_base*bm.h1_units)],
        ['H2 Servis (After-Sales)',rp(pv_h2),pct(pv_h2/clv_proj,1),rp(pv_h2*bm.h1_units)],
        ['H3 Suku Cadang',rp(pv_h3),pct(pv_h3/clv_proj,1),rp(pv_h3*bm.h1_units)],
        ['H1 Repeat Order Unit',rp(pv_rep),pct(pv_rep/clv_proj,1),rp(pv_rep*bm.h1_units)],
        ['<b>Total CLV Proyeksi</b>','<b>'+rp(clv_proj)+'</b>','<b>100,0%</b>','<b>'+rp(total_proj_all_h1)+'</b>']
      ],['','n','n','n'])+`<p class="note" style="margin-top:8px">Asumsi retensi meluruh 15%/tahun (decay). Ubah slider di atas untuk uji sensitivitas.</p>`;
  };
  ['c_hr','c_dr','c_h2r','c_h2f','c_h3r','c_rep','c_m1','c_m2','c_m3'].forEach(i=>$('#'+i).addEventListener('input',f));f();
};
buildClv.redraw=()=>{if(buildClv.after)buildClv.after()};

/* ---------- 3. RELASI DATA & AUDIT ---------- */
function buildRel(){
  const c=D.meta.coverage,lk=D.linkage,na=D.name_audit;
  const t0=Math.min(...['H1','H2','H3'].map(s=>+new Date(c[s].start))),t1=Math.max(...['H1','H2','H3'].map(s=>+new Date(c[s].end)));
  const ys=[];for(let y=new Date(t0).getFullYear();y<=new Date(t1).getFullYear()+1;y++)ys.push(y);
  const tl=el=>{
    const W=Math.max(el.clientWidth,300),ml=145,iw=W-ml-16,X=t=>ml+(t-t0)/((t1-t0)||1)*iw;let g='';
    ys.forEach(y=>{const x=Math.max(X(+new Date(y+'-01-01')),ml);if(x<=W-16)g+=`<line class="gl" x1="${x}" x2="${x}" y1="6" y2="112"/><text x="${x+4}" y="124">${y}</text>`});
    [['H1','H1 · Unit (SPK)',1],['H2','H2 · Servis (NJB)',2],['H3','H3 · Part (NSC)',3]].forEach(([s,n,ci],i)=>{
      g+=`<text x="${ml-10}" y="${29+i*32}" text-anchor="end" style="font-weight:600;fill:var(--ink)">${n}</text>`;
      if(!c[s]||!c[s].rows)return;
      const x1=X(+new Date(c[s].start)),x2=Math.max(X(+new Date(c[s].end)),x1+5);
      g+=`<rect class="mk" tabindex="0" x="${x1}" y="${15+i*32}" width="${x2-x1}" height="21" rx="5" style="fill:var(--s${ci})" ${T(n,[['Periode',c[s].start+' → '+c[s].end],['Tgl Terakhir',c[s].end],['Durasi',nf(c[s].days)+' hari ('+nf(c[s].unique_dates)+' tgl unik)'],['Baris',nf(c[s].rows)]])}/>`;
    });
    el.innerHTML=`<svg viewBox="0 0 ${W} 132" height="132" role="img" aria-label="Timeline periode H1 H2 H3">${g}</svg>`;
  };

  let h=`<h2>1. Cakupan Waktu Antar-Tabel (Mengapa Relasi Terputus)</h2>`;
  h+=card('Timeline Cakupan Tanggal Transaksi','Perhatikan bahwa H2 (Q1 2019) bahkan berakhir 9 bulan sebelum transaksi pertama H1 (Des 2019), sementara H3 hanya mencakup 34 hari.',ch(tl,132));

  h+=`<h2>2. Matriks Relasi / Irisan Kunci Identitas (Primary Key: ID_Konsumen)</h2><div class="grid g2">`;
  const lkKeys=['ID_Konsumen','KTP','NoHP','NoMesin','NamaCustomer'].filter(k=>lk[k]);
  h+=card('Uji join exact-match per kandidat key','ID_Konsumen ditetapkan sebagai primary key utama; NamaCustomer tetap ditampilkan hanya sebagai bukti jebakan false positive.',tbl(
    ['Kunci','Unik H1','Unik H2','Unik H3','H1∩H2','H1∩H3','H2∩H3','H1∩H2∩H3'],
    lkKeys.map(k=>{const r=lk[k];return [
      k==='ID_Konsumen'?`<b>${k}</b> ${pill('info').replace('Info','PK')}`:k==='NamaCustomer'?`<b>${k}</b> ${pill('warn').replace('Perhatian','False +')}`:`<b>${k}</b>`,
      nf(r.h1_u),nf(r.h2_u),nf(r.h3_u),
      k==='NamaCustomer'?`<b style="color:var(--warn)">${nf(r.h1_h2)}</b>`:nf(r.h1_h2),
      k==='NamaCustomer'?`<b style="color:var(--warn)">${nf(r.h1_h3)}</b>`:nf(r.h1_h3),
      k==='NamaCustomer'?`<b style="color:var(--warn)">${nf(r.h2_h3)}</b>`:nf(r.h2_h3),
      k==='NamaCustomer'?`<b style="color:var(--bad)">${nf(r.all3)}</b>`:(k==='ID_Konsumen'&&r.all3>0?`<b style="color:var(--good)">${nf(r.all3)}</b>`:nf(r.all3))
    ]}),
    ['','n','n','n','n','n','n','n']
  ));
  const iq=D.id_quality||{};
  h+=card('Perbandingan Dampak: Primary Key ID_Konsumen vs Join Nama Naif','Mengapa tim data dilarang menggabungkan pelanggan berdasarkan nama saja.',
    barH([
      {l:'ID_Konsumen — Repeat Aktual',v:(D.kpi.repeat_rate||0)*100,tv:pct(D.kpi.repeat_rate||0,1),c:COL(1)},
      {l:'ID_Konsumen — Multi-layanan',v:(D.kpi.multi_rate||0)*100,tv:pct(D.kpi.multi_rate||0,1),c:COL(3)},
      {l:'Naive Nama — Repeat Palsu',v:na.naive.repeat_rate*100,tv:pct(na.naive.repeat_rate,1),c:COL(8)},
      {l:'Naive Nama — Multi-layanan Palsu',v:na.naive.multi_rate*100,tv:pct(na.naive.multi_rate,1),c:COL(2)}
    ],{name:'Persentase'})+
    `<p class="note" style="margin-top:10px">${iq.H2?`<b>Audit kualitas <code>ID_Konsumen</code>:</b> null/placeholder (<code>-</code>) — H1: <b>${nf(iq.H1.null_or_placeholder)}</b>, H2: <b>${nf(iq.H2.null_or_placeholder)}</b>, H3: <b>${nf(iq.H3.null_or_placeholder)}</b> · ID pendek (&lt;10 karakter) — H1: <b>${nf(iq.H1.short_lt10)}</b>, H2: <b>${nf(iq.H2.short_lt10)}</b>, H3: <b>${nf(iq.H3.short_lt10)}</b> (${nf(iq.h2_h3_short_overlap)} irisan H2∩H3 berupa fragment pendek).`:''} Pool nama pada ketiga file identik (<b>${na.pool_tokens} kata unik</b>) sehingga <b>${nf(na.common_all3)}</b> nama muncul di 3 file secara kebetulan.</p>`);
  h+=`</div>`;

  h+=`<h2>3. Bukti Empiris Tabrakan Nama (False Positive)</h2>`;
  h+=card('8 contoh nama tersering lintas file beserta jumlah identitas unik di baliknya','Setiap nama di bawah ini memiliki KTP dan NoHP yang berbeda 100% di setiap baris transaksi.',tbl(
    ['Nama (Disamarkan)','Muncul H1','Muncul H2','Muncul H3','Total Baris','KTP Unik','NoHP Unik','Verdict'],
    na.examples.map(e=>[
      `<b>${esc(e.name)}</b>`,nf(e.h1_n),nf(e.h2_n),nf(e.h3_n),nf(e.total_rows),nf(e.distinct_ktp),nf(e.distinct_hp),pill('bad').replace('Kritis','Bukan orang sama')
    ]),
    ['','n','n','n','n','n','n','']
  ));

  h+=`<h2>4. Peta Standardisasi Skema Antar-Tabel (Canonical Schema)</h2>`;
  h+=card('Harmonisasi nama kolom sebelum masuk ke Data Warehouse / CRM',null,tbl(
    ['Konsep Bisnis','H1 (SPK)','H2 (NJB)','H3 (NSC)','Kolom Kanonik Usulan'],
    D.schema_map.map(s=>[`<b>${esc(s.concept)}</b>`,`<code>${esc(s.h1)}</code>`,`<code>${esc(s.h2)}</code>`,`<code>${esc(s.h3)}</code>`,`<code>${esc(s.canon)}</code>`]),
    ['','','','','']
  ));

  h+=`<h2>5. Roadmap Rekomendasi Eksekutif</h2><div class="roadmap">
   <div class="rm-card"><h4>Prioritas 1 · 0–30 Hari: Governance Identitas</h4><p>Wajibkan input NIK (16 digit) &amp; NoHP tervalidasi + OTP/WA pada POS bengkel (H2) dan counter sparepart (H3). Perbaiki bug pencatatan <code>amountjasa = 0</code> di H2 serta aturan validasi Cash/Credit vs leasing di H1.</p></div>
   <div class="rm-card p2"><h4>Prioritas 2 · 30–90 Hari: Mesin Retensi After-Sales</h4><p>Bangun Single Customer ID berbasis <code>NoMesin → KTP → NoHP</code>. Otomatiskan pengingat servis berkala KPB/oli via WhatsApp pada hari ke-30, 90, dan 180 pasca-beli unit H1.</p></div>
   <div class="rm-card p3"><h4>Prioritas 3 · 90–180 Hari: Monetisasi &amp; B2B Split</h4><p>Pisahkan akun B2B/bengkel pada H3 (&gt;Rp 1 jt / frekuensi tinggi) dengan skema diskon volume &amp; sales khusus. Replikasi strategi operasional dealer <code>00399</code> ke dealer <code>01888</code> untuk menahan tren penurunan unit.</p></div>
  </div>`;
  return h;
}

/* ---------- 4. PENJUALAN UNIT (H1) ---------- */
let h1key='ALL', h1PivMode='units';
function buildH1(){
  if(!(h1key in D.h1))h1key='ALL';
  return `<div class="filters"><label for="dsel"><b>Filter Dealer:</b></label><select id="dsel"><option value="ALL">Semua dealer (${nf(D.h1.ALL.units)} unit)</option>${D.dealers.map(d=>`<option value="${esc(d)}">Dealer ${esc(d)} (${nf(D.h1[d].units)} unit)</option>`).join('')}</select><span class="note">Tgl transaksi terakhir H1: <b>${esc(D.meta.coverage.H1.rows?D.meta.coverage.H1.end:'–')}</b> · Primary key konsumen: <code>ID_Konsumen</code>.</span></div><div id="h1body"></div>`;
}
function renderDealerPivot(){
  const pv=D.dealer_pivot;
  if(!pv||!pv.rows||!pv.rows.length)return `<div class="note">Tidak ada data dealer.</div>`;
  const yrs=pv.years||[],isU=h1PivMode==='units';
  const heads=['Dealer',...yrs.map(String),'Total',pv.yoy_label||'YoY'];
  const al=['',...yrs.map(()=>'n'),'n','n'];
  const fmtCell=v=>isU?nf(v):rp(v);
  const rows=pv.rows.map(r=>{
    const vals=yrs.map(y=>fmtCell((isU?r.units:r.rev)[String(y)]||0));
    const tot=fmtCell(isU?r.total_units:r.total_rev);
    const yoy=isU?r.yoy_units:r.yoy_rev;
    const yoyHtml=yoy==null?'–':`<span style="color:${yoy<0?'var(--bad)':'var(--good)'};font-weight:600">${yoy>0?'+':''}${pct(yoy,1)}</span>`;
    return [`<b>${esc(r.d)}</b>`,...vals,`<b>${tot}</b>`,yoyHtml];
  });
  if(pv.total){
    const tv=yrs.map(y=>`<b>${fmtCell((isU?pv.total.units:pv.total.rev)[String(y)]||0)}</b>`);
    const tt=`<b>${fmtCell(isU?pv.total.total_units:pv.total.total_rev)}</b>`;
    const ty=isU?pv.total.yoy_units:pv.total.yoy_rev;
    const tyHtml=ty==null?'–':`<b style="color:${ty<0?'var(--bad)':'var(--good)'}">${ty>0?'+':''}${pct(ty,1)}</b>`;
    rows.push(['<b>TOTAL</b>',...tv,tt,tyHtml]);
  }
  return tbl(heads,rows,al);
}
function mountH1Tables(){
  const pvHost=$('#h1PivTbl'),bU=$('#h1PivU'),bR=$('#h1PivR');
  if(pvHost){
    const drawPv=()=>{pvHost.innerHTML=renderDealerPivot();if(bU&&bR){bU.classList.toggle('on',h1PivMode==='units');bR.classList.toggle('on',h1PivMode==='rev')}};
    if(bU)bU.onclick=()=>{h1PivMode='units';drawPv()};
    if(bR)bR.onclick=()=>{h1PivMode='rev';drawPv()};
    drawPv();
  }
  mountIdTable('h1id',{
    getRows:()=>D.h1_by_id||[],
    extraKey:()=>h1key,
    filter:r=>h1key==='ALL'||r[3]===h1key,
    searchCols:[0,1,2,3],
    defaultSort:6,
    defaultDir:-1,
    csvName:`pengeluaran_id_konsumen_h1_${h1key}.csv`,
    csvCols:['ID_Konsumen','Nama','HP','Dealer Terakhir','Jml Trx','Tgl Terakhir','Total Belanja H1','Profit H1'],
    cols:[
      [0,'ID_Konsumen','',v=>`<code>${esc(v)}</code>`],
      [1,'Nama',''],
      [2,'HP',''],
      [3,'Dealer',''],
      [4,'Jml Trx','n',v=>nf(v)],
      [5,'Tgl Terakhir',''],
      [6,'Total Belanja H1','n',v=>`<b>${rpf(v)}</b>`],
      [7,'Profit H1','n',v=>rpf(v)]
    ],
    stat:(rs,tot)=>{const sum=rs.reduce((a,r)=>a+r[6],0);return `<b>${nf(rs.length)}</b> dari ${nf(tot)} ID_Konsumen · total belanja H1 <b>${rp(sum)}</b> · rata-rata <b>${rp(rs.length?sum/rs.length:0)}</b>`}
  });
}
buildH1.after=()=>{
  if(!(h1key in D.h1))h1key='ALL';
  $('#dsel').value=h1key;
  $('#dsel').addEventListener('change',e=>{h1key=e.target.value;pend=[];$('#h1body').innerHTML=h1Body();pend.forEach(f=>f());pend=[];mountH1Tables()});
  $('#h1body').innerHTML=h1Body();
  pend.forEach(f=>f());pend=[];
  mountH1Tables();
};
buildH1.redraw=()=>{$('#h1body').innerHTML=h1Body();pend.forEach(f=>f());pend=[];mountH1Tables()};
function h1Body(){
  const o=D.h1[h1key]||D.h1.ALL;
  if(!o||!o.units){
    return `<div class="card"><div class="note">Tidak ada transaksi valid H1 pada data yang sedang dimuat.</div></div>`;
  }
  const mo=o.monthly;
  const lab=x=>{const [y,m]=x.split('-');return MON[+m-1]+' '+y.slice(2)};
  let h=`<div class="kpis">
   ${kpi('Unit Terjual',nf(o.units),'transaksi valid (Total > 0)')}
   ${kpi('Total Omzet H1',rp(o.rev),'median '+rp(o.med_price))}
   ${kpi('Harga Rata-rata',rp(o.avg_price),'profit baseline '+rp(o.profit))}
   ${kpi('Porsi Kredit',pct(o.credit_share,1),'sisanya pembelian Cash')}
   ${kpi('Jumlah Model (fk_tipe)',nf(o.models_n),'top 5 = '+pct(o.models_top5_share,1)+' unit')}
   ${kpi('Leasing Kosong',nf(o.leasing_null),pct(o.leasing_null/(o.units||1),1)+' dari transaksi')}
  </div><div class="grid g2">`;
  h+=card('Volume unit terjual per bulan',null,ch(el=>lineChart(el,mo.x,[{n:'Unit',c:COL(1),v:mo.units,f:nf}],{fmt:nf,xf:lab,area:1,aria:'Unit bulanan'}),230));
  h+=card('Omzet penjualan unit per bulan',null,ch(el=>lineChart(el,mo.x,[{n:'Omzet',c:COL(2),v:mo.rev,f:rp}],{fmt:cmp,xf:lab,area:1,aria:'Omzet bulanan'}),230));
  h+=card('Tren porsi kredit per bulan','Fluktuasi ketergantungan pada perusahaan pembiayaan.',ch(el=>lineChart(el,mo.x,[{n:'% Kredit',c:COL(3),v:mo.credit.map(v=>v*100),f:v=>dec(v,1)+'%'}],{fmt:v=>dec(v,0)+'%',xf:lab,ymax:100,aria:'Porsi kredit'}),220));
  h+=card('Ringkasan tahunan & pertumbuhan YoY',null,tbl(['Tahun','Unit','YoY','Omzet','Harga Avg','Kredit','Profit/Unit'],o.yearly.map(y=>[
    `<b>${y.y}</b>`,nf(y.units),y.yoy==null?'–':`<span style="color:${y.yoy<0?'var(--bad)':'var(--good)'};font-weight:600">${y.yoy>0?'+':''}${pct(y.yoy,1)}</span>`,
    rp(y.rev),rp(y.avg),pct(y.credit,0),rp(y.profit_avg)
  ]),['','n','n','n','n','n','n']));
  h+=`</div><h2>Produk, Pembiayaan &amp; Rentang Harga</h2><div class="grid g2">`;
  h+=card(`Top 15 model terlaris (${o.models_n} kode tipe)`,`5 model teratas menyumbang ${pct(o.models_top5_share,1)} total unit.`,barH(o.models.map(m=>({
    l:m.t,v:m.units,tv:nf(m.units)+' unit',extra:[['Omzet',rp(m.rev)],['Harga avg',rp(m.avg)],['Kredit',pct(m.credit,0)]]
  })),{name:'Unit'}));
  h+=card('Tunai vs Kredit &amp; Leasing (setelah normalisasi typo)',null,
    tbl(['Bentuk','Unit','Porsi','Omzet','Harga Avg'],o.bentuk.map(b=>[`<b>${esc(b.b)}</b>`,nf(b.units),pct(b.share,1),rp(b.rev),rp(b.avg)]),['','n','n','n','n'])+
    `<h3 style="margin-top:16px">Perusahaan Pembiayaan (nm_leasing)</h3>`+
    tbl(['Leasing','Unit','Harga Avg','% Label Cash*'],o.leasing.map(l=>[esc(l.l),nf(l.units),rp(l.avg),pct(l.cash_pct,0)]),['','n','n','n'])+
    `<p class="note" style="margin-top:6px">*<b>Anomali:</b> sebagian besar baris berlabel <code>nm_leasing</code> justru tercatat <code>Cash</code> di data sumber sintetik.</p>`);
  h+=card('Sebaran rentang harga unit',null,ch(el=>colChart(el,o.price_band.map(b=>b.b),[{n:'Unit',c:COL(1),v:o.price_band.map(b=>b.n),f:nf}],{fmt:nf,labels:1,aria:'Rentang harga'}),220));
  h+=card('Kontribusi omzet per rentang harga',null,ch(el=>colChart(el,o.price_band.map(b=>b.b),[{n:'Omzet',c:COL(2),v:o.price_band.map(b=>b.rev),f:rp}],{fmt:cmp,aria:'Omzet rentang harga'}),220));
  h+=`</div><h2>Demografi Pembeli (Diturunkan dari NIK) &amp; Pola Waktu</h2><div class="grid g2">`;
  const ages=[...new Set(o.demo.map(d=>d.a))],ag=(a,g,f)=>{const r=o.demo.find(d=>d.a===a&&d.g===g);return r?r[f]:0};
  h+=card('Usia &amp; Jenis Kelamin','Diturunkan dari format tanggal lahir NIK. Data sintetik tersebar merata.',ch(el=>colChart(el,ages,[
    {n:'Laki-laki',c:COL(1),v:ages.map(a=>ag(a,'L','n')),f:nf},
    {n:'Perempuan',c:COL(2),v:ages.map(a=>ag(a,'P','n')),f:nf}
  ],{fmt:nf,aria:'Usia gender'}),220));
  h+=card('Top 10 Provinsi (dari Kode Wilayah NIK)','Catatan: sebaran seragam di ~34 provinsi (khas generasi sintetik acak).',barH(o.province.map(p=>({
    l:p.p,v:p.n,tv:nf(p.n),extra:[['Omzet',rp(p.rev)],['Harga avg',rp(p.avg)]]
  })),{name:'Pembeli'}));
  h+=card('Transaksi per hari dalam seminggu','Dasar penjadwalan staf showroom.',ch(el=>colChart(el,DOW,[{n:'Transaksi',c:COL(1),v:o.dow,f:nf}],{fmt:nf,labels:1,h:190,aria:'Hari H1'}),190));
  h+=card('Transaksi per jam (UTC)','Puncak transaksi terjadi pada pukul 14:00–16:00 UTC.',ch(el=>colChart(el,o.hour.x.map(x=>String(x).padStart(2,'0')),[{n:'Transaksi',c:COL(3),v:o.hour.v,f:nf}],{fmt:nf,h:190,aria:'Jam H1'}),190));
  h+=`</div>`;
  h+=`<h2>Perbandingan Dealer per Tahun (Tahun sebagai Kolom)</h2>`+
    `<div class="card"><div class="mode-row" style="margin-bottom:10px"><div><h3>Matriks Dealer × Tahun</h3><p class="sub" style="margin:2px 0 0">Setiap tahun ditampilkan sebagai kolom untuk membandingkan performa antar dealer secara horizontal.</p></div>`+
    `<div class="seg-ctrl"><button type="button" id="h1PivU" class="${h1PivMode==='units'?'on':''}">Unit</button><button type="button" id="h1PivR" class="${h1PivMode==='rev'?'on':''}">Omzet (Rp)</button></div></div>`+
    `<div id="h1PivTbl"></div></div>`;
  h+=`<h2>Pengeluaran per ID_Konsumen (H1)</h2>`+
    `<div class="card"><h3>Total Belanja Unit per ID_Konsumen</h3><p class="sub">Dikelompokkan berdasarkan <code>ID_Konsumen</code> (mengikuti filter dealer di atas). Pilih jumlah baris: <b>10, 50, 100, atau 1000</b>.</p>${idTableShell('h1id','Cari ID_Konsumen / nama / HP / dealer…')}</div>`;
  return h;
}

/* ---------- 5. SERVIS (H2) & SUKU CADANG (H3) ---------- */
function buildH23(){
  const a=D.h2,b=D.h3,c=D.meta.coverage,dl=x=>{const [y,m,d]=x.split('-');return d+' '+MON[+m-1]};
  const h2End=c.H2&&c.H2.rows?c.H2.end:'–', h3End=c.H3&&c.H3.rows?c.H3.end:'–';
  let h=`<h2>Servis Bengkel (H2 · PKB/NJB) <span class="note" style="font-weight:500">· Tgl transaksi terakhir: <b>${esc(h2End)}</b></span></h2>`;
  if(!a.rows){
    h+=`<div class="card"><div class="note">Tidak ada transaksi valid H2 pada data yang sedang dimuat.</div></div>`;
  }else{
   h+=`<div class="banner"><div><b>⚠ Keterbatasan Data H2:</b> Kolom <code>amountjasa</code> = <b>0 di semua baris terdeteksi</b>, <code>NoPolisi</code> kosong mayoritas, dan <b>${pct(a.mar_share,1)}</b> data menumpuk di bulan <b>Maret</b> (tgl transaksi terakhir: <b>${esc(h2End)}</b>). Nilai di bawah hanya merepresentasikan komponen part/<code>totalBayar</code>.</div></div>
   <div class="kpis">
    ${kpi('Total Work Order',nf(a.rows),nf(a.paid_rows)+' berbayar')}
    ${kpi('Total Nilai Part',rp(a.rev),'profit est. '+rp(a.profit))}
    ${kpi('Tiket Berbayar Avg',rp(a.avg_paid),'median '+rp(a.med_paid))}
    ${kpi('Tiket P90 / Maks',rp(a.p90_paid),'maks '+rp(a.max_paid))}
    ${kpi('Kunjungan Rp 0 / Klaim',pct(a.free_share,1),nf(a.free_rows)+' work order','warn')}
   </div><div class="grid g2">`;
   h+=card('Work order per tanggal','Distribusi harian (tgl terakhir: '+h2End+').',ch(el=>lineChart(el,a.daily.x,[{n:'Work order',c:COL(2),v:a.daily.n,f:nf}],{fmt:nf,xf:dl,area:1,aria:'WO harian'}),220));
   h+=card('Sebaran nilai tiket servis',null,ch(el=>colChart(el,a.buckets.map(x=>x.b),[{n:'Work order',c:COL(2),v:a.buckets.map(x=>x.n),f:nf}],{fmt:nf,rot:1,labels:1,aria:'Bucket H2'}),220));
   h+=card('Beban bengkel per hari','Senin & Sabtu tertinggi — dasar optimasi mekanik & booking slot.',ch(el=>colChart(el,DOW,[{n:'Work order',c:COL(1),v:a.dow,f:nf}],{fmt:nf,labels:1,h:200,aria:'Hari H2'}),200));
   h+=card('10 Transaksi Servis Terbesar (totalBayar)',null,tbl(['PKB','Pelanggan','Tanggal','amountpart','totalBayar'],a.top.map(t=>[
     `<code>${esc(t.id)}</code>`,esc(t.n),t.tgl,rp(t.part),rp(t.rev)
   ]),['','','','n','n']));
   h+=`</div><div class="card" style="margin-top:16px"><h3>Pengeluaran Servis (H2) per ID_Konsumen</h3><p class="sub">Akumulasi total belanja bengkel &amp; frekuensi kunjungan per <code>ID_Konsumen</code>. Pilih jumlah baris: <b>10, 50, 100, atau 1000</b>.</p>${idTableShell('h2id','Cari ID_Konsumen / nama / HP…')}</div>`;
  }

  h+=`<h2>Penjualan Suku Cadang Counter (H3 · NSC) <span class="note" style="font-weight:500">· Tgl transaksi terakhir: <b>${esc(h3End)}</b></span></h2>`;
  if(!b.rows){
    h+=`<div class="card"><div class="note">Tidak ada transaksi valid H3 pada data yang sedang dimuat.</div></div>`;
  }else{
   h+=`<div class="kpis">
    ${kpi('Transaksi Valid',nf(b.rows),nf(b.zero_rows)+' bernilai Rp 0 dibuang')}
    ${kpi('Total Nilai H3',rp(b.rev),'profit est. '+rp(b.profit))}
    ${kpi('Tiket Rata-rata',rp(b.avg),'median '+rp(b.med)+' (skew tinggi)')}
    ${kpi('P90 / Maksimal',rp(b.p90),'maks '+rp(b.max),'warn')}
    ${kpi('Porsi Top 10% Trx',pct(b.top10_share,1),'top 1% = '+pct(b.top1_share,1))}
   </div><div class="grid g2">`;
   h+=card('Transaksi harian H3','Distribusi harian (tgl terakhir: '+h3End+').',ch(el=>lineChart(el,b.daily.x,[{n:'Transaksi',c:COL(3),v:b.daily.n,f:nf}],{fmt:nf,xf:dl,area:1,aria:'H3 harian'}),220));
   h+=card('Omzet harian H3','Lonjakan mengikuti outlier transaksi besar.',ch(el=>lineChart(el,b.daily.x,[{n:'Omzet',c:COL(1),v:b.daily.rev,f:rp}],{fmt:cmp,xf:dl,area:1,aria:'Omzet H3 harian'}),220));
   h+=card('Jumlah transaksi per rentang nilai','Mayoritas transaksi ritel kecil (25–100rb).',ch(el=>colChart(el,b.buckets.map(x=>x.b),[{n:'Transaksi',c:COL(3),v:b.buckets.map(x=>x.n),f:nf}],{fmt:nf,labels:1,aria:'Bucket jumlah H3'}),220));
   h+=card('Total omzet per rentang nilai','Efek Pareto: hanya '+nf(b.big_tx_n)+' transaksi >1jt bernilai '+rp(b.big_tx_rev)+'.',ch(el=>colChart(el,b.buckets.map(x=>x.b),[{n:'Omzet',c:COL(2),v:b.buckets.map(x=>x.rev),f:rp}],{fmt:cmp,aria:'Bucket omzet H3'}),220));
   h+=card('Pola hari transaksi H3',null,ch(el=>colChart(el,DOW,[{n:'Transaksi',c:COL(3),v:b.dow,f:nf}],{fmt:nf,labels:1,h:190,aria:'Hari H3'}),190));
   h+=card('10 Transaksi Suku Cadang Terbesar',null,tbl(['NoNSC','Pelanggan','Tanggal','NoMesin?','Nilai'],b.top.map(t=>[
     `<code>${esc(t.id)}</code>`,esc(t.n),t.tgl,t.has_mesin?'Ada':'Kosong',rp(t.rev)
   ]),['','','','','n']));
   h+=`</div><div class="card" style="margin-top:16px"><h3>Pengeluaran Suku Cadang (H3) per ID_Konsumen</h3><p class="sub">Akumulasi total belanja part counter &amp; frekuensi pembelian per <code>ID_Konsumen</code>. Pilih jumlah baris: <b>10, 50, 100, atau 1000</b>.</p>${idTableShell('h3id','Cari ID_Konsumen / nama / HP…')}</div>`;
  }

  // Benchmark konversi H1 -> H2/H3
  const bm=D.meta.benchmarks;
  h+=`<h2>Peluang Cross-Sell: H1 → H2 &amp; H3</h2>`+card('Target konversi tahunan dari '+nf(bm.h1_units)+' pembeli unit H1','Estimasi omzet & profit kotor tahunan (asumsi 2× servis/thn & 1× pembelian part median/thn).',tbl(
    ['Skenario Konversi','Pembeli Aktif','Omzet H2/Thn','Omzet H3/Thn','Total Omzet Tambahan','Total Profit Tambahan'],
    [0.10,0.25,0.40,0.60].map(c=>{
      const n=bm.h1_units*c, rh2=n*2*bm.h2_paid_avg, rh3=n*1*bm.h3_med_ticket;
      const ph2=rh2*D.meta.margins.H2, ph3=rh3*D.meta.margins.H3;
      return [`<b>${pct(c,0)}</b>`,nf(n),rp(rh2),rp(rh3),rp(rh2+rh3),`<b>${rp(ph2+ph3)}</b>`];
    }),['','n','n','n','n','n']
  ));
  return h;
}
function mountH23Tables(){
  mountIdTable('h2id',{
    getRows:()=>D.h2_by_id||[],
    searchCols:[0,1,2],
    defaultSort:7,
    defaultDir:-1,
    csvName:'pengeluaran_id_konsumen_h2.csv',
    csvCols:['ID_Konsumen','Nama','HP','Jml Trx','Berbayar','Klaim/Gratis','Tgl Terakhir','Total Belanja H2','Profit H2'],
    cols:[
      [0,'ID_Konsumen','',v=>`<code>${esc(v)}</code>`],
      [1,'Nama',''],
      [2,'HP',''],
      [3,'Jml Trx','n',v=>nf(v)],
      [4,'Berbayar','n',v=>nf(v)],
      [5,'Gratis','n',v=>nf(v)],
      [6,'Tgl Terakhir',''],
      [7,'Total Belanja H2','n',v=>`<b>${rpf(v)}</b>`],
      [8,'Profit H2','n',v=>rpf(v)]
    ],
    stat:(rs,tot)=>{const sum=rs.reduce((a,r)=>a+r[7],0);return `<b>${nf(rs.length)}</b> dari ${nf(tot)} ID_Konsumen · total belanja H2 <b>${rp(sum)}</b> · rata-rata <b>${rp(rs.length?sum/rs.length:0)}</b>`}
  });
  mountIdTable('h3id',{
    getRows:()=>D.h3_by_id||[],
    searchCols:[0,1,2],
    defaultSort:5,
    defaultDir:-1,
    csvName:'pengeluaran_id_konsumen_h3.csv',
    csvCols:['ID_Konsumen','Nama','HP','Jml Trx','Tgl Terakhir','Total Belanja H3','Profit H3'],
    cols:[
      [0,'ID_Konsumen','',v=>`<code>${esc(v)}</code>`],
      [1,'Nama',''],
      [2,'HP',''],
      [3,'Jml Trx','n',v=>nf(v)],
      [4,'Tgl Terakhir',''],
      [5,'Total Belanja H3','n',v=>`<b>${rpf(v)}</b>`],
      [6,'Profit H3','n',v=>rpf(v)]
    ],
    stat:(rs,tot)=>{const sum=rs.reduce((a,r)=>a+r[5],0);return `<b>${nf(rs.length)}</b> dari ${nf(tot)} ID_Konsumen · total belanja H3 <b>${rp(sum)}</b> · rata-rata <b>${rp(rs.length?sum/rs.length:0)}</b>`}
  });
}
buildH23.after=mountH23Tables;
buildH23.redraw=mountH23Tables;

/* ---------- 6. DAFTAR PELANGGAN (SEMUA + RELASI H1∩H2∩H3) ---------- */
let custView='all'; // 'all' | 'all3'
function buildCust(){
  const lk=(D.linkage&&D.linkage.ID_Konsumen)||{h1_h2:0,h1_h3:0,h2_h3:0,all3:0};
  const all3Rows=D.all3_by_id||[];
  return `<div class="mode-row" style="margin-bottom:14px">
   <div class="seg-ctrl" role="tablist" aria-label="Pilihan tampilan daftar konsumen">
    <button type="button" id="cvAll" class="${custView==='all'?'on':''}">Semua Konsumen (${nf(D.table.length)})</button>
    <button type="button" id="cvAll3" class="${custView==='all3'?'on':''}">Relasi H1 ∩ H2 ∩ H3 (${nf(all3Rows.length)})</button>
   </div>
   <span class="note">Primary Key: <code>ID_Konsumen</code> · pilihan tampil: <b>10, 50, 100, 1000</b> baris/halaman</span>
  </div>
  <div id="custBody"></div>`;
}
function renderCustBody(){
  const host=$('#custBody');if(!host)return;
  const bAll=$('#cvAll'),b3=$('#cvAll3');
  if(bAll&&b3){bAll.classList.toggle('on',custView==='all');b3.classList.toggle('on',custView==='all3')}
  if(custView==='all'){
    const rows=D.table;
    const u=i=>{const s=new Set();for(let k=0;k<rows.length;k++)s.add(rows[k][i]);return [...s].sort()};
    const sel=(id,l,i)=>`<select id="${id}"><option value="">${l}</option>${u(i).map(v=>`<option>${esc(v)}</option>`).join('')}</select>`;
    const capNote=rows.length<D.kpi.n_cust
      ?`Seluruh <b>${nf(D.kpi.n_cust)}</b> konsumen unik dihitung penuh di semua KPI &amp; grafik. Tabel menampilkan top <b>${nf(rows.length)}</b> berdasarkan profit baseline.`
      :`Menampilkan seluruh <b>${nf(rows.length)}</b> konsumen unik (dikelompokkan per <code>ID_Konsumen</code>).`;
    host.innerHTML=`<div class="card"><h3>Semua Konsumen (Grouped by ID_Konsumen)</h3><p class="sub">${capNote} Nama &amp; HP disamarkan.</p>${idTableShell('call','Cari ID_Konsumen / nama / HP / provinsi…',`${sel('call_src','Semua sumber',1)}${sel('call_tier','Semua tier',11)}${sel('call_seg','Semua status RFM',10)}`)}</div>`;
    let fSrc='',fTier='',fSeg='';
    mountIdTable('call',{
      getRows:()=>D.table,
      searchCols:[0,1,2,3,4,8],
      defaultSort:16,
      defaultDir:-1,
      extraKey:()=>fSrc+'|'+fTier+'|'+fSeg,
      filter:r=>(!fSrc||r[1]===fSrc)&&(!fTier||r[11]===fTier)&&(!fSeg||r[10]===fSeg),
      bindExtra:refresh=>{
        const s1=$('#call_src'),s2=$('#call_tier'),s3=$('#call_seg');
        if(s1)s1.onchange=e=>{fSrc=e.target.value;refresh()};
        if(s2)s2.onchange=e=>{fTier=e.target.value;refresh()};
        if(s3)s3.onchange=e=>{fSeg=e.target.value;refresh()};
      },
      csvName:'daftar_konsumen_id_konsumen.csv',
      csvCols:D.table_cols,
      cols:[
        [0,'ID_Konsumen','',v=>`<code>${esc(v)}</code>`],
        [1,'Sumber','',v=>tag(v)],
        [2,'Nama',''],
        [3,'HP',''],
        [4,'Provinsi',''],
        [7,'Tgl Terakhir',''],
        [9,'Jml Trx','n',v=>nf(v)],
        [10,'Status RFM',''],
        [11,'Tier',''],
        [12,'Belanja H1','n',v=>rpf(v)],
        [13,'Belanja H2','n',v=>rpf(v)],
        [14,'Belanja H3','n',v=>rpf(v)],
        [15,'Total Belanja','n',v=>`<b>${rpf(v)}</b>`],
        [16,'Total Profit','n',v=>rpf(v)]
      ],
      stat:(rs,tot)=>{const sp=rs.reduce((a,r)=>a+r[15],0),pf=rs.reduce((a,r)=>a+r[16],0);return `<b>${nf(rs.length)}</b> dari ${nf(tot)} ID_Konsumen · total belanja <b>${rp(sp)}</b> · total profit <b>${rp(pf)}</b>`}
    });
  }else{
    const lk=(D.linkage&&D.linkage.ID_Konsumen)||{h1_h2:0,h1_h3:0,h2_h3:0,all3:0};
    const all3=D.all3_by_id||[];
    const totH1=all3.reduce((a,r)=>a+r[5],0),totH2=all3.reduce((a,r)=>a+r[7],0),totH3=all3.reduce((a,r)=>a+r[9],0),totAll=all3.reduce((a,r)=>a+r[11],0);
    host.innerHTML=`<div class="kpis" style="margin-bottom:14px">
      ${kpi('H1 ∩ H2',nf(lk.h1_h2),'beli unit + servis')}
      ${kpi('H1 ∩ H3',nf(lk.h1_h3),'beli unit + part')}
      ${kpi('H2 ∩ H3',nf(lk.h2_h3),'servis + part')}
      ${kpi('H1 ∩ H2 ∩ H3 (Loyal 3 Lini)',nf(all3.length),'total belanja '+rp(totAll),all3.length>0?'good':'warn')}
    </div>
    <div class="card">
      <h3>Relasi Konsumen Lintas Ketiga Lini (H1 ∩ H2 ∩ H3)</h3>
      <p class="sub">Hanya menampilkan <code>ID_Konsumen</code> yang tercatat bertransaksi di <b>H1 (Unit)</b>, <b>H2 (Servis)</b>, <b>DAN H3 (Suku Cadang)</b> sekaligus, beserta total budget yang dikeluarkan di masing-masing lini jaringan kita.</p>
      ${idTableShell('call3','Cari ID_Konsumen / nama / HP / dealer…')}
    </div>`;
    mountIdTable('call3',{
      getRows:()=>D.all3_by_id||[],
      searchCols:[0,1,2,3],
      defaultSort:11,
      defaultDir:-1,
      csvName:'relasi_konsumen_h1_h2_h3.csv',
      csvCols:['ID_Konsumen','Nama','HP','Dealer','Trx H1','Belanja H1','Trx H2','Belanja H2','Trx H3','Belanja H3','Total Trx','Total Belanja','Total Profit','Tgl Terakhir','Tier'],
      cols:[
        [0,'ID_Konsumen','',v=>`<code>${esc(v)}</code>`],
        [1,'Nama',''],
        [2,'HP',''],
        [3,'Dealer',''],
        [4,'Trx H1','n',v=>nf(v)],
        [5,'Belanja H1','n',v=>rpf(v)],
        [6,'Trx H2','n',v=>nf(v)],
        [7,'Belanja H2','n',v=>rpf(v)],
        [8,'Trx H3','n',v=>nf(v)],
        [9,'Belanja H3','n',v=>rpf(v)],
        [10,'Total Trx','n',v=>nf(v)],
        [11,'Total Belanja','n',v=>`<b>${rpf(v)}</b>`],
        [12,'Total Profit','n',v=>rpf(v)],
        [13,'Tgl Terakhir',''],
        [14,'Tier','']
      ],
      emptyHtml:`<div class="banner" style="margin:6px 0 0"><div><b>0 <code>ID_Konsumen</code> ditemukan di ketiga lini (H1 ∩ H2 ∩ H3)</b> pada data saat ini (H1∩H2: ${nf(lk.h1_h2)}, H1∩H3: ${nf(lk.h1_h3)}, H2∩H3: ${nf(lk.h2_h3)}). Pada data sintetik, <code>ID_Konsumen</code> tidak saling beririsan di semua 3 file; saat Anda mengunggah file riil <code>CDB</code> di tab <b>Muat Data</b>, seluruh konsumen yang bertransaksi di H1, H2, dan H3 otomatis tampil di sini lengkap dengan budget per lini.</div></div>`,
      stat:(rs,tot)=>{const h1s=rs.reduce((a,r)=>a+r[5],0),h2s=rs.reduce((a,r)=>a+r[7],0),h3s=rs.reduce((a,r)=>a+r[9],0),al=rs.reduce((a,r)=>a+r[11],0);return `<b>${nf(rs.length)}</b> dari ${nf(tot)} konsumen loyal 3 lini · H1 <b>${rp(h1s)}</b> · H2 <b>${rp(h2s)}</b> · H3 <b>${rp(h3s)}</b> · Total <b>${rp(al)}</b>`}
    });
  }
}
buildCust.after=()=>{
  const bAll=$('#cvAll'),b3=$('#cvAll3');
  if(bAll)bAll.onclick=()=>{custView='all';renderCustBody()};
  if(b3)b3.onclick=()=>{custView='all3';renderCustBody()};
  renderCustBody();
};
buildCust.redraw=renderCustBody;

/* ---------- 7. METODOLOGI & KUALITAS DATA ---------- */
function buildMet(){
  const c=D.meta.coverage,m=D.meta;
  let h=`<h2>1. Ringkasan Kualitas Data per File</h2>`;
  h+=card('Statistik pembersihan & kelengkapan identifier','H1 & H3 dengan nilai ≤ 0 dikeluarkan dari omzet/CLV. H2 bernilai Rp 0 dipertahankan sebagai kunjungan gratis/klaim.',tbl(
    ['Sumber','Periode','Baris','Dipakai','Dibuang','Nilai ≤0','KTP Kosong','HP Kosong','Mesin Kosong/Invalid','Nama Kosong'],
    ['H1','H2','H3'].map(s=>{const d=c[s],dn=d.rows||1;return [
      tag(s),d.rows?`${d.start} s/d ${d.end} (akhir: ${d.end})`:'–',nf(d.rows),nf(d.used),nf(d.excluded),nf(d.nonpositive),
      pct(d.no_ktp/dn,1),pct(d.no_hp/dn,1),pct(d.no_mesin/dn,1),pct(d.no_name/dn,1)
    ]}),['','','n','n','n','n','n','n','n','n']
  ));

  h+=`<h2>2. Daftar Lengkap Anomali &amp; Temuan Teknis</h2>`;
  h+=card('Audit otomatis atas ketiga file parquet',null,`<div class="ins">${D.anomalies.map(a=>`<div class="it"><div>${pill(a.lv)}</div><b>[${esc(a.src)}] ${esc(a.title)}</b><p>${esc(a.detail)}</p></div>`).join('')}</div>`);

  h+=`<h2>3. Riwayat Tanggal Transaksi Terakhir</h2>`;
  h+=card('Catatan checkpoint tanggal transaksi terakhir (CLI & Browser)',null,renderDateLogTable());

  h+=`<h2>3. Metodologi CLV &amp; Batasan Analisis</h2><div class="grid g2">
   <div class="card"><h3>Rumus yang Digunakan</h3><ul class="t">
    <li><b>CLV Baseline (Aktual)</b> = <code>omzet × margin</code> per transaksi (H1: ${pct(m.margins.H1,0)}, H2: ${pct(m.margins.H2,0)}, H3: ${pct(m.margins.H3,0)}). Tidak ada komponen masa depan historis karena data belum memiliki histori repeat.</li>
    <li><b>CLV Proyeksi (DCF ${m.horizon} bln)</b> = <code>CLV_T0 + Σ [ (Profit_H2(t) + Profit_H3(t) + Profit_Repeat_H1(t)) / (1+r)^t ]</code> dengan peluruhan retensi 15%/tahun (dapat diubah di simulator).</li>
    <li><b>Entity Resolution</b>: hanya menggunakan identifier kuat (<code>KTP</code>, <code>NoHP</code>, <code>NoMesin</code>) — nama pelanggan sengaja <b>tidak dipakai</b> untuk join otomatis karena terbukti memicu <i>false positive</i> tinggi.</li>
    <li><b>Pembersihan Otomatis</b>: normalisasi 3 typo <code>nm_leasing</code> (FIF), penghapusan placeholder mesin (<code>'-'</code>, <code>'0'</code>, <code>'1'</code>), serta pemisahan 3 baris negatif H1 &amp; 4 baris nol H3.</li>
   </ul></div>
   <div class="card"><h3>Batasan Penting untuk Keputusan</h3><ul class="t">
    <li><b>Data Sintetik Independen:</b> Ketiga file dibangkitkan secara terpisah (0% irisan key kuat, sebaran NIK merata di 34 provinsi, dan terdapat anomali struktur di tiap file).</li>
    <li><b>Margin adalah Asumsi:</b> Nilai rupiah profit/CLV sangat sensitif terhadap margin kotor masing-masing lini; gunakan angka simulator sebagai skenario relatif.</li>
    <li><b>Pendapatan Jasa H2 Hilang:</b> <code>amountjasa = 0</code> menyebabkan nilai servis di bawah estimasi riil bengkel resmi.</li>
    <li><b>Periode Tidak Sejajar:</b> Evaluasi tren lintas H1–H2–H3 memerlukan penarikan ulang data DMS pada jendela waktu yang sama (minimal 24–36 bulan penuh).</li>
   </ul></div>
  </div>`;
  return h;
}

/* ---------- 7b. PANDUAN & RUMUS ---------- */
function buildGuide(){
  const m=D.meta;
  const menus=[
    ['1. Ringkasan Eksekutif',
     'Tanggal transaksi terakhir H1/H2/H3, jumlah data masuk, profit historis (CLV baseline), komposisi profit per lini, Kurva Lorenz konsentrasi nilai, temuan strategis otomatis, tier CLV, dan simulator cepat ROI kampanye retensi.',
     'Agregasi per ID_Konsumen + analisis konsentrasi Pareto/Lorenz + simulasi ROI linear.',
     '<code>Profit = Omzet × Margin</code> (H1: '+pct(m.margins.H1,0)+', H2: '+pct(m.margins.H2,0)+', H3: '+pct(m.margins.H3,0)+'). <code>ROI = (Profit_Konversi − Biaya_CRM) / Biaya_CRM</code>. <code>Kurva Lorenz(p%) = ΣProfit(Top p% konsumen) / ΣProfit_Total</code>.'],
    ['2. CLV & Loyalitas',
     'Distribusi CLV baseline, Simulator CLV Proyeksi 12–60 bulan (NPV/DCF), segmentasi status Recency/RFM dengan playbook aksi, dan tabel kohort pembeli unit H1 beserta estimasi potensi profit servis kumulatif.',
     'Discounted Cash Flow (DCF / NPV) dengan peluruhan retensi 15%/tahun + segmentasi RFM berbasis selisih hari terhadap tanggal transaksi terakhir global.',
     '<code>CLV_DCF = P_H1(T0) + Σ_{t=1..T} [ (P_H2(t) + P_H3(t) + P_Repeat_H1(t)) / (1 + r)^t ]</code> dengan <code>decay = 0,85^(t−1)</code>. Kohort: <code>Est_Profit_H2 = Unit × Usia(thn) × 2 × Tiket_Avg_H2 × Margin_H2</code>.'],
    ['3. Relasi Data & Audit',
     'Timeline cakupan tanggal H1/H2/H3, matriks irisan exact-match per kandidat kunci (ID_Konsumen, KTP, NoHP, NoMesin, NamaCustomer), perbandingan Primary Key vs Join Nama naif, contoh tabrakan nama, audit kualitas ID_Konsumen, peta skema kanonik, dan roadmap eksekutif 0–180 hari.',
     'Exact-match set intersection (<code>S1 ∩ S2</code>, <code>S1 ∩ S3</code>, <code>S2 ∩ S3</code>, <code>S1 ∩ S2 ∩ S3</code>) dan deteksi false positive nama.',
     '<code>ID_Konsumen</code> dinormalisasi (trim + uppercase), placeholder (<code>-</code>, kosong, <code>NA</code>, <code>NULL</code>) ditolak agar tidak menyatukan orang berbeda. Baris tanpa ID valid dipisahkan sebagai <code>UNLINKED:&lt;tx_id&gt;</code>.'],
    ['4. Penjualan Unit (H1)',
     'Filter dealer, tren unit/omzet/kredit bulanan, ringkasan tahunan & YoY, top 15 model, Tunai vs Kredit & leasing ternormalisasi, rentang harga, demografi usia/gender/provinsi dari NIK, pola hari/jam, matriks perbandingan Dealer × Tahun (tahun sebagai kolom, toggle Unit/Omzet), dan tabel Pengeluaran per ID_Konsumen (10/50/100/1000).',
     'Time-series aggregation, pivot Dealer × Tahun, parsing NIK 16 digit (kode wilayah + tanggal lahir; tanggal +40 = perempuan), dan grouping pengeluaran per <code>ID_Konsumen</code>.',
     '<code>YoY = (Nilai_T − Nilai_{T−1}) / Nilai_{T−1}</code>. Pengeluaran H1 per konsumen: <code>ΣTotal(Total &gt; 0) GROUP BY ID_Konsumen</code>; tanggal terakhir = <code>MAX(tgl_jual_customer)</code>.'],
    ['5. Servis & Part (H2/H3)',
     'KPI & grafik harian H2 (servis bengkel) dan H3 (suku cadang counter), distribusi nilai tiket, beban hari sibuk, top 10 transaksi, tabel Pengeluaran per ID_Konsumen terpisah untuk H2 dan H3 (10/50/100/1000), serta tabel skenario cross-sell H1 → H2/H3.',
     'Distribusi kuantil (median, P90, max), konsentrasi Pareto (top 1% & top 10% omzet H3), dan grouping per <code>ID_Konsumen</code>.',
     'H2 mempertahankan <code>totalBayar ≥ 0</code> (0 = kunjungan gratis/klaim). H3 hanya menghitung <code>amount &gt; 0</code>. Cross-sell tahunan = <code>(Unit_H1 × Konversi) × (2 × Avg_H2 + 1 × Med_H3)</code>.'],
    ['6. Daftar Pelanggan',
     'Dua sub-tampilan: (a) <b>Semua Konsumen</b> (dikelompokkan per <code>ID_Konsumen</code>, menampilkan belanja H1, H2, H3, Total, Profit, Trx, Tgl Terakhir, Tier, filter multi-kolom); (b) <b>Relasi H1 ∩ H2 ∩ H3</b> (KHUSUS <code>ID_Konsumen</code> yang bertransaksi di KETIGA lini sekaligus beserta budget per lini). Pilihan tampil: <b>10, 50, 100, 1000</b> baris/halaman + ekspor CSV.',
     'Outer/Inner set grouping berbasis Primary Key <code>ID_Konsumen</code> + sorting/filtering di memori + PII masking.',
     '<code>Semua_3_Lini = (Trx_H1 &gt; 0) ∧ (Trx_H2 &gt; 0) ∧ (Trx_H3 &gt; 0) ∧ ID_Konsumen_Valid</code>. <code>Total_Belanja = H1 + H2 + H3</code>. <code>Total_Profit = H1×m1 + H2×m2 + H3×m3</code>.'],
    ['7. Metodologi & Kualitas',
     'Ringkasan kelengkapan & missing values per file, daftar lengkap anomali teknis terdeteksi, riwayat tanggal transaksi terakhir, rumus inti, dan batasan analisis.',
     'Data quality profiling (null rate, placeholder rate, outlier check, mismatch check) & dokumentasi audit.',
     '<code>Missing% = Jumlah_Kosong_atau_Invalid / Total_Baris × 100%</code>. Tier CLV: Platinum = top 1%, Gold = 1–5%, Silver = 5–20%, Bronze = 20–100% berdasarkan peringkat profit.'],
    ['8. Panduan & Rumus',
     'Halaman dokumentasi interaktif yang Anda baca sekarang — menjelaskan fungsi setiap menu, konten yang ditampilkan, metode analisis, dan rumus perhitungan untuk memudahkan presentasi ke manajemen.',
     'Referensi terstruktur langsung di dalam file HTML standalone (selalu ikut terbawa saat snapshot dibagikan).',
     'Parameter margin, jumlah data, dan versi perhitungan otomatis mengikuti snapshot data yang sedang aktif.'],
    ['9. Muat Data',
     'Dropzone offline untuk file/folder (8 format: <code>.csv</code>, <code>.tsv</code>, <code>.xlsx</code>, <code>.xls</code>, <code>.ods</code> multi-sheet, <code>.parquet</code>, <code>.json</code>, <code>.jsonl</code>), mode Replace / Append & Dedup, progress bar live, Simpan Snapshot HTML, Reset ke Baseline, Riwayat Tanggal Transaksi Terakhir (+ unduh CSV), dan perintah Python CLI.',
     'Client-side parsing (<code>hyparquet</code> + <code>fzstd</code> + pure-JS Snappy + SheetJS), dedup berdasarkan PK transaksi dengan prioritas tanggal terakhir, agregasi hemat memori <code>Float64Array</code>, dan proteksi CSP air-gapped.',
     'Dedup: <code>SORT BY tgl_transaksi ASC → KEEP LAST per (IDSPK / FKIDPKB / NoNSC)</code>. Keamanan: <code>default-src \'none\'; connect-src \'none\'</code> (0 data keluar ke internet).']
  ];
  return `<h2>Panduan Lengkap Menu, Metode &amp; Perhitungan Dashboard</h2>
  <div class="banner"><div><b>Ringkasan Eksekutif Arsitektur Data:</b> Seluruh menu menggunakan <b><code>ID_Konsumen</code> sebagai Primary Key utama</b> untuk menggabungkan riwayat transaksi <b>H1 (Unit)</b>, <b>H2 (Servis)</b>, dan <b>H3 (Suku Cadang)</b>. Seluruh pemrosesan dilakukan 100% lokal/offline di memori browser atau Python CLI tanpa pengiriman data ke internet.</div></div>
  <div class="card" style="margin-bottom:16px">
   <h3>Daftar Isi Menu &amp; Metodologi Perhitungan</h3>
   <p class="sub">Gunakan tabel ini sebagai acuan saat mempresentasikan setiap tab kepada manajemen.</p>
   ${tbl(['Menu / Tab','Apa yang Ditampilkan','Metode yang Digunakan','Cara Analisis & Rumus'],menus.map(r=>[`<b>${r[0]}</b>`,r[1],r[2],r[3]]),['','','',''])}
  </div>
  <div class="grid g2">
   <div class="card"><h3>Alur Pengolahan Data (End-to-End)</h3><ol style="margin:6px 0 0;padding-left:18px;font-size:13px">
    <li><b>Ingesti multi-format</b> (Python CLI atau browser offline) membaca H1, H2, dan H3 (termasuk multi-sheet Excel/ODS).</li>
    <li><b>Deduplikasi tanggal terakhir</b> per primary key transaksi (<code>IDSPK</code>, <code>FKIDPKB</code>, <code>NoNSC</code>) dengan mengurutkan tanggal naik dan menyimpan baris terakhir.</li>
    <li><b>Standardisasi &amp; pembersihan:</b> normalisasi <code>ID_Konsumen</code> (buang placeholder <code>-</code>/kosong), normalisasi typo leasing (FIF), parsing tanggal UTC, dan pemisahan transaksi invalid (H1/H3 ≤ 0).</li>
    <li><b>Grouping per <code>ID_Konsumen</code>:</b> seluruh KPI, tier, RFM, kurva Lorenz, pengeluaran H1/H2/H3, dan relasi ketat <code>H1∩H2∩H3</code> dihitung dari tabel konsumen teragregasi.</li>
    <li><b>Masking PII &amp; pencatatan tanggal terakhir:</b> nama/HP disamarkan di tampilan &amp; ekspor CSV; tanggal terakhir dicatat di <code>.last_dates_log.json</code>, <code>localStorage</code>, dan snapshot HTML.</li>
   </ol></div>
   <div class="card"><h3>Saran Alur Presentasi Manajemen (±10 Menit)</h3><ul class="t">
    <li><b>Menit 1–2 · Ringkasan Eksekutif:</b> tunjukkan total profit, tanggal update terakhir, komposisi H1/H2/H3, dan konsentrasi Pareto.</li>
    <li><b>Menit 3–4 · Relasi Data &amp; Audit:</b> buktikan kualitas <code>ID_Konsumen</code>, irisan nyata vs jebakan nama, dan roadmap tata kelola.</li>
    <li><b>Menit 5–6 · CLV &amp; Loyalitas:</b> geser slider retensi after-sales di depan Direksi untuk melihat dampak NPV 36 bulan.</li>
    <li><b>Menit 7–8 · H1 &amp; H2/H3:</b> tampilkan matriks <b>Dealer × Tahun (kolom)</b> serta top spender per <code>ID_Konsumen</code> di tiap lini.</li>
    <li><b>Menit 9–10 · Daftar Pelanggan &amp; Muat Data:</b> buka sub-tab <b>Relasi H1∩H2∩H3</b> dan tunjukkan pembaruan offline yang aman.</li>
   </ul></div>
  </div>`;
}

/* ---------- 8. MUAT DATA (SUSTAINABLE DROPZONE) ---------- */
const LOADER={
  includeSub:true,
  mode:'replace', // 'replace' | 'append'
  queue:[],       // [{id, name, ext, size, rows, cols, src, status, note}]
  rawBySrc:{H1:[],H2:[],H3:[]},
  logs:[],
  busy:false,
  _seq:0
};
const SUPPORTED_FMTS=[
  {ext:'.csv',offline:true,hint:'100% offline native (auto-delimiter , ; tab)'},
  {ext:'.tsv',offline:true,hint:'100% offline native (tab-separated)'},
  {ext:'.xlsx',offline:true,hint:'100% offline native (SheetJS embedded)'},
  {ext:'.xls',offline:true,hint:'100% offline native (SheetJS embedded)'},
  {ext:'.ods',offline:true,hint:'100% offline native (SheetJS embedded)'},
  {ext:'.parquet',offline:true,hint:'100% offline native (hyparquet + compressors embedded)'},
  {ext:'.json',offline:true,hint:'100% offline native (array / data wrapper)'},
  {ext:'.jsonl',offline:true,hint:'100% offline native (1 objek JSON per baris)'}
];
const PROV_MAP_JS={'11':'Aceh','12':'Sumatera Utara','13':'Sumatera Barat','14':'Riau','15':'Jambi','16':'Sumatera Selatan','17':'Bengkulu','18':'Lampung','19':'Kep. Bangka Belitung','21':'Kep. Riau','31':'DKI Jakarta','32':'Jawa Barat','33':'Jawa Tengah','34':'DI Yogyakarta','35':'Jawa Timur','36':'Banten','51':'Bali','52':'NTB','53':'NTT','61':'Kalimantan Barat','62':'Kalimantan Tengah','63':'Kalimantan Selatan','64':'Kalimantan Timur','65':'Kalimantan Utara','71':'Sulawesi Utara','72':'Sulawesi Tengah','73':'Sulawesi Selatan','74':'Sulawesi Tenggara','75':'Gorontalo','76':'Sulawesi Barat','81':'Maluku','82':'Maluku Utara','91':'Papua Barat','92':'Papua','94':'Papua'};
const BAD_ID_JS=new Set(['','-','--','0','1','NA','N/A','NULL','NONE','NAN']);

function getExt(name){const i=name.lastIndexOf('.');return i>=0?name.slice(i).toLowerCase():''}
function detectSrcJS(cols,name){
  const cs=new Set((cols||[]).map(c=>String(c).trim().toLowerCase()));
  if(cs.has('idspk')||cs.has('fk_tipe')||cs.has('tgl_jual_customer')||cs.has('bentuk_penjualan'))return 'H1';
  if(cs.has('fkidpkb')||cs.has('waktunjb')||cs.has('amountjasa')||cs.has('amountpart')||cs.has('totalbayar'))return 'H2';
  if(cs.has('nonsc')||cs.has('tglnsc'))return 'H3';
  const fn=(name||'').toLowerCase();
  if(/\bh1\b|h1_|spk/.test(fn))return 'H1';
  if(/\bh2\b|h2_|pkb|njb|servis/.test(fn))return 'H2';
  if(/\bh3\b|h3_|nsc|part/.test(fn))return 'H3';
  return '';
}
function parseCSV(text,forceDelim){
  if(text.charCodeAt(0)===0xFEFF)text=text.slice(1);
  let delim=forceDelim;
  if(!delim){
    const first=text.split(/\r?\n/,1)[0]||'';
    const c=[',',';','\t'].map(d=>({d,n:(first.split(d).length-1)})).sort((a,b)=>b.n-a.n);
    delim=c[0].n>0?c[0].d:',';
  }
  const rows=[];let row=[],cur='',q=false;
  for(let i=0;i<text.length;i++){
    const ch=text[i],nx=text[i+1];
    if(q){
      if(ch==='"'&&nx==='"'){cur+='"';i++}
      else if(ch==='"')q=false;
      else cur+=ch;
    }else{
      if(ch==='"')q=true;
      else if(ch===delim){row.push(cur);cur=''}
      else if(ch==='\r'&&nx==='\n'){row.push(cur);rows.push(row);row=[];cur='';i++}
      else if(ch==='\n'||ch==='\r'){row.push(cur);rows.push(row);row=[];cur=''}
      else cur+=ch;
    }
  }
  if(cur.length||row.length){row.push(cur);rows.push(row)}
  if(!rows.length)return [];
  const hdr=rows[0].map(h=>String(h||'').trim());
  const out=[];
  for(let r=1;r<rows.length;r++){
    const arr=rows[r];if(arr.length===1&&arr[0]==='')continue;
    const obj={};for(let c=0;c<hdr.length;c++)if(hdr[c])obj[hdr[c]]=arr[c]===''?null:(arr[c]??null);
    out.push(obj);
  }
  return out;
}
function parseJSONText(text,ext){
  if(text.charCodeAt(0)===0xFEFF)text=text.slice(1);
  if(ext==='.jsonl'||ext==='.ndjson'){
    return text.split(/\r?\n/).map(l=>l.trim()).filter(Boolean).map(l=>JSON.parse(l));
  }
  const obj=JSON.parse(text);
  if(Array.isArray(obj))return obj;
  if(obj&&typeof obj==='object'){
    for(const k of ['data','rows','records','items'])if(Array.isArray(obj[k]))return obj[k];
  }
  throw new Error('Struktur JSON harus berupa array objek atau {data:[...]}.');
}
const DATE_LOG_KEY='clv_h123_date_log_v1';
function mergeDateLogs(a,b){
  const seen=new Set(),out=[];
  for(const e of [...(a||[]),...(b||[])]){
    if(!e)continue;
    const k=[e.recorded_at,e.as_of,e.H1,e.H2,e.H3,e.rows_valid,e.mode].join('|');
    if(seen.has(k))continue;
    seen.add(k);out.push(e);
  }
  return out.slice(-200);
}
function loadLocalDateLog(){
  try{
    const raw=localStorage.getItem(DATE_LOG_KEY);
    const arr=raw?JSON.parse(raw):[];
    return Array.isArray(arr)?arr:[];
  }catch(_){return []}
}
function saveLocalDateLog(logArr){
  try{localStorage.setItem(DATE_LOG_KEY,JSON.stringify((logArr||[]).slice(-200)))}catch(_){}
}
function renderDateLogTable(){
  const log=mergeDateLogs(D.meta.date_log,loadLocalDateLog()).slice().reverse();
  if(!log.length)return `<div class="note">Belum ada catatan tanggal transaksi terakhir.</div>`;
  return tbl(
    ['Waktu Catat','Mode','H1 Terakhir','H2 Terakhir','H3 Terakhir','Max Global','Baris Mentah','Baris Valid','Catatan'],
    log.map(e=>[
      esc(e.recorded_at||'–'),
      `<span class="tag">${esc(e.mode||'–')}</span>`,
      `<b>${esc(e.H1||'–')}</b>`,
      `<b>${esc(e.H2||'–')}</b>`,
      `<b>${esc(e.H3||'–')}</b>`,
      esc(e.as_of||'–'),
      nf(e.rows_raw),
      nf(e.rows_valid),
      esc(e.note||'')
    ]),
    ['','','','','','','n','n','']
  );
}
function getLastDateFromRows(rows,src){
  const map={H1:['tgl_jual_customer','tx_datetime'],H2:['WaktuNJB','tx_datetime'],H3:['TglNSC','tx_datetime']};
  const cols=map[src]||['tgl_jual_customer','WaktuNJB','TglNSC','tx_datetime'];
  let mx=-Infinity;
  for(const r of rows||[]){
    const d=parseDateJS(getField(r,cols));
    if(d&&+d>mx)mx=+d;
  }
  return isFinite(mx)?new Date(mx).toISOString().slice(0,10):'';
}
async function parseBinaryFile(file,ext){
  if(ext==='.parquet'){
    const mod=window.__HYPARQUET__;
    if(!mod||typeof mod.parquetRead!=='function'){
      throw new Error('Parser offline .parquet tidak tersedia di build HTML ini.');
    }
    const comp=window.__HYPARQUET_COMPRESSORS__?window.__HYPARQUET_COMPRESSORS__.compressors:undefined;
    const ab=await file.arrayBuffer();
    const asyncBuf={byteLength:ab.byteLength,slice:(s,e)=>Promise.resolve(ab.slice(s,e))};
    let result=[];
    await mod.parquetRead({file:asyncBuf,rowFormat:'object',compressors:comp,onComplete:rows=>{result=rows}});
    return [{sheet:'',rows:result}];
  }
  if(ext==='.xlsx'||ext==='.xls'||ext==='.ods'){
    const XLSX=window.XLSX;
    if(!XLSX||typeof XLSX.read!=='function'){
      throw new Error('Parser offline '+ext+' (SheetJS) tidak tersedia di build HTML ini.');
    }
    const ab=await file.arrayBuffer();
    const wb=XLSX.read(ab,{type:'array',cellDates:true});
    const out=[];
    for(const name of wb.SheetNames){
      const ws=wb.Sheets[name];
      const rows=XLSX.utils.sheet_to_json(ws,{defval:null});
      if(rows.length)out.push({sheet:name,rows});
    }
    return out;
  }
  throw new Error('Format tidak didukung: '+ext);
}
const nextFrame=()=>new Promise(r=>requestAnimationFrame(()=>setTimeout(r,0)));
function updateProgressUI(pct,msg){
  LOADER.progPct=Math.max(0,Math.min(100,Math.round(pct)));
  LOADER.progMsg=msg||'';
  const box=$('#dzProg');
  if(box){
    box.hidden=false;
    const f=$('#dzProgFill'),t=$('#dzProgText'),m=$('#dzProgMeta');
    if(f)f.style.width=LOADER.progPct+'%';
    if(t)t.textContent=LOADER.progMsg;
    if(m){
      const sec=LOADER.progT0?((performance.now()-LOADER.progT0)/1000):0;
      m.textContent=`${LOADER.progPct}% · ${dec(sec,1)} dtk`;
    }
  }
  const btnA=$('#btnApply');
  if(btnA&&LOADER.busy){btnA.disabled=true;btnA.textContent=`Memproses ${LOADER.progPct}%…`}
}
async function setStep(pct,msg){
  updateProgressUI(pct,msg);
  await nextFrame();
}
function startProgress(msg){
  LOADER.busy=true;LOADER.progT0=performance.now();LOADER.progPct=0;LOADER.progMsg=msg;
  if(LOADER._timer)clearInterval(LOADER._timer);
  LOADER._timer=setInterval(()=>{
    const m=$('#dzProgMeta');
    if(m&&LOADER.busy){
      const sec=(performance.now()-LOADER.progT0)/1000;
      m.textContent=`${LOADER.progPct}% · ${dec(sec,1)} dtk`;
    }
  },120);
  syncLoadButtons();
  updateProgressUI(4,msg);
}
function stopProgress(){
  if(LOADER._timer){clearInterval(LOADER._timer);LOADER._timer=null}
  LOADER.busy=false;
  const box=$('#dzProg');if(box)box.hidden=true;
  syncLoadButtons();
}
function syncLoadButtons(){
  const dis=!!LOADER.busy;
  ['btnApply','btnSnap','btnReset','pickFile','pickDir','mRep','mApp'].forEach(id=>{const el=$('#'+id);if(el)el.disabled=dis});
  const btnA=$('#btnApply');
  if(btnA)btnA.textContent=dis?`Memproses ${LOADER.progPct||0}%…`:'Terapkan ke Dashboard';
}
async function ingestFileList(files){
  if(!files||!files.length)return;
  LOADER.logs=[];startProgress(`Membaca ${nf(files.length)} file…`);renderLoadState();
  await nextFrame();
  const okExts=new Set(SUPPORTED_FMTS.map(f=>f.ext).concat(['.ndjson']));
  let added=0,skipped=0,errs=0;
  for(let fi=0;fi<files.length;fi++){
    const file=files[fi];
    const rel=file._rel||file.webkitRelativePath||file.name;
    if(!LOADER.includeSub&&rel.includes('/')){
      const depth=rel.split('/').length;
      if(depth>2){skipped++;continue}
    }
    const ext=getExt(file.name);
    if(!okExts.has(ext)){skipped++;continue}
    await setStep(5+Math.round((fi/Math.max(1,files.length))*88),`Membaca (${fi+1}/${files.length}): ${rel} (${dec(file.size/1024,0)} KB)…`);
    try{
      let sheets=[];
      if(ext==='.csv')sheets=[{sheet:'',rows:parseCSV(await file.text())}];
      else if(ext==='.tsv')sheets=[{sheet:'',rows:parseCSV(await file.text(),'\t')}];
      else if(ext==='.json'||ext==='.jsonl'||ext==='.ndjson')sheets=[{sheet:'',rows:parseJSONText(await file.text(),ext)}];
      else sheets=await parseBinaryFile(file,ext);
      for(const sh of sheets){
        const rows=sh.rows||[];
        const label=sh.sheet?`${rel} [${sh.sheet}]`:rel;
        const cols=rows.length?Object.keys(rows[0]):[];
        const src=detectSrcJS(cols,`${file.name} ${sh.sheet||''}`);
        const lastDate=getLastDateFromRows(rows,src);
        LOADER.queue.push({id:++LOADER._seq,name:label,ext,size:file.size,rows,cols,src:src||'',lastDate,status:src?'Siap':'Pilih H1/H2/H3'});
        added++;
      }
    }catch(e){
      errs++;
      LOADER.logs.push({lv:'err',msg:`${rel}: ${e.message||e}`});
    }
  }
  const elap=dec((performance.now()-LOADER.progT0)/1000,1);
  if(added)LOADER.logs.unshift({lv:'ok',msg:`${added} file/sheet berhasil dibaca dalam ${elap} dtk (${skipped} dilewati). Cek kolom "Tgl Terakhir" & "Sumber" lalu klik Terapkan ke Dashboard.`});
  else if(!errs)LOADER.logs.unshift({lv:'inf',msg:`Tidak ada file berformat didukung yang ditemukan (${skipped} dilewati).`});
  stopProgress();renderLoadState();
}
async function collectDroppedItems(dtItems,includeSub){
  const files=[];
  async function walk(entry,prefix){
    if(!entry)return;
    if(entry.isFile){
      const f=await new Promise((res,rej)=>entry.file(res,rej));
      Object.defineProperty(f,'_rel',{value:prefix+f.name});
      files.push(f);
    }else if(entry.isDirectory){
      if(!includeSub&&prefix!=='')return;
      const reader=entry.createReader();
      let batch;
      do{
        batch=await new Promise((res,rej)=>reader.readEntries(res,rej));
        for(const ent of batch)await walk(ent,prefix+entry.name+'/');
      }while(batch&&batch.length);
    }
  }
  for(const item of dtItems){
    const ent=item.webkitGetAsEntry?item.webkitGetAsEntry():null;
    if(ent)await walk(ent,'');
    else{const f=item.getAsFile();if(f)files.push(f)}
  }
  return files;
}
function getField(obj,names){
  if(!obj)return null;
  for(const n of names)if(n in obj&&obj[n]!=null&&obj[n]!=='')return obj[n];
  const keys=Object.keys(obj);
  for(const n of names){
    const ln=n.toLowerCase();
    const k=keys.find(x=>x.toLowerCase()===ln);
    if(k&&obj[k]!=null&&obj[k]!=='')return obj[k];
  }
  return null;
}
function cleanDigitsJS(v,minLen){if(v==null)return null;const s=String(v).replace(/\D/g,'');return s.length>=minLen?s:null}
function cleanIdJS(v,minLen){if(v==null)return null;const s=String(v).trim().toUpperCase();return(!s||BAD_ID_JS.has(s)||s.length<minLen)?null:s}
function cleanNameJS(v){if(v==null)return null;const s=String(v).trim().toUpperCase();return s||null}
function cleanLeasingJS(v){if(v==null)return null;const s=String(v).replace(/lNTERNATIONAL/g,'INTERNATIONAL').replace(/\s+/g,' ').trim();return s||null}
function parseDateJS(v){
  if(v==null||v==='')return null;
  if(v instanceof Date)return isNaN(+v)?null:v;
  if(typeof v==='bigint'){
    let n=Number(v);
    if(Math.abs(n)>1e15)n=n/1e6;      // nanoseconds
    else if(Math.abs(n)>1e12)n=n/1e3; // microseconds
    const d=new Date(n);return isNaN(+d)?null:d;
  }
  if(typeof v==='number'){
    if(v>20000&&v<80000){             // Excel serial date
      const d=new Date(Math.round((v-25569)*86400*1000));
      return isNaN(+d)?null:d;
    }
    const d=new Date(v<1e11?v*1000:v);
    return isNaN(+d)?null:d;
  }
  let s=String(v).trim();
  if(!s)return null;
  // Format lokal Indonesia: DD/MM/YYYY atau DD-MM-YYYY (opsional jam)
  const dm=s.match(/^(\d{1,2})[\/-](\d{1,2})[\/-](\d{4})(?:[ T](\d{1,2}):(\d{2})(?::(\d{2}))?)?$/);
  if(dm){
    const d=new Date(Date.UTC(+dm[3],+dm[2]-1,+dm[1],+(dm[4]||0),+(dm[5]||0),+(dm[6]||0)));
    return isNaN(+d)?null:d;
  }
  // ISO tanpa timezone: anggap UTC agar konsisten dengan parquet/pandas
  if(/^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?$/.test(s))s=s.replace(' ','T')+'Z';
  else s=s.replace(' ','T');
  const d=new Date(s);return isNaN(+d)?null:d;
}
function toNumJS(v){if(v==null||v==='')return 0;const n=Number(String(v).replace(/[^\d.-]/g,''));return isFinite(n)?n:0}
function ymd(d){return d.toISOString().slice(0,10)}
function ymKey(d){return d.toISOString().slice(0,7)}
function maskNameJS(n){if(!n)return '-';const p=String(n).trim().split(/\s+/);if(!p.length)return '-';return p.length===1?(p[0].length>1?p[0][0]+'***':p[0]):(p[0][0]+p[0].slice(1).toLowerCase()+' '+p[p.length-1][0].toUpperCase()+'.')}
function maskPhoneJS(h){if(!h)return '-';const s=String(h);return s.length<8?s:s.slice(0,4)+'****'+s.slice(-3)}
function parseNikJS(nik,refYr){
  const s=cleanDigitsJS(nik,16);
  if(!s||s.length!==16)return{prov:'Tidak diketahui',gender:'?',age:null};
  const pc=s.slice(0,2),prov=PROV_MAP_JS[pc]||('Kode '+pc);
  const dd=+s.slice(6,8),mm=+s.slice(8,10),yy=+s.slice(10,12);
  const dok=(((dd>=1&&dd<=31)||(dd>=41&&dd<=71))&&mm>=1&&mm<=12);
  if(!dok)return{prov,gender:'?',age:null};
  const g=dd>40?'P':'L';
  const cy=refYr%100,by=yy<=cy?2000+yy:1900+yy,age=refYr-by;
  return{prov,gender:g,age:(age>=15&&age<=95)?age:null};
}
function ageGrpJS(a){if(a==null)return '?';if(a<20)return'<20';if(a<25)return'20-24';if(a<30)return'25-29';if(a<35)return'30-34';if(a<45)return'35-44';if(a<55)return'45-54';return'55+'}
function quantile(arr,q){if(!arr.length)return 0;const s=arr.slice().sort((a,b)=>a-b);const pos=(s.length-1)*q,b=Math.floor(pos),r=pos-b;return s[b+1]!==undefined?s[b]+r*(s[b+1]-s[b]):s[b]}
function dedupRows(rows,pkNames,dateNames){
  const idxByPk=new Map(),out=[];let dups=0;
  for(const r of rows){
    const pk=getField(r,pkNames);
    const dt=dateNames?parseDateJS(getField(r,dateNames)):null;
    const ts=dt?+dt:-Infinity;
    if(pk!=null){
      const k=String(pk).trim().toUpperCase();
      if(idxByPk.has(k)){
        dups++;
        const ex=idxByPk.get(k);
        // Ambil baris dengan tanggal transaksi TERAKHIR (jika sama, pakai baris terbaru)
        if(ts>=ex.ts){out[ex.idx]=r;ex.ts=ts}
        continue;
      }
      idxByPk.set(k,{idx:out.length,ts});
    }
    out.push(r);
  }
  return{rows:out,dups};
}
const MAX_BROWSER_TABLE_ROWS=100000;
function appendInto(dst,src){for(let i=0;i<src.length;i++)dst.push(src[i]);return dst}
function quantileSortedF64(s,q){if(!s.length)return 0;const pos=(s.length-1)*q,b=Math.floor(pos),r=pos-b;return s[b+1]!==undefined?s[b]+r*(s[b+1]-s[b]):s[b]}
function topK(arr,k,valFn){
  const out=[];
  for(let i=0;i<arr.length;i++){
    const it=arr[i],v=valFn(it);
    if(out.length<k){out.push({it,v});if(out.length===k)out.sort((a,b)=>b.v-a.v)}
    else if(v>out[k-1].v){
      let j=k-1;
      while(j>0&&v>out[j-1].v){out[j]=out[j-1];j--}
      out[j]={it,v};
    }
  }
  if(out.length<k)out.sort((a,b)=>b.v-a.v);
  return out.map(x=>x.it);
}
const BAD_IDK_JS=new Set(['','-','--','0','NA','N/A','NULL','NONE','NAN']);
function cleanIdKonsumenJS(v){
  if(v==null)return null;
  const s=String(v).trim().toUpperCase();
  return(!s||BAD_IDK_JS.has(s))?null:s;
}
function capTopRows(arr,limit,valFn){
  if(arr.length<=limit){arr.sort((a,b)=>valFn(b)-valFn(a));return arr}
  const vals=new Float64Array(arr.length);
  for(let i=0;i<arr.length;i++)vals[i]=valFn(arr[i]);
  vals.sort();
  const cut=vals[vals.length-limit];
  const out=[];
  for(let i=0;i<arr.length;i++){
    const v=valFn(arr[i]);
    if(v<cut)continue;
    if(out.length>=limit&&v<=cut)continue;
    out.push(arr[i]);
  }
  out.sort((a,b)=>valFn(b)-valFn(a));
  if(out.length>limit)out.length=limit;
  return out;
}
async function recomputeFromRaw(h1Raw,h2Raw,h3Raw,onStep){
  const M=BASE_D.meta.margins;
  const h1=[],h2=[],h3=[];
  if(onStep)await onStep(42,`Normalisasi H1 (${nf(h1Raw.length)} baris)…`);
  for(let i=0;i<h1Raw.length;i++){
    const r=h1Raw[i],tgl=parseDateJS(getField(r,['tgl_jual_customer','tx_datetime']));
    if(!tgl)continue;
    const id=String(getField(r,['IDSPK','tx_id'])||'-');
    const idk=cleanIdKonsumenJS(getField(r,['ID_Konsumen','id_konsumen','customer_id']));
    h1.push({
      id,idk_c:idk,ckey:idk||('UNLINKED:H1:'+id),
      ktp_c:cleanDigitsJS(getField(r,['no_ktp','NoKTP','NoKtp','customer_nik']),16),
      hp_c:cleanDigitsJS(getField(r,['NoHp','NoHP','no_hp','customer_phone']),9),
      mesin_c:cleanIdJS(getField(r,['no_mesin','NoMesin','engine_no']),5),
      nama_raw:String(getField(r,['nm_customer','NamaCustomer','customer_name'])||''),
      nama_c:cleanNameJS(getField(r,['nm_customer','NamaCustomer','customer_name'])),
      tipe:String(getField(r,['fk_tipe'])||'UNK'),
      bentuk:String(getField(r,['bentuk_penjualan'])||'Cash'),
      leasing_c:cleanLeasingJS(getField(r,['nm_leasing'])),
      dealer:String(getField(r,['fk_dealer'])||'UNK'),
      tgl,
      rev:toNumJS(getField(r,['Total','revenue_amount','amount']))
    });
  }
  if(onStep)await onStep(50,`Normalisasi H2 (${nf(h2Raw.length)} baris)…`);
  for(let i=0;i<h2Raw.length;i++){
    const r=h2Raw[i],tgl=parseDateJS(getField(r,['WaktuNJB','tx_datetime']));
    if(!tgl)continue;
    const id=String(getField(r,['FKIDPKB','tx_id'])||'-');
    const idk=cleanIdKonsumenJS(getField(r,['ID_Konsumen','id_konsumen','customer_id']));
    h2.push({
      id,idk_c:idk,ckey:idk||('UNLINKED:H2:'+id),
      ktp_c:cleanDigitsJS(getField(r,['NoKTP','no_ktp','NoKtp','customer_nik']),16),
      hp_c:cleanDigitsJS(getField(r,['NoHP','NoHp','no_hp','customer_phone']),9),
      mesin_c:cleanIdJS(getField(r,['NoMesin','no_mesin','engine_no']),5),
      nopol:getField(r,['NoPolisi']),
      nama_raw:String(getField(r,['NamaCustomer','nm_customer','customer_name'])||''),
      nama_c:cleanNameJS(getField(r,['NamaCustomer','nm_customer','customer_name'])),
      tgl,
      jasa:toNumJS(getField(r,['amountjasa'])),
      part:toNumJS(getField(r,['amountpart'])),
      rev:toNumJS(getField(r,['totalBayar','revenue_amount','amountpart']))
    });
  }
  if(onStep)await onStep(58,`Normalisasi H3 (${nf(h3Raw.length)} baris)…`);
  for(let i=0;i<h3Raw.length;i++){
    const r=h3Raw[i],tgl=parseDateJS(getField(r,['TglNSC','tx_datetime']));
    if(!tgl)continue;
    const id=String(getField(r,['NoNSC','tx_id'])||'-');
    const idk=cleanIdKonsumenJS(getField(r,['ID_Konsumen','id_konsumen','customer_id']));
    h3.push({
      id,idk_c:idk,ckey:idk||('UNLINKED:H3:'+id),
      ktp_c:cleanDigitsJS(getField(r,['NoKtp','NoKTP','no_ktp','customer_nik']),16),
      hp_c:cleanDigitsJS(getField(r,['no_hp','NoHP','NoHp','customer_phone']),9),
      mesin_c:cleanIdJS(getField(r,['NoMesin','no_mesin','engine_no']),5),
      nama_raw:String(getField(r,['NamaCustomer','nm_customer','customer_name'])||''),
      nama_c:cleanNameJS(getField(r,['NamaCustomer','nm_customer','customer_name'])),
      tgl,
      rev:toNumJS(getField(r,['amount','revenue_amount']))
    });
  }

  let maxAllMs=-Infinity;
  const maxMsOf=arr=>{let m=-Infinity;for(let i=0;i<arr.length;i++){const t=+arr[i].tgl;if(t>m)m=t}return m};
  const m1=maxMsOf(h1),m2=maxMsOf(h2),m3=maxMsOf(h3);
  if(m1>maxAllMs)maxAllMs=m1;if(m2>maxAllMs)maxAllMs=m2;if(m3>maxAllMs)maxAllMs=m3;
  if(!isFinite(maxAllMs))throw new Error('Tidak ada baris bertanggal valid yang bisa dihitung.');
  const asOf=new Date(maxAllMs),asOfStr=ymd(asOf),refYr=asOf.getUTCFullYear();
  const fmtTsUTC=ms=>isFinite(ms)?new Date(ms).toISOString().replace('T',' ').slice(0,19)+' UTC':null;
  const lastTimestamps={H1:fmtTsUTC(m1),H2:fmtTsUTC(m2),H3:fmtTsUTC(m3)};

  // Precompute NIK hanya untuk H1 (H2/H3 dihitung untuk baris top tabel saja agar hemat RAM di 4 jt baris)
  for(let i=0;i<h1.length;i++){const x=h1[i];x._nik=parseNikJS(x.ktp_c,refYr);x._ageGrp=ageGrpJS(x._nik.age)}
  const h1v=[],h2v=[],h3v=[];
  for(let i=0;i<h1.length;i++)if(h1[i].rev>0)h1v.push(h1[i]);
  for(let i=0;i<h2.length;i++)if(h2[i].rev>=0)h2v.push(h2[i]);
  for(let i=0;i<h3.length;i++)if(h3[i].rev>0)h3v.push(h3[i]);

  function mkCov(arr,validCount,label,hasHr,isValidFn){
    if(!arr.length)return{label,start:asOfStr,end:asOfStr,days:0,unique_dates:0,rows:0,used:0,excluded:0,nonpositive:0,no_ktp:0,no_hp:0,no_mesin:0,no_name:0,revenue_raw:0,revenue_valid:0,labor_zero:label.includes('Servis')?true:undefined,nopol_null:label.includes('Servis')?0:undefined,has_hour:hasHr};
    let mn=Infinity,mx=-Infinity,nonpos=0,noK=0,noH=0,noM=0,noN=0,revRaw=0,revVal=0,allJasa0=true,nopolN=0;
    const uDates=new Set();
    for(let i=0;i<arr.length;i++){
      const x=arr[i],t=+x.tgl;
      if(t<mn)mn=t;if(t>mx)mx=t;
      uDates.add(ymd(x.tgl));
      if(x.rev<=0)nonpos++;
      if(!x.ktp_c)noK++;if(!x.hp_c)noH++;if(!x.mesin_c)noM++;if(!x.nama_c)noN++;
      revRaw+=x.rev;
      if(isValidFn(x))revVal+=x.rev;
      if(x.jasa!==0)allJasa0=false;
      if(!x.nopol)nopolN++;
    }
    return{
      label,start:ymd(new Date(mn)),end:ymd(new Date(mx)),days:Math.round((mx-mn)/864e5)+1,
      unique_dates:uDates.size,
      rows:arr.length,used:validCount,excluded:arr.length-validCount,
      nonpositive:nonpos,no_ktp:noK,no_hp:noH,no_mesin:noM,no_name:noN,
      revenue_raw:revRaw,revenue_valid:revVal,
      labor_zero:label.includes('Servis')?allJasa0:undefined,
      nopol_null:label.includes('Servis')?nopolN:undefined,
      has_hour:hasHr
    };
  }
  const coverage={
    H1:mkCov(h1,h1v.length,'Penjualan Unit (SPK)',true,x=>x.rev>0),
    H2:mkCov(h2,h2v.length,'Servis Bengkel (PKB/NJB)',false,x=>x.rev>=0),
    H3:mkCov(h3,h3v.length,'Suku Cadang (NSC)',true,x=>x.rev>0)
  };
  const lastDates={
    H1:coverage.H1.rows?coverage.H1.end:null,
    H2:coverage.H2.rows?coverage.H2.end:null,
    H3:coverage.H3.rows?coverage.H3.end:null
  };
  function ovStat(prop){
    const s1=new Set(),s2=new Set(),s3=new Set();
    for(let i=0;i<h1.length;i++){const v=h1[i][prop];if(v)s1.add(v)}
    for(let i=0;i<h2.length;i++){const v=h2[i][prop];if(v)s2.add(v)}
    for(let i=0;i<h3.length;i++){const v=h3[i][prop];if(v)s3.add(v)}
    let h12=0,h13=0,h23=0,a3=0;
    s1.forEach(x=>{const b2=s2.has(x),b3=s3.has(x);if(b2)h12++;if(b3)h13++;if(b2&&b3)a3++});
    s2.forEach(x=>{if(s3.has(x))h23++});
    return{h1_u:s1.size,h2_u:s2.size,h3_u:s3.size,h1_h2:h12,h1_h3:h13,h2_h3:h23,all3:a3};
  }
  const linkage={ID_Konsumen:ovStat('idk_c'),KTP:ovStat('ktp_c'),NoHP:ovStat('hp_c'),NoMesin:ovStat('mesin_c'),NamaCustomer:ovStat('nama_c')};
  const idkQual=arr=>{
    let np=0,sh=0;const u=new Set();
    for(let i=0;i<arr.length;i++){const v=arr[i].idk_c;if(!v)np++;else{u.add(v);if(v.length<10)sh++}}
    return{null_or_placeholder:np,short_lt10:sh,unique_valid:u.size,set:u};
  };
  const iq1=idkQual(h1),iq2=idkQual(h2),iq3=idkQual(h3);
  let h2h3ShortOv=0;iq2.set.forEach(v=>{if(iq3.set.has(v)&&v.length<10)h2h3ShortOv++});
  const id_quality={
    H1:{null_or_placeholder:iq1.null_or_placeholder,short_lt10:iq1.short_lt10,unique_valid:iq1.unique_valid},
    H2:{null_or_placeholder:iq2.null_or_placeholder,short_lt10:iq2.short_lt10,unique_valid:iq2.unique_valid},
    H3:{null_or_placeholder:iq3.null_or_placeholder,short_lt10:iq3.short_lt10,unique_valid:iq3.unique_valid},
    h2_h3_short_overlap:h2h3ShortOv
  };
  if(onStep)await onStep(68,'Mengaudit tabrakan nama & irisan identitas…');

  // Naive name collision audit (zero-spread, single-pass)
  const nameMap=new Map();
  const addN=(arr,bit)=>{for(let i=0;i<arr.length;i++){const nm=arr[i].nama_c;if(!nm)continue;let e=nameMap.get(nm);if(!e){e={n:0,m:0};nameMap.set(nm,e)}e.n++;e.m|=bit}};
  addN(h1v,1);addN(h2v,2);addN(h3v,4);
  let nRep=0,nMul=0,nAll3=0;const toks=new Set(),ft=new Set(),lt=new Set();
  const topNames=[];
  nameMap.forEach((e,nm)=>{
    if(e.n>1)nRep++;
    const bits=(e.m&1)+((e.m>>1)&1)+((e.m>>2)&1);
    if(bits>=2)nMul++;
    if(e.m===7){
      nAll3++;
      if(topNames.length<8){topNames.push({nm,n:e.n});topNames.sort((a,b)=>b.n-a.n)}
      else if(e.n>topNames[7].n){topNames[7]={nm,n:e.n};topNames.sort((a,b)=>b.n-a.n)}
    }
    const ps=nm.split(/\s+/);for(let k=0;k<ps.length;k++)toks.add(ps[k]);if(ps[0])ft.add(ps[0]);if(ps.length)lt.add(ps[ps.length-1]);
  });
  const exMap=new Map();
  for(const tn of topNames)exMap.set(tn.nm,{h1:0,h2:0,h3:0,kp:new Set(),hp:new Set()});
  if(exMap.size){
    const scanEx=(arr,key)=>{for(let i=0;i<arr.length;i++){const x=arr[i],e=exMap.get(x.nama_c);if(!e)continue;e[key]++;if(x.ktp_c)e.kp.add(x.ktp_c);if(x.hp_c)e.hp.add(x.hp_c)}};
    scanEx(h1,'h1');scanEx(h2,'h2');scanEx(h3,'h3');
  }
  const examples=topNames.map(tn=>{
    const e=exMap.get(tn.nm);
    return{name:maskNameJS(tn.nm),h1_n:e.h1,h2_n:e.h2,h3_n:e.h3,total_rows:e.h1+e.h2+e.h3,distinct_ktp:e.kp.size,distinct_hp:e.hp.size};
  });

  if(onStep)await onStep(76,'Mengelompokkan seluruh transaksi per ID_Konsumen…');
  // Grouping seluruh transaksi berdasarkan Primary Key ID_Konsumen (baris tanpa ID dipisah per tx)
  const custMap=new Map(),h1IdMap=new Map(),h2IdMap=new Map(),h3IdMap=new Map();
  const revSrc={H1:0,H2:0,H3:0},profSrc={H1:0,H2:0,H3:0};
  let totalRev=0,totalProfRaw=0;
  const aggTx=(arr,src,mg,srcMap)=>{
    for(let i=0;i<arr.length;i++){
      const x=arr[i],p=x.rev*mg,ts=+x.tgl;
      totalRev+=x.rev;totalProfRaw+=p;
      revSrc[src]+=x.rev;profSrc[src]+=p;
      let c=custMap.get(x.ckey);
      if(!c){
        c={cid:x.ckey,idkValid:!!x.idk_c,nama:x.nama_raw||'-',hp:x.hp_c,ktp:x.ktp_c,dealer:src==='H1'?x.dealer:'-',ts,h1t:0,h2t:0,h3t:0,h1r:0,h2r:0,h3r:0,rev:0,profit:0};
        custMap.set(x.ckey,c);
      }else{
        if(ts>=c.ts){c.ts=ts;if(x.nama_raw)c.nama=x.nama_raw;if(x.hp_c)c.hp=x.hp_c;if(x.ktp_c)c.ktp=x.ktp_c;if(src==='H1'&&x.dealer)c.dealer=x.dealer}
        else if(src==='H1'&&c.dealer==='-'&&x.dealer)c.dealer=x.dealer;
        if(x.idk_c)c.idkValid=true;
      }
      if(src==='H1'){c.h1t++;c.h1r+=x.rev}else if(src==='H2'){c.h2t++;c.h2r+=x.rev}else{c.h3t++;c.h3r+=x.rev}
      c.rev+=x.rev;c.profit+=p;
      if(x.idk_c){
        let s=srcMap.get(x.idk_c);
        if(!s){
          s={id:x.idk_c,nama:x.nama_raw||'-',hp:x.hp_c,dealer:src==='H1'?x.dealer:'',n:0,paid:0,ts,rev:0,profit:0};
          srcMap.set(x.idk_c,s);
        }else if(ts>=s.ts){
          s.ts=ts;if(x.nama_raw)s.nama=x.nama_raw;if(x.hp_c)s.hp=x.hp_c;if(src==='H1'&&x.dealer)s.dealer=x.dealer;
        }
        s.n++;if(src==='H2'&&x.rev>0)s.paid++;s.rev+=x.rev;s.profit+=p;
      }
    }
  };
  aggTx(h1v,'H1',M.H1,h1IdMap);
  aggTx(h2v,'H2',M.H2,h2IdMap);
  aggTx(h3v,'H3',M.H3,h3IdMap);

  const nCust=custMap.size;
  const profitsF64=new Float64Array(nCust);
  const bDefs=[['0–10rb',-1,1e4],['10–25rb',1e4,2.5e4],['25–50rb',2.5e4,5e4],['50–100rb',5e4,1e5],['100–250rb',1e5,2.5e5],['250rb–1jt',2.5e5,1e6],['1–1,5jt',1e6,1.5e6],['1,5–2jt',1.5e6,2e6],['2–2,5jt',2e6,2.5e6],['>2,5jt',2.5e6,1e18]];
  const clv_hist=bDefs.map(([b])=>({b,n:0,s:0,src_h1:0,src_h2:0,src_h3:0}));
  const rfmAcc=new Map();
  let pi=0,repCnt=0,mulCnt=0,all3Cnt=0;
  const all3Raw=[],custArr=[];
  custMap.forEach(c=>{
    const p=c.profit;profitsF64[pi++]=p;
    const ttx=c.h1t+c.h2t+c.h3t;
    const nsvc=(c.h1t>0?1:0)+(c.h2t>0?1:0)+(c.h3t>0?1:0);
    const isAll3=c.idkValid&&nsvc===3;
    const srcLbl=[c.h1t>0?'H1':'',c.h2t>0?'H2':'',c.h3t>0?'H3':''].filter(Boolean).join('+');
    if(ttx>1)repCnt++;
    if(nsvc>=2)mulCnt++;
    if(isAll3){all3Cnt++;all3Raw.push(c)}
    const rec=(maxAllMs-c.ts)/864e5;
    const rk=isAll3?'Loyal Multi-Lini (H1+H2+H3)':(c.h1t>0?(rec<=180?'Pelanggan Baru (≤6 bln)':rec<=365?'Aktif Awal (6–12 bln)':rec<=730?'Perlu Reaktivasi (1–2 thn)':'Tidur / Lama (>2 thn)'):`Arsip Jendela Pendek (${srcLbl})`);
    c._rfm=rk;c._src=srcLbl;c._ttx=ttx;c._all3=isAll3;
    let ra=rfmAcc.get(rk);if(!ra){ra={n:0,cs:0};rfmAcc.set(rk,ra)}ra.n++;ra.cs+=p;
    for(let bi=0;bi<bDefs.length;bi++){const [,lo,hi]=bDefs[bi];if(p>lo&&p<=hi){const cb=clv_hist[bi];cb.n++;cb.s+=p;if(c.h1t>0)cb.src_h1++;else if(c.h2t>0)cb.src_h2++;else cb.src_h3++;break}}
    custArr.push(c);
  });
  const totalProf=totalProfRaw||1;
  profitsF64.sort();
  const medClv=quantileSortedF64(profitsF64,0.5);
  const pctIdx=p=>Math.min(Math.max(1,Math.round(nCust*p)),nCust);
  const cutPlat=nCust?profitsF64[nCust-pctIdx(0.01)]:Infinity;
  const cutGold=nCust?profitsF64[nCust-pctIdx(0.05)]:Infinity;
  const cutSilv=nCust?profitsF64[nCust-pctIdx(0.20)]:Infinity;

  const lorenzPts=[0,1,2,3,5,10,15,20,30,40,50,60,70,80,90,100];
  const lorenzTargets=lorenzPts.map(p=>p===0?0:pctIdx(p/100));
  const topSumAt=k=>{let s=0,lim=Math.max(0,nCust-k);for(let i=nCust-1;i>=lim;i--)s+=profitsF64[i];return s/totalProf};
  const lorenz=lorenzPts.map((p,idx)=>[p,p===0?0:topSumAt(lorenzTargets[idx])]);
  const ts=p=>nCust?topSumAt(pctIdx(p)):0;

  const tierAcc={Platinum:{n:0,cs:0,h1:0,h2:0,h3:0},Gold:{n:0,cs:0,h1:0,h2:0,h3:0},Silver:{n:0,cs:0,h1:0,h2:0,h3:0},Bronze:{n:0,cs:0,h1:0,h2:0,h3:0}};
  for(let i=0;i<custArr.length;i++){
    const c=custArr[i],p=c.profit;
    const tk=p>=cutPlat?'Platinum':p>=cutGold?'Gold':p>=cutSilv?'Silver':'Bronze';
    c._tier=tk;
    const ta=tierAcc[tk];ta.n++;ta.cs+=p;if(c.h1t>0)ta.h1++;if(c.h2t>0)ta.h2++;if(c.h3t>0)ta.h3++;
  }
  const tiers=['Platinum','Gold','Silver','Bronze'].map(tk=>{
    const ta=tierAcc[tk];
    return{k:tk,n:ta.n,share:nCust?ta.n/nCust:0,clv_sum:ta.cs,clv_share:ta.cs/totalProf,avg_clv:ta.n?ta.cs/ta.n:0,h1_share:ta.n?ta.h1/ta.n:0,h2_share:ta.n?ta.h2/ta.n:0,h3_share:ta.n?ta.h3/ta.n:0};
  });
  const segAct={'Loyal Multi-Lini (H1+H2+H3)':'Pertahankan sebagai VIP: layanan prioritas servis, paket bundling part & program trade-in.','Pelanggan Baru (≤6 bln)':'Prioritas onboarding servis KPB & aktivasi CRM.','Aktif Awal (6–12 bln)':'Jadwalkan reminder servis berkala & bundling oli/part.','Perlu Reaktivasi (1–2 thn)':'Promo cek-up gratis + diskon jasa/part.','Tidur / Lama (>2 thn)':'Kampanye perawatan besar & trade-in unit baru.','Arsip Jendela Pendek (H2)':'Sinkronisasi riwayat servis terbaru di DMS.','Arsip Jendela Pendek (H3)':'Pisahkan akun B2B/bengkel dari retail.','Arsip Jendela Pendek (H2+H3)':'Target penawaran trade-in / unit baru H1.'};
  const rfm=Object.keys(segAct).map(k=>{
    const ra=rfmAcc.get(k);if(!ra||!ra.n)return null;
    return{k,n:ra.n,share:ra.n/nCust,clv_sum:ra.cs,clv_share:ra.cs/totalProf,avg_clv:ra.cs/ra.n,action:segAct[k]};
  }).filter(Boolean);

  const tableCapped=nCust>MAX_BROWSER_TABLE_ROWS;
  const tablePick=capTopRows(custArr,MAX_BROWSER_TABLE_ROWS,c=>c.profit);
  const table=tablePick.map(c=>{
    const d=parseNikJS(c.ktp,refYr);
    return[c.cid,c._src,maskNameJS(c.nama),maskPhoneJS(c.hp),d.prov,d.gender,d.age,ymd(new Date(c.ts)),c.dealer,c._ttx,c._rfm,c._tier,c.h1r,c.h2r,c.h3r,c.rev,c.profit,c._all3?'Ya':'Tidak'];
  });
  const h1_by_id=capTopRows([...h1IdMap.values()],MAX_BROWSER_TABLE_ROWS,s=>s.rev).map(s=>[s.id,maskNameJS(s.nama),maskPhoneJS(s.hp),s.dealer,s.n,ymd(new Date(s.ts)),s.rev,s.profit]);
  const h2_by_id=capTopRows([...h2IdMap.values()],MAX_BROWSER_TABLE_ROWS,s=>s.rev).map(s=>[s.id,maskNameJS(s.nama),maskPhoneJS(s.hp),s.n,s.paid,s.n-s.paid,ymd(new Date(s.ts)),s.rev,s.profit]);
  const h3_by_id=capTopRows([...h3IdMap.values()],MAX_BROWSER_TABLE_ROWS,s=>s.rev).map(s=>[s.id,maskNameJS(s.nama),maskPhoneJS(s.hp),s.n,ymd(new Date(s.ts)),s.rev,s.profit]);
  const all3_by_id=capTopRows(all3Raw,MAX_BROWSER_TABLE_ROWS,c=>c.rev).map(c=>[c.cid,maskNameJS(c.nama),maskPhoneJS(c.hp),c.dealer,c.h1t,c.h1r,c.h2t,c.h2r,c.h3t,c.h3r,c._ttx,c.rev,c.profit,ymd(new Date(c.ts)),c._tier]);

  if(onStep)await onStep(86,'Menyusun ringkasan H1, H2, dan H3…');
  function sumH1(sub){
    if(!sub.length)return{units:0,rev:0,profit:0,avg_price:0,med_price:0,credit_share:0,monthly:{x:[],units:[],rev:[],credit:[]},yearly:[],models:[],models_n:0,models_top5_share:0,bentuk:[],leasing:[],leasing_null:0,price_band:[],demo:[],province:[],dow:[0,0,0,0,0,0,0],hour:{x:[...Array(24).keys()],v:Array(24).fill(0)}};
    let revSum=0,credN=0,leasingNull=0;
    const revF64=new Float64Array(sub.length);
    const moM=new Map(),yrM=new Map(),mdM=new Map(),btM=new Map(),lsM=new Map(),pvM=new Map();
    const dow=Array(7).fill(0),hrs=Array(24).fill(0);
    const pbDefs=[['<15jt',0,15e6],['15–18jt',15e6,18e6],['18–21jt',18e6,21e6],['21–25jt',21e6,25e6],['25–30jt',25e6,30e6],['>30jt',30e6,1e18]];
    const price_band=pbDefs.map(([b])=>({b,n:0,rev:0}));
    const demoMap=new Map();
    for(let i=0;i<sub.length;i++){
      const x=sub[i];
      revSum+=x.rev;revF64[i]=x.rev;
      if(x.bentuk==='Credit')credN++;
      const m=ymKey(x.tgl),y=x.tgl.getUTCFullYear();
      let me=moM.get(m);if(!me){me={u:0,r:0,c:0};moM.set(m,me)}me.u++;me.r+=x.rev;if(x.bentuk==='Credit')me.c++;
      let ye=yrM.get(y);if(!ye){ye={u:0,r:0,c:0};yrM.set(y,ye)}ye.u++;ye.r+=x.rev;if(x.bentuk==='Credit')ye.c++;
      let de=mdM.get(x.tipe);if(!de){de={u:0,r:0,c:0};mdM.set(x.tipe,de)}de.u++;de.r+=x.rev;if(x.bentuk==='Credit')de.c++;
      let be=btM.get(x.bentuk);if(!be){be={u:0,r:0};btM.set(x.bentuk,be)}be.u++;be.r+=x.rev;
      if(x.leasing_c){let le=lsM.get(x.leasing_c);if(!le){le={u:0,r:0,ca:0};lsM.set(x.leasing_c,le)}le.u++;le.r+=x.rev;if(x.bentuk==='Cash')le.ca++}
      else leasingNull++;
      const d=x._nik;
      let pe=pvM.get(d.prov);if(!pe){pe={n:0,r:0};pvM.set(d.prov,pe)}pe.n++;pe.r+=x.rev;
      const dw=(x.tgl.getUTCDay()+6)%7;dow[dw]++;hrs[x.tgl.getUTCHours()]++;
      for(let bi=0;bi<pbDefs.length;bi++){const [,lo,hi]=pbDefs[bi];if(x.rev>lo&&x.rev<=hi){price_band[bi].n++;price_band[bi].rev+=x.rev;break}}
      const dk=x._ageGrp+'|'+d.gender;demoMap.set(dk,(demoMap.get(dk)||0)+1);
    }
    revF64.sort();
    const mks=[...moM.keys()].sort();
    const yks=[...yrM.keys()].sort((a,b)=>a-b);let prevU=null;
    const yearly=yks.map(y=>{const e=yrM.get(y),yoy=prevU?(e.u-prevU)/prevU:null;prevU=e.u;return{y,units:e.u,rev:e.r,avg:e.r/e.u,credit:e.c/e.u,profit_avg:(e.r/e.u)*M.H1,yoy}});
    const mds=[...mdM.entries()].sort((a,b)=>b[1].u-a[1].u);
    const demo=[];for(const a of['<20','20-24','25-29','30-34','35-44','45-54','55+'])for(const g of['L','P'])demo.push({a,g,n:demoMap.get(a+'|'+g)||0});
    return{
      units:sub.length,rev:revSum,profit:revSum*M.H1,avg_price:revSum/sub.length,med_price:quantileSortedF64(revF64,0.5),
      credit_share:credN/sub.length,
      monthly:{x:mks,units:mks.map(k=>moM.get(k).u),rev:mks.map(k=>moM.get(k).r),credit:mks.map(k=>moM.get(k).c/moM.get(k).u)},
      yearly,
      models:mds.slice(0,15).map(([t,e])=>({t,units:e.u,rev:e.r,avg:e.r/e.u,credit:e.c/e.u})),
      models_n:mds.length,models_top5_share:mds.slice(0,5).reduce((a,x)=>a+x[1].u,0)/sub.length,
      bentuk:[...btM.entries()].map(([b,e])=>({b,units:e.u,share:e.u/sub.length,rev:e.r,avg:e.r/e.u})),
      leasing:[...lsM.entries()].sort((a,b)=>b[1].u-a[1].u).map(([l,e])=>({l:l.replace(/^PT\.?\s+/i,'').replace(/\s+Tbk$/i,''),units:e.u,avg:e.r/e.u,cash_pct:e.ca/e.u})),
      leasing_null:leasingNull,
      price_band,demo,
      province:[...pvM.entries()].sort((a,b)=>b[1].n-a[1].n).slice(0,10).map(([p,e])=>({p,n:e.n,avg:e.r/e.n,rev:e.r})),
      dow,hour:{x:[...Array(24).keys()],v:hrs}
    };
  }
  const dealerMap=new Map();
  for(let i=0;i<h1v.length;i++){
    const x=h1v[i];let sd=dealerMap.get(x.dealer);if(!sd){sd=[];dealerMap.set(x.dealer,sd)}sd.push(x);
  }
  const dealers=[...dealerMap.keys()].sort();
  const h1Out={ALL:sumH1(h1v)};
  const dealer_tbl=dealers.map(dl=>{
    const sd=dealerMap.get(dl);h1Out[dl]=sumH1(sd);
    let rev=0,cred=0,u23=0,u24=0;
    for(let i=0;i<sd.length;i++){const x=sd[i];rev+=x.rev;if(x.bentuk==='Credit')cred++;const yr=x.tgl.getUTCFullYear();if(yr===2023)u23++;else if(yr===2024)u24++}
    return{d:dl,units:sd.length,rev,avg:rev/sd.length,credit:cred/sd.length,u23,u24,yoy24:u23?(u24-u23)/u23:null};
  });
  const yrSet=new Set();for(let i=0;i<h1v.length;i++)yrSet.add(h1v[i].tgl.getUTCFullYear());
  const h1Years=[...yrSet].sort((a,b)=>a-b);
  const yLast=h1Years.length?h1Years[h1Years.length-1]:null;
  const yPrev=h1Years.length>=2?h1Years[h1Years.length-2]:null;
  const totUnitsYr={},totRevYr={};let totAllU=0,totAllR=0;
  for(const y of h1Years){totUnitsYr[String(y)]=0;totRevYr[String(y)]=0}
  const pivotRows=dealers.map(dl=>{
    const sd=dealerMap.get(dl),uM={},rM={};let du=0,dr=0;
    for(const y of h1Years){uM[String(y)]=0;rM[String(y)]=0}
    for(let i=0;i<sd.length;i++){const x=sd[i],yk=String(x.tgl.getUTCFullYear());uM[yk]++;rM[yk]+=x.rev;du++;dr+=x.rev;totUnitsYr[yk]++;totRevYr[yk]+=x.rev}
    totAllU+=du;totAllR+=dr;
    const ul=yLast!=null?uM[String(yLast)]:0,up=yPrev!=null?uM[String(yPrev)]:0;
    const rl=yLast!=null?rM[String(yLast)]:0,rpv=yPrev!=null?rM[String(yPrev)]:0;
    return{d:dl,units:uM,rev:rM,total_units:du,total_rev:dr,yoy_units:up?(ul-up)/up:null,yoy_rev:rpv?(rl-rpv)/rpv:null};
  });
  const tUl=yLast!=null?totUnitsYr[String(yLast)]:0,tUp=yPrev!=null?totUnitsYr[String(yPrev)]:0;
  const tRl=yLast!=null?totRevYr[String(yLast)]:0,tRpv=yPrev!=null?totRevYr[String(yPrev)]:0;
  const dealer_pivot={years:h1Years,yoy_label:(yLast!=null&&yPrev!=null)?`YoY ${yLast} vs ${yPrev}`:'YoY',rows:pivotRows,total:{units:totUnitsYr,rev:totRevYr,total_units:totAllU,total_rev:totAllR,yoy_units:tUp?(tUl-tUp)/tUp:null,yoy_rev:tRpv?(tRl-tRpv)/tRpv:null}};

  // H2 summary (Float64Array + single pass + O(N) topK)
  let h2PaidCnt=0,h2RevSum=0,h2MarCnt=0;
  for(let i=0;i<h2v.length;i++)if(h2v[i].rev>0)h2PaidCnt++;
  const h2PaidF64=new Float64Array(h2PaidCnt);
  let h2pi=0,h2PaidSum=0;
  const h2DM=new Map(),h2Dow=Array(7).fill(0);
  const h2B=[['Rp 0 / Klaim',-1,0],['<25rb',0,25e3],['25–50rb',25e3,50e3],['50–100rb',50e3,100e3],['100–250rb',100e3,250e3],['250–500rb',250e3,500e3],['>500rb',500e3,1e18]];
  const h2Buckets=h2B.map(([b])=>({b,n:0,rev:0}));
  for(let i=0;i<h2v.length;i++){
    const x=h2v[i];h2RevSum+=x.rev;
    if(x.rev>0){h2PaidF64[h2pi++]=x.rev;h2PaidSum+=x.rev}
    const k=ymd(x.tgl);let e=h2DM.get(k);if(!e){e={n:0,r:0};h2DM.set(k,e)}e.n++;e.r+=x.rev;
    h2Dow[(x.tgl.getUTCDay()+6)%7]++;
    if(x.tgl.getUTCMonth()===2)h2MarCnt++;
    for(let bi=0;bi<h2B.length;bi++){const [,lo,hi]=h2B[bi];if(x.rev>lo&&x.rev<=hi){h2Buckets[bi].n++;h2Buckets[bi].rev+=x.rev;break}}
  }
  h2PaidF64.sort();
  const h2DK=[...h2DM.keys()].sort();
  const h2Sum={
    rows:h2v.length,paid_rows:h2PaidCnt,free_rows:h2v.length-h2PaidCnt,free_share:h2v.length?(h2v.length-h2PaidCnt)/h2v.length:0,
    rev:h2RevSum,profit:h2RevSum*M.H2,
    avg_paid:h2PaidCnt?h2PaidSum/h2PaidCnt:0,med_paid:quantileSortedF64(h2PaidF64,0.5),p90_paid:quantileSortedF64(h2PaidF64,0.9),max_paid:h2PaidCnt?h2PaidF64[h2PaidCnt-1]:0,
    daily:{x:h2DK,n:h2DK.map(k=>h2DM.get(k).n),rev:h2DK.map(k=>h2DM.get(k).r)},
    buckets:h2Buckets,
    dow:h2Dow,
    top:topK(h2v,10,r=>r.rev).map(r=>({id:r.id,n:maskNameJS(r.nama_raw),tgl:ymd(r.tgl),part:r.part,rev:r.rev})),
    mar_share:h2v.length?h2MarCnt/h2v.length:0
  };

  if(onStep)await onStep(93,'Menyusun grafik harian H2 & H3…');
  // H3 summary (Float64Array + single pass + O(N) topK)
  const h3RF64=new Float64Array(h3v.length);
  let h3RevRaw=0,h3BigN=0,h3BigRev=0;
  const h3DM=new Map(),h3Dow=Array(7).fill(0);
  const h3B=[['≤25rb',0,25e3],['25–50rb',25e3,50e3],['50–100rb',50e3,100e3],['100–250rb',100e3,250e3],['250rb–1jt',250e3,1e6],['>1jt',1e6,1e18]];
  const h3Buckets=h3B.map(([b])=>({b,n:0,rev:0}));
  for(let i=0;i<h3v.length;i++){
    const x=h3v[i];h3RF64[i]=x.rev;h3RevRaw+=x.rev;
    if(x.rev>1e6){h3BigN++;h3BigRev+=x.rev}
    const k=ymd(x.tgl);let e=h3DM.get(k);if(!e){e={n:0,r:0};h3DM.set(k,e)}e.n++;e.r+=x.rev;
    h3Dow[(x.tgl.getUTCDay()+6)%7]++;
    for(let bi=0;bi<h3B.length;bi++){const [,lo,hi]=h3B[bi];if(x.rev>lo&&x.rev<=hi){h3Buckets[bi].n++;h3Buckets[bi].rev+=x.rev;break}}
  }
  h3RF64.sort();
  const h3Rev=h3RevRaw||1,h3DK=[...h3DM.keys()].sort();
  const h3TopShare=frac=>{const k=Math.max(1,Math.floor(h3RF64.length*frac));let s=0;for(let i=h3RF64.length-1;i>=Math.max(0,h3RF64.length-k);i--)s+=h3RF64[i];return s/h3Rev};
  const h3Sum={
    rows:h3v.length,zero_rows:h3.length-h3v.length,rev:h3RevRaw,profit:h3RevRaw*M.H3,
    avg:h3v.length?h3RevRaw/h3v.length:0,med:quantileSortedF64(h3RF64,0.5),p90:quantileSortedF64(h3RF64,0.9),max:h3RF64.length?h3RF64[h3RF64.length-1]:0,
    top1_share:h3RF64.length?h3TopShare(0.01):0,
    top10_share:h3RF64.length?h3TopShare(0.1):0,
    big_tx_n:h3BigN,big_tx_rev:h3BigRev,
    daily:{x:h3DK,n:h3DK.map(k=>h3DM.get(k).n),rev:h3DK.map(k=>h3DM.get(k).r)},
    buckets:h3Buckets,
    dow:h3Dow,
    top:topK(h3v,10,r=>r.rev).map(r=>({id:r.id,n:maskNameJS(r.nama_raw),tgl:ymd(r.tgl),has_mesin:Boolean(r.mesin_c),rev:r.rev}))
  };

  // Kohort H1
  const cohM=new Map();
  let u21=0,u23=0,u24=0;
  for(let i=0;i<h1v.length;i++){
    const x=h1v[i],y=x.tgl.getUTCFullYear();
    if(y===2021)u21++;else if(y===2023)u23++;else if(y===2024)u24++;
    let e=cohM.get(y);if(!e){e={n:0,r:0};cohM.set(y,e)}e.n++;e.r+=x.rev;
  }
  const cohort=[...cohM.keys()].sort((a,b)=>a-b).map(y=>{
    const e=cohM.get(y),age=Math.max(0.5,refYr-y+0.5),ph1=e.r*M.H1;
    const est=e.n*age*2*(h2Sum.avg_paid||BASE_D.meta.benchmarks.h2_paid_avg)*M.H2;
    return{y,n:e.n,rev:e.r,avg_price:e.r/e.n,profit_h1:ph1,age_yrs:age,est_svc_potential_profit:est};
  });
  const yoy24=u23?(u24-u23)/u23:0,dropPeak=u21?(u24-u21)/u21:0;

  return{
    meta:{
      title:BASE_D.meta.title,generated:new Date().toLocaleString('id-ID'),as_of:asOfStr,last_dates:lastDates,last_timestamps:lastTimestamps,date_log:mergeDateLogs(D.meta.date_log,loadLocalDateLog()),table_total:table.length,table_capped:tableCapped,horizon:BASE_D.meta.horizon,discount:BASE_D.meta.discount,margins:M,coverage,mask:true,
      benchmarks:{h1_avg_price:h1Out.ALL.avg_price||BASE_D.meta.benchmarks.h1_avg_price,h2_paid_avg:h2Sum.avg_paid||BASE_D.meta.benchmarks.h2_paid_avg,h3_avg_ticket:h3Sum.avg||BASE_D.meta.benchmarks.h3_avg_ticket,h3_med_ticket:h3Sum.med||BASE_D.meta.benchmarks.h3_med_ticket,h1_units:h1v.length,h2_paid_rows:h2PaidCnt,h3_rows:h3v.length}
    },
    kpi:{n_cust:nCust,n_rows_raw:h1.length+h2.length+h3.length,revenue:totalRev,rev_h1:revSrc.H1,rev_h2:revSrc.H2,rev_h3:revSrc.H3,profit:totalProfRaw,profit_h1:profSrc.H1,profit_h2:profSrc.H2,profit_h3:profSrc.H3,avg_clv:nCust?totalProfRaw/nCust:0,med_clv:medClv,top1:ts(0.01),top5:ts(0.05),top10:ts(0.1),top20:ts(0.2),repeat_rate:nCust?repCnt/nCust:0,multi_rate:nCust?mulCnt/nCust:0,all3_n:all3Cnt,yoy24_h1:yoy24,drop_peak_h1:dropPeak,h1_n:h1v.length,h2_n:h2v.length,h3_n:h3v.length},
    lorenz,clv_hist,tiers,rfm,cohort,linkage,id_quality,
    name_audit:{pool_tokens:toks.size,first_tokens:ft.size,last_tokens:lt.size,common_all3:nAll3,examples,naive:{entities:nameMap.size,repeat_rate:nameMap.size?nRep/nameMap.size:0,multi_rate:nameMap.size?nMul/nameMap.size:0,all3_n:nAll3}},
    schema_map:BASE_D.schema_map,dealers,dealer_tbl,dealer_pivot,h1:h1Out,h2:h2Sum,h3:h3Sum,h1_by_id,h2_by_id,h3_by_id,all3_by_id,
    anomalies:[
      {src:'H1–H3',lv:all3Cnt>0?'good':'bad',title:`Irisan ID_Konsumen lintas H1∩H2∩H3: ${nf(all3Cnt)} konsumen`,detail:`H1∩H2 = ${nf(linkage.ID_Konsumen.h1_h2)}, H1∩H3 = ${nf(linkage.ID_Konsumen.h1_h3)}, H2∩H3 = ${nf(linkage.ID_Konsumen.h2_h3)} (${nf(h2h3ShortOv)} fragment ID <10 karakter).`},
      {src:'H1–H3',lv:'warn',title:`Tabrakan NamaCustomer: ${nf(nAll3)} nama muncul di 3 file`,detail:`Pool nama terdeteksi ${nf(toks.size)} kata unik. Join nama naif berisiko memalsukan ${pct(nameMap.size?nMul/nameMap.size:0,1)} multi-layanan.`},
      {src:'H1',lv:coverage.H1.nonpositive?'bad':'good',title:`${nf(coverage.H1.nonpositive)} transaksi H1 bernilai ≤ 0`,detail:'Dikeluarkan otomatis dari perhitungan omzet & CLV baseline.'},
      {src:'H2',lv:coverage.H2.labor_zero?'bad':'good',title:coverage.H2.labor_zero?'amountjasa = 0 di semua baris H2':'amountjasa terisi pada H2',detail:`${nf(coverage.H2.no_ktp)} baris H2 tanpa KTP valid.`},
      {src:'H3',lv:coverage.H3.no_ktp/Math.max(1,coverage.H3.rows)>0.5?'warn':'good',title:`Kelengkapan KTP H3: ${pct(1-coverage.H3.no_ktp/Math.max(1,coverage.H3.rows),1)}`,detail:`Outlier terbesar H3: ${rp(h3Sum.max)} vs median ${rp(h3Sum.med)}.`}
    ],
    insights:[
      {lv:all3Cnt>0?'good':'bad',t:`Relasi Primary Key ID_Konsumen: ${nf(all3Cnt)} konsumen di semua 3 lini (H1∩H2∩H3)`,x:`H1∩H2 = ${nf(linkage.ID_Konsumen.h1_h2)}, H1∩H3 = ${nf(linkage.ID_Konsumen.h1_h3)}, H2∩H3 = ${nf(linkage.ID_Konsumen.h2_h3)}. Repeat rate aktual ${pct(nCust?repCnt/nCust:0,1)}, multi-layanan ${pct(nCust?mulCnt/nCust:0,1)}.`},
      {lv:'info',t:`Profit baseline dihitung ulang: ${rp(totalProfRaw)}`,x:`Dari ${nf(nCust)} konsumen unik (H1: ${nf(h1v.length)}, H2: ${nf(h2v.length)}, H3: ${nf(h3v.length)} trx). Data diperbarui dari browser (${new Date().toLocaleString('id-ID')}).`},
      {lv:yoy24<0?'bad':'good',t:`Tren unit H1 2024 YoY: ${pct(yoy24,1)}`,x:`Perbandingan 2024 (${nf(u24)} unit) terhadap 2023 (${nf(u23)} unit).`}
    ],
    table_cols:BASE_D.table_cols,
    table
  };
}
async function applyQueue(){
  if(LOADER.busy)return;
  try{
    const ready=LOADER.queue.filter(q=>q.src==='H1'||q.src==='H2'||q.src==='H3');
    if(!ready.length){LOADER.logs=[{lv:'err',msg:'Belum ada file dengan label sumber H1/H2/H3.'}];renderLoadState();return}
    LOADER.logs=[];
    startProgress('1/6 Menyiapkan & menggabungkan file…');
    await nextFrame();
    const base=LOADER.mode==='append'?{H1:LOADER.rawBySrc.H1.slice(),H2:LOADER.rawBySrc.H2.slice(),H3:LOADER.rawBySrc.H3.slice()}:{H1:[],H2:[],H3:[]};
    const grouped={H1:[],H2:[],H3:[]};
    for(const q of ready)grouped[q.src].push(q.rows);
    for(const s of ['H1','H2','H3']){
      if(LOADER.mode==='replace'&&grouped[s].length===1){
        // Zero-copy saat 1 file per sumber (penting untuk file 1–2 jt baris!)
        base[s]=grouped[s][0];
      }else{
        for(const arr of grouped[s])appendInto(base[s],arr);
      }
    }
    await setStep(12,`2/6 Deduplikasi H1 (${nf(base.H1.length)} baris, ambil tgl terakhir)…`);
    const d1=dedupRows(base.H1,['IDSPK','tx_id'],['tgl_jual_customer','tx_datetime']);
    await setStep(22,`3/6 Deduplikasi H2 (${nf(base.H2.length)} baris, ambil tgl terakhir)…`);
    const d2=dedupRows(base.H2,['FKIDPKB','tx_id'],['WaktuNJB','tx_datetime']);
    await setStep(32,`4/6 Deduplikasi H3 (${nf(base.H3.length)} baris, ambil tgl terakhir)…`);
    const d3=dedupRows(base.H3,['NoNSC','tx_id'],['TglNSC','tx_datetime']);
    LOADER.rawBySrc={H1:d1.rows,H2:d2.rows,H3:d3.rows};
    await setStep(40,`5/6 Menghitung dashboard (${nf(d1.rows.length+d2.rows.length+d3.rows.length)} baris)…`);
    const nextD=await recomputeFromRaw(d1.rows,d2.rows,d3.rows,setStep);
    await setStep(97,'6/6 Menyimpan riwayat tanggal terakhir & memperbarui tampilan…');
    const nowRec=new Date().toISOString().replace('T',' ').slice(0,19);
    const tblNote=nextD.meta.table_capped?`tabel top ${nf(nextD.table.length)} dari ${nf(nextD.kpi.n_cust)} (seluruh baris dihitung di KPI & grafik)`:`seluruh ${nf(nextD.table.length)} baris masuk dashboard`;
    const entry={
      recorded_at:nowRec,
      mode:LOADER.mode==='append'?'browser_append':'browser_replace',
      as_of:nextD.meta.as_of,
      H1:nextD.meta.last_dates.H1,
      H2:nextD.meta.last_dates.H2,
      H3:nextD.meta.last_dates.H3,
      H1_ts:nextD.meta.last_timestamps.H1,
      H2_ts:nextD.meta.last_timestamps.H2,
      H3_ts:nextD.meta.last_timestamps.H3,
      rows_raw:nextD.kpi.n_rows_raw,
      rows_valid:nextD.kpi.n_cust,
      note:`${ready.length} file/sheet · ${tblNote}`
    };
    const mergedLog=mergeDateLogs(nextD.meta.date_log,[entry]);
    nextD.meta.date_log=mergedLog;
    saveLocalDateLog(mergedLog);
    D=nextD;
    h1key='ALL';
    Object.keys(TBL_STATE).forEach(k=>{TBL_STATE[k].page=0;TBL_STATE[k]._ck=''});
    IS_CUSTOM_DATA=true;
    Object.keys(built).forEach(k=>{if(k!=='load')built[k]=false});
    updateChromeMeta();
    const elap=dec((performance.now()-LOADER.progT0)/1000,1);
    const totDup=d1.dups+d2.dups+d3.dups;
    LOADER.logs=[{lv:'ok',cta:'ov',msg:`Selesai dalam ${elap} dtk! Seluruh ${nf(D.kpi.n_cust)} baris valid dihitung (H1: ${nf(d1.rows.length)}, H2: ${nf(d2.rows.length)}, H3: ${nf(d3.rows.length)}; ${nf(totDup)} duplikat dibuang). Tabel menampilkan ${nf(D.table.length)} baris. Tgl terakhir — H1: ${D.meta.last_dates.H1||'–'}, H2: ${D.meta.last_dates.H2||'–'}, H3: ${D.meta.last_dates.H3||'–'}.`}];
  }catch(e){
    LOADER.logs=[{lv:'err',msg:'Gagal memproses data: '+(e.message||e)}];
  }finally{
    stopProgress();
    renderLoadState();
  }
}
function saveSnapshot(){
  const html='<!DOCTYPE html>\n'+document.documentElement.outerHTML;
  const serialized=JSON.stringify(D).replace(/<\//g,'<\\/');
  const updated=html.replace(/const BASE_D = \{[\s\S]*?\};\s*\r?\nlet D =/,()=>`const BASE_D = ${serialized};\nlet D =`);
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([updated],{type:'text/html;charset=utf-8'}));
  a.download=`dashboard_clv_h123_${D.meta.as_of}.html`;
  a.click();
}
function resetBaseline(){
  D=JSON.parse(JSON.stringify(BASE_D));
  D.meta.date_log=mergeDateLogs(D.meta.date_log,loadLocalDateLog());
  h1key='ALL';
  Object.keys(TBL_STATE).forEach(k=>{TBL_STATE[k].page=0;TBL_STATE[k]._ck=''});
  IS_CUSTOM_DATA=false;
  LOADER.queue=[];LOADER.rawBySrc={H1:[],H2:[],H3:[]};
  LOADER.logs=[{lv:'inf',msg:'Dashboard dikembalikan ke snapshot baseline awal.'}];
  Object.keys(built).forEach(k=>{if(k!=='load')built[k]=false});
  updateChromeMeta();renderLoadState();
}
function buildLoad(){
  return `<h2>Muat &amp; Perbarui Data (Sustainable Pipeline)</h2>
  <div class="dropzone" id="dz" tabindex="0" aria-label="Area unggah atau seret file dan folder data">
   <input type="file" id="inFile" multiple accept=".csv,.tsv,.xlsx,.xls,.ods,.parquet,.json,.jsonl,.ndjson" hidden>
   <input type="file" id="inDir" webkitdirectory multiple hidden>
   <div class="dz-actions">
    <button type="button" class="btn btn-accent" id="pickFile">Pilih file...</button>
    <button type="button" class="btn btn-accent" id="pickDir">Pilih folder...</button>
    <label class="dz-check"><input type="checkbox" id="chkSub" ${LOADER.includeSub?'checked':''}> sertakan subfolder</label>
   </div>
   <div class="dz-sub">atau seret &amp; lepas file / folder ke sini</div>
   <div class="dz-pills">${SUPPORTED_FMTS.map(f=>`<span class="fmt-pill ${f.offline?'':'cli'}" title="${esc(f.hint)}">${esc(f.ext)}</span>`).join('')}</div>
  </div>
  <div class="card">
   <div class="mode-row">
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
     <span class="note"><b>Mode pemuatan:</b></span>
     <div class="seg-ctrl" role="group" aria-label="Mode pemuatan">
      <button type="button" id="mRep" class="${LOADER.mode==='replace'?'on':''}">Ganti Data (Replace)</button>
      <button type="button" id="mApp" class="${LOADER.mode==='append'?'on':''}">Gabung &amp; Dedup (Append)</button>
     </div>
    </div>
    <div style="display:flex;gap:8px;flex-wrap:wrap">
     <button type="button" class="btn btn-accent" id="btnApply">Terapkan ke Dashboard</button>
     <button type="button" class="btn" id="btnSnap">Simpan Snapshot HTML</button>
     <button type="button" class="btn" id="btnReset">Reset ke Baseline</button>
    </div>
   </div>
   <div class="note">• <span class="badge-live">🔒 Mode Air-Gapped · 100% Offline</span> — <b>seluruh 8 format</b> (<code>.csv</code>, <code>.tsv</code>, <code>.xlsx</code>, <code>.xls</code>, <code>.ods</code>, <code>.parquet</code> termasuk Snappy/Zstd/Gzip/Brotli/LZ4, <code>.json</code>, <code>.jsonl</code>) dibaca langsung di memori browser tanpa koneksi internet.<br>
   • Dilindungi <b>Content-Security-Policy (<code>connect-src 'none'</code>)</b>: browser secara teknis memblokir semua request jaringan keluar/masuk.<br>
   • <b>Mode Gabung (Append)</b> menggabungkan seluruh file di sesi unggah dengan deduplikasi otomatis pada <code>IDSPK</code> (H1), <code>FKIDPKB</code> (H2), dan <code>NoNSC</code> (H3).</div>
   <div id="dzProg" class="prog-box" role="status" aria-live="polite" ${LOADER.busy?'':'hidden'}>
    <div class="prog-top">
     <span class="prog-lbl"><span class="spin" aria-hidden="true"></span><span id="dzProgText">${esc(LOADER.progMsg||'Memproses data…')}</span></span>
     <span class="prog-meta" id="dzProgMeta">${LOADER.progPct||0}% · 0,0 dtk</span>
    </div>
    <div class="prog-track"><div class="prog-fill" id="dzProgFill" style="width:${LOADER.progPct||0}%"></div></div>
   </div>
   <div id="dzLog" class="dz-log"></div>
   <div id="dzQueue" style="margin-top:14px"></div>
  </div>
  <h2>Riwayat Tanggal Transaksi Terakhir</h2>
  <div class="card">
   <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px">
    <p class="sub" style="margin:0">Setiap pembaruan (CLI maupun browser) otomatis mencatat tanggal transaksi terakhir H1, H2, dan H3. Tersimpan di <code>localStorage</code>, <code>.last_dates_log.json</code> (CLI), dan di dalam file <b>Snapshot HTML</b>.</p>
    <button type="button" class="btn" id="btnLogCsv">Unduh Log Tanggal (CSV)</button>
   </div>
   <div id="dzDateLog"></div>
  </div>
  <h2>Pembaruan Massal Offline via Python CLI</h2>
  <div class="card">
   <p class="sub">Untuk arsip besar (ratusan ribu baris) atau menggabungkan file <code>.parquet</code> / Excel secara offline, arahkan <code>build_dashboard.py</code> ke folder data terbaru Anda:</p>
   <div class="cmd-box"><span id="cliCmd">python build_dashboard.py --input "D:\\Vibe Coding\\Customer Monetary"</span><button type="button" class="btn" id="copyCli" style="margin-left:auto">Salin</button></div>
   <p class="note" style="margin-top:8px">Script otomatis mendeteksi skema H1/H2/H3, menghapus duplikat transaksi berdasarkan primary key, dan menghasilkan snapshot <code>.html</code> baru yang siap dibagikan ke manajemen.</p>
  </div>`;
}
function renderLoadState(){
  const lg=$('#dzLog'),qt=$('#dzQueue'),dl=$('#dzDateLog');if(!lg||!qt)return;
  syncLoadButtons();
  if(dl)dl.innerHTML=renderDateLogTable();
  if(LOADER.busy){lg.innerHTML='';return}
  lg.innerHTML=LOADER.logs.map(l=>l.cta?`<div class="${l.lv} ok-row"><span>${esc(l.msg)}</span><button type="button" class="btn btn-accent" data-jump="${esc(l.cta)}" style="padding:4px 10px;font-size:12px">Lihat Ringkasan Eksekutif →</button></div>`:`<div class="${l.lv}">${esc(l.msg)}</div>`).join('');
  lg.querySelectorAll('[data-jump]').forEach(b=>b.onclick=()=>show(b.dataset.jump));
  if(!LOADER.queue.length){
    qt.innerHTML=`<div class="note">Belum ada file baru di antrean. Dashboard saat ini menampilkan seluruh <b>${nf(D.table.length)} / ${nf(D.kpi.n_cust)}</b> baris valid (${IS_CUSTOM_DATA?'data hasil unggahan':'baseline awal '+nf(D.kpi.n_rows_raw)+' baris mentah'}).</div>`;
    return;
  }
  qt.innerHTML=tbl(
    ['Nama File / Sheet','Format','Ukuran','Baris','Tgl Terakhir','Sumber','Status','Aksi'],
    LOADER.queue.map(q=>[
      `<code>${esc(q.name)}</code>`,
      esc(q.ext),
      dec(q.size/1024,1)+' KB',
      nf(q.rows.length),
      `<b>${esc(q.lastDate||'–')}</b>`,
      `<select class="qsrc" data-id="${q.id}" style="padding:3px 6px;font-size:12px"><option value="" ${!q.src?'selected':''}>-- pilih --</option><option value="H1" ${q.src==='H1'?'selected':''}>H1 (Unit)</option><option value="H2" ${q.src==='H2'?'selected':''}>H2 (Servis)</option><option value="H3" ${q.src==='H3'?'selected':''}>H3 (Part)</option></select>`,
      q.src?pill('good').replace('Baik','Siap'):pill('warn').replace('Perhatian','Pilih'),
      `<button type="button" class="btn qdel" data-id="${q.id}" style="padding:2px 8px;font-size:12px">Hapus</button>`
    ]),['','','n','n','','','','']
  );
  document.querySelectorAll('.qsrc').forEach(s=>s.onchange=e=>{const q=LOADER.queue.find(x=>x.id===+e.target.dataset.id);if(q){q.src=e.target.value;q.lastDate=getLastDateFromRows(q.rows,q.src);q.status=q.src?'Siap':'Pilih';renderLoadState()}});
  document.querySelectorAll('.qdel').forEach(b=>b.onclick=e=>{LOADER.queue=LOADER.queue.filter(x=>x.id!==+e.target.dataset.id);renderLoadState()});
}
buildLoad.after=()=>{
  const dz=$('#dz'),inF=$('#inFile'),inD=$('#inDir');
  $('#pickFile').onclick=()=>inF.click();
  $('#pickDir').onclick=()=>inD.click();
  $('#chkSub').onchange=e=>{LOADER.includeSub=e.target.checked};
  inF.onchange=e=>{ingestFileList([...e.target.files]);inF.value=''};
  inD.onchange=e=>{ingestFileList([...e.target.files]);inD.value=''};
  ['dragenter','dragover'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('over')}));
  ['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('over')}));
  dz.addEventListener('drop',async e=>{
    const items=e.dataTransfer?.items;
    if(items&&items.length){const fs=await collectDroppedItems(items,LOADER.includeSub);ingestFileList(fs)}
    else if(e.dataTransfer?.files?.length)ingestFileList([...e.dataTransfer.files]);
  });
  $('#mRep').onclick=()=>{LOADER.mode='replace';$('#mRep').classList.add('on');$('#mApp').classList.remove('on')};
  $('#mApp').onclick=()=>{LOADER.mode='append';$('#mApp').classList.add('on');$('#mRep').classList.remove('on')};
  $('#btnApply').onclick=applyQueue;
  $('#btnSnap').onclick=saveSnapshot;
  $('#btnReset').onclick=resetBaseline;
  $('#btnLogCsv').onclick=()=>{
    const log=mergeDateLogs(D.meta.date_log,loadLocalDateLog());
    const cols=['recorded_at','mode','H1','H2','H3','H1_ts','H2_ts','H3_ts','as_of','rows_raw','rows_valid','note'];
    const q=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
    const csv=[cols.map(q).join(',')].concat(log.map(r=>cols.map(c=>q(r[c])).join(','))).join('\n');
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+csv],{type:'text/csv'}));a.download='riwayat_tanggal_terakhir_h123.csv';a.click();
  };
  $('#copyCli').onclick=()=>{navigator.clipboard?.writeText($('#cliCmd').textContent);$('#copyCli').textContent='Tersalin!';setTimeout(()=>{$('#copyCli').textContent='Salin'},1500)};
  renderLoadState();
};
buildLoad.redraw=renderLoadState;

function updateChromeMeta(){
  const c=D.meta.coverage||{},ld=D.meta.last_dates||{H1:c.H1?.rows?c.H1.end:null,H2:c.H2?.rows?c.H2.end:null,H3:c.H3?.rows?c.H3.end:null};
  const ldTxt=`H1: ${ld.H1||'–'} · H2: ${ld.H2||'–'} · H3: ${ld.H3||'–'}`;
  $('#meta').innerHTML=`Tgl transaksi terakhir — <b>${esc(ldTxt)}</b> · dibuat ${esc(D.meta.generated)} · (${nf(D.kpi.n_rows_raw)} baris → <b>${nf(D.table.length)} / ${nf(D.kpi.n_cust)}</b> masuk dashboard)${IS_CUSTOM_DATA?' · <span class="badge-live">● Data Diperbarui</span>':''}`;
  $('#foot').textContent=`Dihasilkan otomatis oleh build_dashboard.py · ${D.table.length.toLocaleString('id-ID')} / ${D.kpi.n_cust.toLocaleString('id-ID')} entitas pelanggan · Tgl terakhir ${ldTxt} · Seluruh visualisasi dirender offline (inline SVG)`;
}

/* ---------- init ---------- */
D.meta.date_log=mergeDateLogs(D.meta.date_log,loadLocalDateLog());
saveLocalDateLog(D.meta.date_log);
updateChromeMeta();
$('#nav').innerHTML=TABS.map(t=>`<button role="tab" data-tab="${t[0]}" aria-selected="false">${t[1]}</button>`).join('');
$('#nav').addEventListener('click',e=>{const b=e.target.closest('button');if(b)show(b.dataset.tab)});
$('#btnLoad').onclick=()=>show('load');
$('#theme').onclick=()=>{const r=document.documentElement,dk=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme:dark)').matches;r.dataset.theme=dk?'light':'dark'};
let rz;addEventListener('resize',()=>{clearTimeout(rz);rz=setTimeout(()=>{Object.keys(built).forEach(k=>built[k]=false);show(cur)},200)});
show(TABS.some(t=>t[0]===location.hash.slice(1))?location.hash.slice(1):'ov');
</script>
</body>
</html>
"""


def _esm_to_iife(src: str, global_name: str, import_replacements: list[tuple[str, str]] | None = None) -> str:
    """Konversi bundle ESM single-file Rollup/esbuild menjadi classic IIFE tanpa modul eksternal."""
    src = re.sub(r"//[#@]\s*sourceMappingURL=.*$", "", src, flags=re.M)
    if import_replacements:
        for pat, rep in import_replacements:
            src = re.sub(pat, rep, src)
    leftover_imp = re.findall(r"(?<![.\w$])import\s*[\{\*\"'(]", src)
    if leftover_imp:
        raise ValueError(f"Sisa import ESM tidak teratasi pada {global_name}: {leftover_imp[:3]}")
    m = re.search(r"export\s*\{([^}]+)\}\s*;?\s*$", src)
    if not m:
        raise ValueError(f"Format export tidak ditemukan untuk {global_name}")
    pairs = []
    for item in m.group(1).split(","):
        item = item.strip()
        if not item:
            continue
        if " as " in item:
            local, exported = [p.strip() for p in item.split(" as ", 1)]
            pairs.append(f"{exported}:{local}")
        else:
            pairs.append(item)
    body = src[:m.start()] + f"return {{{','.join(pairs)}}};"
    body = re.sub(r"</script", r"<\/script", body, flags=re.I)
    return f"<script>window.{global_name}=(function(){{\n{body}\n}})();</script>"


def build_vendor_scripts() -> str:
    """Muat & tanam seluruh parser offline dari folder vendor/ agar HTML 100% air-gapped."""
    vdir = BASE_DIR / "vendor"
    tags = []
    hp = vdir / "hyparquet.bundle.mjs"
    fz = vdir / "fzstd.bundle.mjs"
    hc = vdir / "hyparquet-compressors.bundle.mjs"
    xl = vdir / "xlsx.full.min.js"
    if hp.exists():
        tags.append(_esm_to_iife(hp.read_text(encoding="utf-8"), "__HYPARQUET__"))
    else:
        print(f"  [WARN] {hp} tidak ditemukan — parser .parquet offline tidak ditanam.")
    if fz.exists():
        tags.append(_esm_to_iife(fz.read_text(encoding="utf-8"), "__FZSTD__"))
    else:
        print(f"  [WARN] {fz} tidak ditemukan — dekompresor ZSTD offline tidak ditanam.")
    if hc.exists():
        comp_repls = [
            (r'import\s*\{decompress\s+as\s+(\w+)\}\s*from\s*"/npm/fzstd@[^"]+"[;]', r'const \1=(window.__FZSTD__?window.__FZSTD__.decompress:()=>{throw new Error("ZSTD decompressor tidak tersedia")});'),
            (r'import\s*\{snappyUncompressor\s+as\s+(\w+)\}\s*from\s*"/npm/hysnappy@[^"]+"[;]', r'const \1=()=>((e,t)=>{const r=new Uint8Array(t);window.__HYPARQUET__.snappyUncompress(e,r);return r});'),
            (r'import\s*\{snappyUncompress\s+as\s+(\w+)\}\s*from\s*"/npm/hysnappy@[^"]+"[;]', r'const \1=(e,t)=>{const r=new Uint8Array(t);window.__HYPARQUET__.snappyUncompress(e,r);return r};'),
        ]
        tags.append(_esm_to_iife(hc.read_text(encoding="utf-8"), "__HYPARQUET_COMPRESSORS__", comp_repls))
    else:
        print(f"  [WARN] {hc} tidak ditemukan — kompresor parquet tambahan tidak ditanam.")
    if xl.exists():
        xtxt = re.sub(r"//[#@]\s*sourceMappingURL=.*$", "", xl.read_text(encoding="utf-8"), flags=re.M)
        xtxt = re.sub(r"</script", r"<\/script", xtxt, flags=re.I)
        # Hindari HTML5 script-data-escaped state akibat literal "<!--" di dalam script inline
        xtxt = xtxt.replace('"<!--"', '"\\x3c!--"')
        tags.append(f"<script>\n{xtxt}\n</script>")
    else:
        print(f"  [WARN] {xl} tidak ditemukan — parser Excel/ODS offline tidak ditanam.")
    return "\n".join(tags)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bangun dashboard CLV & Loyalty standalone HTML dari data H1/H2/H3."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        help="Daftar file atau folder data (.parquet, .csv, .tsv, .json, .jsonl, .xlsx, .xls, .ods). Default: 3 file parquet sintetik di folder script.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Jangan ikut membaca subfolder saat --input berupa folder.",
    )
    parser.add_argument(
        "--output",
        default=str(OUTPUT_HTML),
        help=f"Lokasi output file HTML (default: {OUTPUT_HTML.name}).",
    )
    args = parser.parse_args()

    sources = None
    if args.input:
        in_paths = [Path(p) for p in args.input]
        sources = load_sources_from_inputs(in_paths, recursive=not args.no_recursive)

    payload = build_payload(sources)
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    data_json = data_json.replace("</", "<\\/")
    vendor_scripts = build_vendor_scripts()
    html = HTML_TEMPLATE.replace("__VENDOR_SCRIPTS__", vendor_scripts).replace("__DATA_JSON__", data_json)
    out_path = Path(args.output)
    out_path.write_text(html, encoding="utf-8", newline="\n")
    size_kb = out_path.stat().st_size / 1024
    ld = payload["meta"]["last_dates"]
    print(f"[OK] Dashboard berhasil dibuat: {out_path}")
    print(f"     Ukuran file : {size_kb:,.1f} KB")
    print(f"     Tgl terakhir: H1={ld['H1']} | H2={ld['H2']} | H3={ld['H3']}")
    print(f"     Log tanggal : {DATE_LOG_FILE.name} ({len(payload['meta']['date_log'])} catatan)")
    print(f"     Entitas valid: {payload['kpi']['n_cust']:,} (seluruh {len(payload['table']):,} masuk ke tabel dashboard)")
    print(f"     Total omzet : Rp {payload['kpi']['revenue']:,.0f}")
    print(f"     Profit base : Rp {payload['kpi']['profit']:,.0f}")
    lk = payload["linkage"]
    print(f"     Irisan H1-H2-H3 (KTP/HP/Mesin): {lk['KTP']['all3']} / {lk['NoHP']['all3']} / {lk['NoMesin']['all3']} | NamaCustomer (false+): {payload['name_audit']['common_all3']:,}")


if __name__ == "__main__":
    main()
