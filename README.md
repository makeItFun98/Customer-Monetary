# CLV & Loyalty Intelligence Dashboard (H1 / H2 / H3)

100% offline, air-gapped standalone HTML & Python builder for automotive **H1 (Unit Sales / SPK)**, **H2 (Workshop Service / PKB–NJB)**, and **H3 (Spare Parts / NSC)** Customer Lifetime Value (CLV) and loyalty analytics.

> **Privacy-First:** Runs completely locally in Python or inside your browser with strict Content-Security-Policy (`connect-src 'none'`). No consumer data is ever transmitted to external servers.

---

## Key Features

- **100% Offline / Air-Gapped Execution:** Embedded local parsers (`vendor/`) allow reading all 8 formats directly in browser memory without internet access or CDN dependencies.
- **Multi-Format Ingestion:** Supports `.csv`, `.tsv`, `.xlsx`, `.xls`, `.ods` (multi-sheet aware), `.parquet` (Snappy/Zstd/Gzip/Brotli/LZ4), `.json`, and `.jsonl` via drag-and-drop or CLI.
- **Latest-Date Deduplication & Tracking:** Deduplicates records by primary key (`IDSPK`, `FKIDPKB`, `NoNSC`), always keeping the **latest transaction date**, and records a persistent checkpoint log (`.last_dates_log.json` for CLI, `localStorage` for browser, and embedded in exported HTML snapshots).
- **Large-Dataset Friendly:** Zero-spread `Float64Array` aggregation, async stage-by-stage progress bar with spinner, and safe interactive table capping (`100,000` top rows by profit when total valid rows exceed 100k — all rows remain counted in KPIs and charts).
- **Strict Identity Linkage Audit:** Separates strong keys (`KTP`, `NoHP`, `NoMesin`) from naive name matching to prevent false-positive loyalty metrics.
- **Actionable CLV Modeling:** Historical baseline CLV alongside an interactive 36-month DCF retention simulator.

---

## Dashboard Tabs

1. **Ringkasan Eksekutif** — Last transaction dates per source, baseline profit/revenue, profit mix, Lorenz concentration curve, key strategic insights, CLV tiers, and quick ROI campaign simulator.
2. **CLV & Loyalitas** — Baseline CLV distribution, 36-month DCF retention simulator, recency/RFM segmentation playbook, and H1 purchase cohort after-sales potential.
3. **Relasi Data & Audit** — Source timeline coverage, exact-match key overlap matrix, naive name-collision audit, canonical schema mapping, and 0–180 day executive roadmap.
4. **Penjualan Unit (H1)** — Dealer filter, monthly volume/revenue/credit trends, YoY table, top 15 models, Cash vs Credit & normalized leasing breakdown, NIK-derived demographics, day/hour traffic, and dealer comparison.
5. **Servis & Part (H2/H3)** — Work order & spare part ticket distributions, Pareto concentration analysis, daily/weekly load patterns, top 10 transactions, and H1 → H2/H3 cross-sell scenario table.
6. **Daftar Pelanggan** — Searchable, filterable, sortable, paginated customer table (`25/50/100/250` per page) with masked PII and full filtered CSV export.
7. **Metodologi & Kualitas** — Data completeness audit, technical anomaly log, persistent last-transaction-date history, CLV formulas, and analytical limitations.
8. **Muat Data** — Air-gapped drag-and-drop file/folder loader (`Replace` / `Append & Dedup`), live progress bar, HTML snapshot export, baseline reset, date-log CSV export, and offline CLI command box.

---

## Quick Start

### Requirements (CLI Builder)
- Python 3.10+
- `pandas`, `pyarrow`, `numpy`
- Optional for Excel/ODS via CLI: `openpyxl` (`.xlsx`), `xlrd` (`.xls`), `odf` (`.ods`)

```bash
pip install pandas pyarrow numpy
```

### Build the Standalone Dashboard

Using default H1/H2/H3 parquet files in the project folder:

```bash
python build_dashboard.py
```

Using custom files or folders (recursive by default):

```bash
python build_dashboard.py --input "path/to/data_folder" --output dashboard_clv_h123.html
```

Skip subfolders when scanning a directory:

```bash
python build_dashboard.py --input "path/to/data_folder" --no-recursive
```

### Open & Update Offline
1. Open the generated `dashboard_clv_h123.html` in Chrome/Edge (no server or internet required).
2. Navigate to **Muat Data** to drag-and-drop new files/folders, pick `Replace` or `Append & Dedup`, then click **Terapkan ke Dashboard**.
3. Click **Simpan Snapshot HTML** to save a portable snapshot with the updated data and date log.

---

## Repository Structure

```text
.
├── build_dashboard.py    # Python data pipeline & standalone HTML generator
├── vendor/               # Embedded offline JS parsers (hyparquet, fzstd, SheetJS)
├── .gitignore            # Blocks consumer data, logs, and generated snapshots
└── README.md
```

---

## Security & Data Privacy

- **Strict CSP:** `default-src 'none'; connect-src 'none'; object-src 'none'; frame-src 'none'; form-action 'none';` blocks all outbound network requests.
- **PII Masking:** Names and phone numbers are masked in tables, exported CSVs, and HTML snapshots. Raw `no_ktp` and `no_mesin` remain in tab memory only while files are loaded.
- **No Data in Git:** `.gitignore` intentionally excludes all `.parquet`, `.csv`, `.tsv`, `.xlsx`, `.xls`, `.ods`, `.jsonl`, `.last_dates_log.json`, and generated `dashboard_*.html` files.
- **Best Practice:** For sensitive production data, open the dashboard in a clean/Incognito browser profile without third-party extensions that have `file://` access.
