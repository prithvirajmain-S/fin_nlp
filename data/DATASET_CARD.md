# Dataset card

## Provenance
- Source: U.S. SEC EDGAR (https://www.sec.gov/edgar), downloaded with `step1_download_sec.py`
  using the official JSON APIs (`data.sec.gov/submissions`, `data.sec.gov/api/xbrl/companyfacts`).
- Licence: U.S. government public records (public domain). No personal or confidential data
  beyond names of executives that the companies publish themselves.
- Download date: see file dates in `data/raw/`. Every document has its `source_url` in `data/manifest.csv`.

## Scope
- Companies: Tesla, NVIDIA, Apple. Filings dated from 2025-01-01.
- Documents downloaded: 36 ({'txt': 15, 'pdf': 15, 'html': 6}); indexed after duplicate removal:
  36 | chunks: 1673 | extracted claims: 1959

| company   |   annual_report |   press_release |   quarterly_report |
|:----------|----------------:|----------------:|-------------------:|
| AAPL      |               2 |               5 |                  5 |
| NVDA      |               2 |               5 |                  5 |
| TSLA      |               2 |               5 |                  5 |

- Formats: 10-K kept as original HTML; 10-Q converted to plain TXT; 8-K press releases
  (exhibit 99.1) converted to PDF. Conversion was done to test three loaders on real content.
- Ground truth: 479 XBRL facts (revenue, net income, gross profit, operating income,
  diluted EPS) in `data/ground_truth/`. They are NOT indexed, only used to build answers
  for evaluation.

## Preparation
HTML -> text with tables kept row by row; hidden inline-XBRL removed; exact and MinHash
near-duplicate check; chunks of 500 words with 50-word overlap
and a metadata header; metadata per chunk: company, document type, period end, fiscal
year/period, filing date, source URL, format.

## Limitations
- Only three large US companies -> results may not transfer to small firms or other countries.
- Press releases were converted to PDF by us (clean text PDFs, not scanned documents).
- Table parsing assumes the SEC column order (current period first).
- XBRL ground truth covers headline numbers only; questions are template-based.
- NVIDIA and Apple use non-calendar fiscal years -> quarter names are ambiguous.
