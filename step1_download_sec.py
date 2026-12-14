"""
STEP 1 - Download 2025-2026 financial documents from SEC EDGAR (public domain).

For Tesla, NVIDIA and Apple it saves, in THREE formats:
  10-K  yearly report           -> .html   (original format)
  10-Q  quarterly report        -> .txt    (converted to plain text)
  8-K   earnings press release  -> .pdf    (converted to PDF)
Using three formats lets us show the loader handles HTML, TXT and PDF.

It also saves the XBRL "company facts" (official structured numbers) into
data/ground_truth/. These are NOT added to the search corpus; they are only
used to build the evaluation answers (independent ground truth).

Run:  python step1_download_sec.py
"""
import json
import re
import time

import pandas as pd
import requests

import config
from src.loaders import html_to_text, write_pdf

session = requests.Session()
session.headers.update({"User-Agent": config.USER_AGENT,
                        "Accept-Encoding": "gzip, deflate"})

REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax"]


def get(url):
    time.sleep(0.2)  # SEC allows max 10 requests/second
    r = session.get(url, timeout=60)
    r.raise_for_status()
    return r


def select_filings(subs):
    rec = subs["filings"]["recent"]
    df = pd.DataFrame({
        "form": rec["form"], "filing_date": rec["filingDate"],
        "report_date": rec["reportDate"], "accession": rec["accessionNumber"],
        "primary_doc": rec["primaryDocument"],
        "items": rec.get("items", [""] * len(rec["form"])),
    })
    df = df[df["form"].isin(config.MAX_PER_FORM) & (df["filing_date"] >= config.START_DATE)]
    # 8-K item 2.02 = "Results of Operations" (= earnings press release)
    df = df[(df["form"] != "8-K") | df["items"].str.contains("2.02", regex=False)]
    df = df.sort_values("filing_date", ascending=False)
    parts = [g.head(config.MAX_PER_FORM[f]) for f, g in df.groupby("form")]
    return pd.concat(parts) if parts else df


def find_exhibit_99(cik_int, acc_nodash, accession):
    """Find the press release (exhibit type EX-99.1) of an 8-K filing.
    The filing index page lists every document with its official type."""
    from bs4 import BeautifulSoup
    base = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/"
    try:
        soup = BeautifulSoup(get(base + f"{accession}-index.htm").text, "lxml")
        for tr in soup.find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            link = tr.find("a")
            if link and any(c.upper().startswith("EX-99") for c in cells):
                href = link["href"]
                if href.lower().endswith((".htm", ".html")):
                    return href.split("/")[-1]
    except requests.HTTPError:
        pass
    # fallback: guess from file names
    names = [i["name"] for i in get(base + "index.json").json()["directory"]["item"]]
    for n in names:
        if n.lower().endswith((".htm", ".html")) and re.search(r"ex[-_]?99|dex99|pr\.htm", n.lower()):
            return n
    return None


def facts_table(facts, ticker):
    """Flatten XBRL facts (key metrics only) into a table."""
    tags = REVENUE_TAGS + ["NetIncomeLoss", "GrossProfit",
                           "OperatingIncomeLoss", "EarningsPerShareDiluted"]
    rows = []
    gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        for unit, vals in gaap.get(tag, {}).get("units", {}).items():
            for v in vals:
                if v.get("end", "") < "2024-01-01" or "start" not in v:
                    continue
                rows.append({"company": ticker, "tag": tag, "unit": unit,
                             "value": v["val"], "start": v["start"], "end": v["end"],
                             "fy": v.get("fy"), "fp": v.get("fp"), "form": v.get("form"),
                             "filed": v.get("filed"), "accession": v.get("accn")})
    return pd.DataFrame(rows).drop_duplicates()


def accession_fiscal_map(facts):
    """accession -> (fiscal year, fiscal period) of that filing."""
    m = {}
    for ns in facts.get("facts", {}).values():
        for tag in ns.values():
            for vals in tag.get("units", {}).values():
                for v in vals:
                    if v.get("accn") and v.get("fy"):
                        m.setdefault(v["accn"], (v["fy"], v.get("fp")))
    return m


def quarter_ends(table):
    """All ~3-month period end dates found in the revenue facts."""
    t = table[table["tag"].isin(REVENUE_TAGS)].copy()
    days = (pd.to_datetime(t["end"]) - pd.to_datetime(t["start"])).dt.days
    return sorted(set(t.loc[days.between(80, 100), "end"]))


def download_company(ticker, cik, manifest):
    cik_int = int(cik)
    print(f"\n=== {ticker} ===")
    facts = get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json").json()
    table = facts_table(facts, ticker)
    table.to_csv(config.GROUND_TRUTH / f"{ticker}_facts.csv", index=False)
    fiscal = accession_fiscal_map(facts)
    q_ends = quarter_ends(table)
    print(f"  ground truth: {len(table)} XBRL facts")

    subs = get(f"https://data.sec.gov/submissions/CIK{cik}.json").json()
    folder = config.RAW / ticker
    folder.mkdir(parents=True, exist_ok=True)

    for _, f in select_filings(subs).iterrows():
        acc_nodash = f["accession"].replace("-", "")
        doc_name, form = f["primary_doc"], f["form"]
        fy, fp = fiscal.get(f["accession"], (None, None))
        period_end = f["report_date"]
        if form == "8-K":
            doc_name = find_exhibit_99(cik_int, acc_nodash, f["accession"])
            if not doc_name:
                print(f"  skip 8-K {f['accession']} (no exhibit 99)")
                continue
            # press release describes the latest quarter that ended before it
            earlier = [d for d in q_ends if d < f["filing_date"]]
            period_end = earlier[-1] if earlier else f["report_date"]
            fy, fp = None, None
        url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_nodash}/{doc_name}"
        html = get(url).text
        doc_type = {"10-K": "annual_report", "10-Q": "quarterly_report",
                    "8-K": "press_release"}[form]
        doc_id = f"{ticker}_{form}_{f['filing_date']}"

        if form == "10-K":
            path = folder / f"{doc_id}.html"
            path.write_text(html, encoding="utf-8")
        elif form == "10-Q":
            path = folder / f"{doc_id}.txt"
            path.write_text(html_to_text(html), encoding="utf-8")
        else:
            path = folder / f"{doc_id}.pdf"
            write_pdf(html_to_text(html), path)

        manifest.append({
            "doc_id": doc_id, "company": ticker, "doc_type": doc_type, "form": form,
            "filing_date": f["filing_date"], "period_end": period_end,
            "fiscal_year": fy, "fiscal_period": fp, "accession": f["accession"],
            "format": path.suffix[1:], "path": str(path.relative_to(config.ROOT)),
            "source_url": url, "license": "SEC EDGAR, US public domain",
        })
        print(f"  saved {path.name}")


def main():
    if "example.com" in config.USER_AGENT:
        print("WARNING: put your real email in config.USER_AGENT (SEC may block you).")
    manifest = []
    for ticker, cik in config.COMPANIES.items():
        try:
            download_company(ticker, cik, manifest)
        except requests.HTTPError as e:
            print(f"  ERROR {ticker}: {e}")
    pd.DataFrame(manifest).to_csv(config.DATA / "manifest.csv", index=False)
    print(f"\nDone: {len(manifest)} documents -> data/manifest.csv")


if __name__ == "__main__":
    main()
