#!/usr/bin/env python3

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import date, datetime
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class JournalSpec:
    short_name: str
    full_name: str
    issns: Tuple[str, ...]
    publisher: str


JOURNALS: List[JournalSpec] = [
    JournalSpec("IEEE RA-L", "IEEE Robotics and Automation Letters", ("2377-3766",), "IEEE"),
    JournalSpec("IEEE Sensors J.", "IEEE Sensors Journal", ("1530-437X", "1558-1748"), "IEEE"),
    JournalSpec("IEEE TIM", "IEEE Trans. Instrumentation and Measurement", ("0018-9456", "1557-9662"), "IEEE"),
    JournalSpec("IEEE Access", "IEEE Access", ("2169-3536",), "IEEE"),
    JournalSpec("MDPI Sensors", "Sensors (Basel)", ("1424-8220",), "MDPI"),
]

SLAM_TITLE_RE = re.compile(r"\bSLAM\b", re.IGNORECASE)
DYNAMIC_RGBD_RE = re.compile(
    r"\b(dynamic|rgb-?d|moving|non-static|semantic|instance|visual|indoor)\b",
    re.IGNORECASE,
)

MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def normalize_doi(raw: Optional[str]) -> str:
    if not raw:
        return ""
    s = raw.strip()
    for prefix in ("https://doi.org/", "http://doi.org/", "http://dx.doi.org/", "doi:"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
    return s.strip().lower()


def parse_flexible_date(text: Optional[str]) -> Optional[date]:
    """Parse ISO, DD Month YYYY, Month DD YYYY, and abbreviated IEEE month dates."""
    if not text:
        return None
    s = re.sub(r"\s+", " ", text.strip())

    # 1. ISO: YYYY-MM-DD (full date only; skip year-only or year-month)
    m = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None

    # 2. DD Mon(.) YYYY  (e.g. "23 September 2026" or "12 Jan. 2025")
    m = re.search(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\.?,?\s+(\d{4})\b", s)
    if m:
        mon = MONTH_MAP.get(m.group(2).lower())
        if mon:
            try:
                return date(int(m.group(3)), mon, int(m.group(1)))
            except ValueError:
                return None

    # 3. Mon(.) DD, YYYY (e.g. "January 12, 2025" or "Apr. 4, 2025")
    m = re.search(r"\b([A-Za-z]{3,9})\.?\s+(\d{1,2}),?\s+(\d{4})\b", s)
    if m:
        mon = MONTH_MAP.get(m.group(1).lower())
        if mon:
            try:
                return date(int(m.group(3)), mon, int(m.group(2)))
            except ValueError:
                return None

    return None


def parse_crossref_date_parts(obj: Any) -> Optional[date]:
    if not isinstance(obj, dict):
        return None
    parts = obj.get("date-parts")
    if not parts or not isinstance(parts, list) or not parts[0]:
        return None
    row = parts[0]
    if len(row) < 3 or any(x is None for x in row[:3]):
        return None
    try:
        return date(int(row[0]), int(row[1]), int(row[2]))
    except (TypeError, ValueError):
        return None


def http_get_text(
    url: str,
    user_agent: str,
    timeout: float = 20.0,
    retries: int = 3,
    backoff: float = 1.2,
) -> Optional[str]:
    headers = {"User-Agent": user_agent, "Accept": "application/json, text/xml, text/html;q=0.9, */*;q=0.5"}
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                charset = resp.headers.get_content_charset() or "utf-8"
                return resp.read().decode(charset, errors="replace")
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 418):
                return None
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            return None
        except Exception:
            if attempt + 1 < retries:
                time.sleep(backoff * (2 ** attempt))
                continue
            return None
    return None


def http_get_json(url: str, user_agent: str, timeout: float = 20.0) -> Optional[Dict[str, Any]]:
    raw = http_get_text(url, user_agent=user_agent, timeout=timeout)
    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def fetch_openalex_works(
    journal: JournalSpec,
    from_date: str,
    to_date: str,
    email: Optional[str],
    user_agent: str,
) -> List[Dict[str, Any]]:
    """Fetch all 2025-2026 journal articles matching SLAM in title via OpenAlex cursor pagination."""
    issn_expr = "|".join(journal.issns)
    flt = (
        f"primary_location.source.issn:{issn_expr},"
        f"title.search:SLAM,"
        f"from_publication_date:{from_date},"
        f"to_publication_date:{to_date},"
        f"type:article"
    )
    select_fields = "id,doi,title,publication_date,publication_year,cited_by_count,open_access,primary_location"
    cursor = "*"
    records: List[Dict[str, Any]] = []
    seen_keys = set()

    while cursor:
        params: Dict[str, str] = {
            "filter": flt,
            "select": select_fields,
            "per-page": "200",
            "cursor": cursor,
        }
        if email:
            params["mailto"] = email
        url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
        data = http_get_json(url, user_agent=user_agent)
        if not data:
            break

        results = data.get("results") or []
        for item in results:
            title = (item.get("title") or "").strip()
            if not title or not SLAM_TITLE_RE.search(title):
                continue
            doi = normalize_doi(item.get("doi"))
            dedup_key = doi or (item.get("id") or title.lower())
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)

            oa_info = item.get("open_access") or {}
            ploc = item.get("primary_location") or {}
            pdf_url = ploc.get("pdf_url") or oa_info.get("oa_url") or ""

            records.append({
                "journal": journal.short_name,
                "publisher": journal.publisher,
                "year": item.get("publication_year") or "",
                "pub_date": item.get("publication_date") or "",
                "doi": doi,
                "title": title,
                "is_dynamic_rgbd": 1 if DYNAMIC_RGBD_RE.search(title) else 0,
                "citations": int(item.get("cited_by_count") or 0),
                "oa_url": pdf_url,
                "received_date": "",
                "accepted_date": "",
                "published_online_cr": "",
                "review_days": None,
                "date_source": "none",
            })

        next_cursor = (data.get("meta") or {}).get("next_cursor")
        if not results or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
        time.sleep(0.12)

    # Sort newest first so sampling focuses on the most recent editorial speed
    records.sort(key=lambda r: (str(r["pub_date"]), r["doi"]), reverse=True)
    return records


def query_crossref_doi(doi: str, email: Optional[str], user_agent: str) -> Dict[str, Any]:
    """Query Crossref /works/{doi} for accepted/assertion/published-online dates."""
    if not doi:
        return {}
    encoded = urllib.parse.quote(doi, safe="")
    url = f"https://api.crossref.org/works/{encoded}"
    if email:
        url += "?" + urllib.parse.urlencode({"mailto": email})

    data = http_get_json(url, user_agent=user_agent)
    if not data or "message" not in data:
        return {}

    msg = data["message"]
    rec_dt: Optional[date] = None
    acc_dt: Optional[date] = parse_crossref_date_parts(msg.get("accepted"))
    pub_online: Optional[date] = (
        parse_crossref_date_parts(msg.get("published-online"))
        or parse_crossref_date_parts(msg.get("published"))
    )

    for assertion in msg.get("assertion") or []:
        if not isinstance(assertion, dict):
            continue
        name = f"{assertion.get('name', '')} {assertion.get('label', '')}".lower()
        val = str(assertion.get("value") or "")
        if "received" in name and rec_dt is None:
            rec_dt = parse_flexible_date(val)
        elif "accepted" in name and acc_dt is None:
            acc_dt = parse_flexible_date(val)

    return {
        "received": rec_dt,
        "accepted": acc_dt,
        "published_online": pub_online,
    }


def enrich_from_pubmed(
    records: List[Dict[str, Any]],
    email: Optional[str],
    user_agent: str,
) -> int:
    """Batch-query NCBI PubMed E-utilities API by DOI for exact received/accepted dates."""
    target_by_doi: Dict[str, Dict[str, Any]] = {
        r["doi"]: r
        for r in records
        if r["doi"] and (not r["received_date"] or not r["accepted_date"])
    }
    if not target_by_doi:
        return 0

    dois = list(target_by_doi.keys())
    updated = 0
    chunk_size = 20

    for i in range(0, len(dois), chunk_size):
        chunk = dois[i : i + chunk_size]
        term = " OR ".join(f'"{d}"[AID]' for d in chunk)
        esearch_params = {
            "db": "pubmed",
            "term": term,
            "retmax": str(len(chunk) * 2),
            "retmode": "json",
        }
        if email:
            esearch_params["email"] = email
        esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + urllib.parse.urlencode(
            esearch_params
        )
        res = http_get_json(esearch_url, user_agent=user_agent)
        pmids = ((res or {}).get("esearchresult") or {}).get("idlist") or []
        time.sleep(0.35)  # Respect NCBI 3 req/s rate limit without API key
        if not pmids:
            continue

        efetch_params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"}
        if email:
            efetch_params["email"] = email
        efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode(
            efetch_params
        )
        xml_text = http_get_text(efetch_url, user_agent=user_agent, timeout=25.0)
        time.sleep(0.35)
        if not xml_text:
            continue

        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            continue

        for art in root.findall(".//PubmedArticle"):
            art_doi = ""
            for aid in art.findall(".//ArticleIdList/ArticleId"):
                if (aid.attrib.get("IdType") or "").lower() == "doi" and aid.text:
                    art_doi = normalize_doi(aid.text)
                    break
            if art_doi not in target_by_doi:
                continue

            rec_dt: Optional[date] = None
            acc_dt: Optional[date] = None
            for pdate in art.findall(".//PubmedData/History/PubMedPubDate"):
                status = (pdate.attrib.get("PubStatus") or "").lower()
                y = pdate.findtext("Year")
                m = pdate.findtext("Month")
                d = pdate.findtext("Day")
                if not (y and m and d):
                    continue
                try:
                    parsed = date(int(y), int(m), int(d))
                except ValueError:
                    continue
                if status == "received":
                    rec_dt = parsed
                elif status == "accepted":
                    acc_dt = parsed

            if rec_dt and acc_dt:
                rec_row = target_by_doi[art_doi]
                _apply_dates(rec_row, rec_dt, acc_dt, "pubmed_xml")
                updated += 1

    return updated


def extract_dates_from_text(text: str) -> Tuple[Optional[date], Optional[date]]:
    """
    Extract Received and Accepted dates from MDPI HTML or IEEE first-page footnotes.
    Handles:
      - MDPI: "Received: 23 September 2026 ... Accepted: 26 October 2026"
      - IEEE Trans/Letters: "Manuscript received 12 January 2025; revised ...; accepted 28 May 2025"
      - IEEE Access: "Received 15 March 2025, accepted 13 April 2025, date of publication ..."
    """
    clean = re.sub(r"<[^>]+>", " ", text)
    clean = re.sub(r"\s+", " ", clean)

    date_pat = r"(?:\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4}|\d{4}-\d{1,2}-\d{1,2})"
    m_rec = re.search(
        rf"(?:Manuscript\s+received|Received)\s*:?\s*({date_pat})",
        clean,
        re.IGNORECASE,
    )
    m_acc = re.search(
        rf"(?:Accepted|Date\s+of\s+acceptance)\s*:?\s*({date_pat})",
        clean,
        re.IGNORECASE,
    )
    rec_dt = parse_flexible_date(m_rec.group(1)) if m_rec else None
    acc_dt = parse_flexible_date(m_acc.group(1)) if m_acc else None
    return rec_dt, acc_dt


def enrich_from_mdpi_html(records: List[Dict[str, Any]], user_agent: str) -> int:
    """Politely fetch public MDPI article HTML for Sensors DOIs still missing dates."""
    updated = 0
    for rec in records:
        if rec["publisher"] != "MDPI" or not rec["doi"]:
            continue
        if rec["received_date"] and rec["accepted_date"]:
            continue
        url = f"https://doi.org/{rec['doi']}"
        html = http_get_text(url, user_agent=user_agent, timeout=15.0, retries=2)
        time.sleep(0.4)
        if not html:
            continue
        rec_dt, acc_dt = extract_dates_from_text(html)
        if rec_dt and acc_dt:
            _apply_dates(rec, rec_dt, acc_dt, "mdpi_html")
            updated += 1
    return updated


def extract_pdf_first_page_text(pdf_path: Path) -> str:
    """Extract page 1 text via poppler pdftotext (preferred) or pypdf if installed."""
    if shutil.which("pdftotext"):
        try:
            out = subprocess.check_output(
                ["pdftotext", "-f", "1", "-l", "1", str(pdf_path), "-"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=15,
            )
            return out
        except Exception:
            pass
    try:
        import pypdf  # type: ignore
        reader = pypdf.PdfReader(str(pdf_path))
        if reader.pages:
            return reader.pages[0].extract_text() or ""
    except Exception:
        pass
    return ""


def enrich_from_local_pdfs(records: List[Dict[str, Any]], pdf_dir: Path) -> int:
    """
    Scan local PDFs (e.g. downloaded IEEE Access / RA-L / TIM / Sensors Journal PDFs),
    match by DOI printed on page 1 (or filename), and extract Received/Accepted footnote dates.
    """
    if not pdf_dir.exists():
        return 0

    by_doi = {r["doi"]: r for r in records if r["doi"]}
    doi_pat = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
    updated = 0

    for pdf in sorted(pdf_dir.glob("*.pdf")):
        txt = extract_pdf_first_page_text(pdf)
        if not txt:
            continue
        rec_dt, acc_dt = extract_dates_from_text(txt)
        if not (rec_dt and acc_dt):
            continue

        matched_row: Optional[Dict[str, Any]] = None
        for m in doi_pat.finditer(txt):
            cand = normalize_doi(m.group(0).rstrip(".,;)"))
            if cand in by_doi:
                matched_row = by_doi[cand]
                break
        if matched_row is None:
            # Fallback: match trailing IEEE article number in filename (e.g. 3574556.pdf)
            stem_digits = re.findall(r"\d{7,9}", pdf.stem)
            for digits in stem_digits:
                for doi_key, row in by_doi.items():
                    if doi_key.endswith(digits):
                        matched_row = row
                        break
                if matched_row:
                    break

        if matched_row is not None:
            _apply_dates(matched_row, rec_dt, acc_dt, "local_pdf")
            updated += 1

    return updated


def _apply_dates(rec: Dict[str, Any], rec_dt: Optional[date], acc_dt: Optional[date], source: str) -> None:
    if rec_dt:
        rec["received_date"] = rec_dt.isoformat()
    if acc_dt:
        rec["accepted_date"] = acc_dt.isoformat()
    if rec_dt and acc_dt:
        delta = (acc_dt - rec_dt).days
        if 0 <= delta <= 1500:
            rec["review_days"] = delta
            rec["date_source"] = source


def percentile(values: Sequence[int], p: float) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    idx = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def format_summary_md(
    all_records: List[Dict[str, Any]],
    from_date: str,
    to_date: str,
    max_crossref_per_journal: int,
) -> str:
    lines = [
        f"## First-Hand SLAM Journal Audit (`{from_date}` to `{to_date}`)",
        "",
        f"- Source: OpenAlex (`title.search:SLAM` + strict `\\bSLAM\\b`) & Crossref REST API (sampled up to `{max_crossref_per_journal}` newest DOIs/journal).",
        "- Note: IEEE journals and MDPI rarely deposit `Received` dates in Crossref JSON; use `--enrich-dates` (PubMed XML) / `--fetch-html` (MDPI) / `--pdf-dir` (IEEE page-1 footnotes) to maximize `Dated (n/N)` coverage.",
        "",
        "| Journal | Total SLAM (25-26) | Dynamic/RGB-D Subset | Dated Sample (n/N) | P50 Days (Rec->Acc) | P80 Days (Rec->Acc) | Min / Max Days |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for j in JOURNALS:
        rows = [r for r in all_records if r["journal"] == j.short_name]
        dyn_cnt = sum(int(r["is_dynamic_rgbd"]) for r in rows)
        sampled = min(len(rows), max_crossref_per_journal)
        days = [int(r["review_days"]) for r in rows if r["review_days"] is not None]

        p50 = percentile(days, 0.50)
        p80 = percentile(days, 0.80)
        p50_s = f"**{p50:.1f}**" if p50 is not None else "-"
        p80_s = f"**{p80:.1f}**" if p80 is not None else "-"
        mm_s = f"{min(days)} / {max(days)}" if days else "-"

        lines.append(
            f"| {j.short_name} | {len(rows)} | {dyn_cnt} | {len(days)} / {sampled} | {p50_s} | {p80_s} | {mm_s} |"
        )

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit 2025-2026 SLAM volume and Received->Accepted P50/P80 days via OpenAlex & Crossref."
    )
    parser.add_argument("--from-date", default="2025-01-01", help="Start publication date (YYYY-MM-DD)")
    parser.add_argument("--to-date", default="2026-12-31", help="End publication date (YYYY-MM-DD)")
    parser.add_argument(
        "--max-crossref",
        type=int,
        default=40,
        help="Max newest DOIs per journal to query against Crossref/enrichers (default: 40)",
    )
    parser.add_argument("--workers", type=int, default=4, help="Polite concurrency for Crossref queries")
    parser.add_argument("--email", type=str, default=None, help="Contact email for OpenAlex/Crossref polite pool")
    parser.add_argument(
        "--enrich-dates",
        action="store_true",
        help="Also query official NCBI PubMed E-utilities API for missing Received/Accepted dates",
    )
    parser.add_argument(
        "--fetch-html",
        action="store_true",
        help="Also politely parse public MDPI landing pages for Sensors DOIs missing dates",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help="Optional local folder of downloaded IEEE PDFs to parse page-1 Received/Accepted footnotes",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results") / "journal_audit",
        help="Output directory for summary.md and papers_2025_2026.csv",
    )
    args = parser.parse_args()

    ua_contact = f"mailto:{args.email}" if args.email else "https://openalex.org"
    user_agent = f"RayGateSLAM-JournalAuditor/1.0 ({ua_contact})"

    all_records: List[Dict[str, Any]] = []
    sampled_records: List[Dict[str, Any]] = []

    print(f"[1/4] Querying OpenAlex ({args.from_date} .. {args.to_date}) ...", flush=True)
    for j in JOURNALS:
        rows = fetch_openalex_works(j, args.from_date, args.to_date, args.email, user_agent)
        dyn_cnt = sum(int(r["is_dynamic_rgbd"]) for r in rows)
        print(f"  - {j.short_name:<16s}: {len(rows):4d} SLAM papers ({dyn_cnt:4d} Dynamic/RGB-D)", flush=True)
        all_records.extend(rows)
        sampled_records.extend(rows[: args.max_crossref])

    print(f"[2/4] Enriching up to {len(sampled_records)} newest DOIs via Crossref REST API ...", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        fut_map = {
            pool.submit(query_crossref_doi, rec["doi"], args.email, user_agent): rec
            for rec in sampled_records
            if rec["doi"]
        }
        cr_dated = 0
        for fut in as_completed(fut_map):
            rec = fut_map[fut]
            res = fut.result() or {}
            pub_on = res.get("published_online")
            if pub_on:
                rec["published_online_cr"] = pub_on.isoformat()
            rec_dt = res.get("received")
            acc_dt = res.get("accepted")
            if rec_dt or acc_dt:
                _apply_dates(rec, rec_dt, acc_dt, "crossref")
                if rec["review_days"] is not None:
                    cr_dated += 1
    print(f"  - Crossref yielded full Received->Accepted dates for {cr_dated}/{len(sampled_records)} papers.", flush=True)

    if args.enrich_dates:
        print("[3/4] Querying NCBI PubMed E-utilities API for missing Received/Accepted dates ...", flush=True)
        pm_cnt = enrich_from_pubmed(sampled_records, args.email, user_agent)
        print(f"  - PubMed XML filled {pm_cnt} papers.", flush=True)

    if args.fetch_html:
        print("[3b/4] Politely checking public MDPI landing pages for remaining Sensors DOIs ...", flush=True)
        html_cnt = enrich_from_mdpi_html(sampled_records, user_agent)
        print(f"  - MDPI HTML filled {html_cnt} papers.", flush=True)

    if args.pdf_dir is not None:
        print(f"[3c/4] Parsing local PDF page-1 footnotes in {args.pdf_dir} ...", flush=True)
        pdf_cnt = enrich_from_local_pdfs(all_records, args.pdf_dir)
        print(f"  - Local PDFs filled {pdf_cnt} papers.", flush=True)

    print("[4/4] Writing CSV and Markdown summary ...", flush=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "papers_2025_2026.csv"
    fieldnames = [
        "journal", "publisher", "year", "pub_date", "published_online_cr",
        "is_dynamic_rgbd", "citations", "doi", "received_date", "accepted_date",
        "review_days", "date_source", "oa_url", "title",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    md_text = format_summary_md(all_records, args.from_date, args.to_date, args.max_crossref)
    md_path = args.out_dir / "summary.md"
    md_path.write_text(md_text, encoding="utf-8")

    print("\n" + md_text)
    print(f"Saved paper list : {csv_path}")
    print(f"Saved audit table: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())