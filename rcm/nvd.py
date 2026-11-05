"""Download and convert official NVD JSON 2.0 yearly feeds into CVE-to-CWE CSV.

https://nvd.nist.gov/vuln/data-feeds
This is an exploratory dataset builder; preserve source years and snapshot time.
"""
from __future__ import annotations

import csv
import gzip
import json
import re
import shutil
import urllib.request
from collections import Counter
from pathlib import Path

NVD_BASE = "https://nvd.nist.gov/feeds/json/cve/2.0"
CWE_RE = re.compile(r"^CWE-[0-9]+$")
HEADERS = {"User-Agent": "rcm-regression-testing-research/0.1"}


def extract_single_cwe(record: dict) -> dict | None:
    """Return one row when the CVE has exactly one unambiguous numeric CWE.

    We require a single distinct numeric CWE and no conflicting unresolved CWE
    indications. This is a conservative single-label subset, not all CVEs.
    """
    cve = record.get("cve", record)
    cve_id = cve.get("id")
    if not isinstance(cve_id, str) or not cve_id.startswith("CVE-"):
        return None
    if cve.get("vulnStatus", "").lower() in {"rejected", "reserved"}:
        return None
    english = [
        d.get("value", "").strip()
        for d in cve.get("descriptions", [])
        if d.get("lang") == "en" and isinstance(d.get("value"), str)
    ]
    english = [d for d in english if d]
    if not english:
        return None
    values = set()
    unresolved = False
    for weakness in cve.get("weaknesses", []):
        for entry in weakness.get("description", []):
            if entry.get("lang") != "en":
                continue
            value = (entry.get("value") or "").strip().upper()
            if CWE_RE.fullmatch(value):
                values.add(value)
            elif value:
                unresolved = True
    # Distinct CWE numbers must agree across all sources. Unknown/unresolved
    # annotations are not sufficient grounds to invent a label.
    if len(values) != 1 or unresolved:
        return None
    return {
        "cve_id": cve_id,
        "description": english[0],
        "cwe_id": next(iter(values)),
    }


def convert_feeds(inputs: list[Path], output: Path) -> dict:
    """Read NVD JSON 2.0 .json.gz files and write unique single-label rows."""
    if not inputs:
        raise ValueError("Provide at least one NVD feed")
    output.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    seen = set()
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["cve_id", "description", "cwe_id"])
        writer.writeheader()
        for path in inputs:
            with gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8") as source:
                payload = json.load(source)
            if not isinstance(payload.get("vulnerabilities"), list):
                raise ValueError(f"Not an NVD JSON 2.0 vulnerability feed: {path}")
            for vulnerability in payload["vulnerabilities"]:
                totals["examined"] += 1
                row = extract_single_cwe(vulnerability)
                if row is None:
                    totals["excluded"] += 1
                    continue
                if row["cve_id"] in seen:
                    totals["duplicate_id"] += 1
                    continue
                seen.add(row["cve_id"])
                writer.writerow(row)
                totals["accepted"] += 1
    return {"inputs": [str(p) for p in inputs], "output": str(output), **totals}


def download_years(years: list[int], directory: Path, *, force: bool = False) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in years:
        if year < 2002 or year > 2100:
            raise ValueError(f"Invalid year {year}")
        name = f"nvdcve-2.0-{year}.json.gz"
        dest = directory / name
        if not dest.exists() or force:
            url = f"{NVD_BASE}/{name}"
            print(f"Downloading {url}", flush=True)
            req = urllib.request.Request(url, headers=HEADERS)
            temp = dest.with_suffix(dest.suffix + ".part")
            try:
                with urllib.request.urlopen(req, timeout=120) as response, temp.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
                # Reject truncated/corrupt gzip before moving into place.
                with gzip.open(temp, "rb") as gz:
                    while gz.read(1024 * 1024):
                        pass
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        else:
            print(f"Reusing {dest}", flush=True)
        paths.append(dest)
    return paths
