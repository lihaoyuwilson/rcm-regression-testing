import csv
import gzip
import json

from rcm.nvd import convert_feeds, extract_single_cwe


def case(weaknesses=None, lang="en"):
    return {"cve": {
        "id": "CVE-2024-12345", "vulnStatus": "Analyzed",
        "descriptions": [{"lang": lang, "value": "Example vulnerability"}],
        "weaknesses": weaknesses if weaknesses is not None else [
            {"source": "nvd@nist.gov", "description": [{"lang": "en", "value": "CWE-79"}]}
        ],
    }}


def test_extract_single_cwe():
    assert extract_single_cwe(case())["cwe_id"] == "CWE-79"
    assert extract_single_cwe(case(lang="fr")) is None


def test_multiple_distinct_cwes_rejected():
    w = [{"description": [{"lang": "en", "value": "CWE-79"}, {"lang": "en", "value": "CWE-89"}]}]
    assert extract_single_cwe(case(w)) is None


def test_unknown_weakness_rejected():
    assert extract_single_cwe(case([{"description": [{"lang": "en", "value": "NVD-CWE-noinfo"}]}])) is None


def test_feed_conversion(tmp_path):
    feed = tmp_path / "nvd.json.gz"
    with gzip.open(feed, "wt", encoding="utf8") as f:
        json.dump({"vulnerabilities": [case(), case()]}, f)
    output = tmp_path / "cve.csv"
    report = convert_feeds([feed], output)
    assert report["accepted"] == 1
    assert report["duplicate_id"] == 1
    rows = list(csv.DictReader(output.open(newline="")))
    assert len(rows) == 1
    assert rows[0]["description"] == "Example vulnerability"
