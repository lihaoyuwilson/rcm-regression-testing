# Obtain CVE-to-CWE training data from NVD

Source: official [NVD JSON 2.0 yearly feeds](https://nvd.nist.gov/vuln/data-feeds).
These yearly snapshots include vulnerability descriptions and associated CWE weakness annotations. Not every CVE has a usable CWE label.

## On your Mac, from the repository root

```bash
python -m scripts.download_nvd --years 2022 2023 2024 2025
python -m scripts.prepare_cve --input data/raw/cve.csv --output data/processed/cve_25_22
python -m pytest -q
```

The first command downloads official gzip feeds once, validates them, and converts English descriptions with unambiguous numeric CWE assignments into a CSV. The second command produces the 25 old / 22 incoming class split. No authentication is needed for the public feeds. The original compressed feeds are retained locally for traceability.

**Check `data/processed/cve_25_22/manifest.json`** for the exact class distribution and row counts. If 47 classes do not meet the minimum count, add earlier years (e.g., 2019–2021), or investigate label coverage. Do **not** lower minimum sample counts simply to meet the target without reporting the effect.

This is a reproducible first pass, not a validated benchmark. NVD labels may be missing, imbalanced, inconsistent, or changed over time; the current dataset preparer uses random stratified splits rather than a realistic time-based split. Check for near-duplicate descriptions, train/test leakage, and class frequency before making scientific claims. Do not commit raw data or downloaded feeds.
