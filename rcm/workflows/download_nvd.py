"""One-command official NVD CVE-to-CWE dataset downloader and converter.

Example:
 python -m rcm.workflows.download_nvd --years 2022 2023 2024 2025
"""
import argparse
import json
from pathlib import Path

from rcm.nvd import convert_feeds, download_years


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--years", nargs="+", type=int, default=[2022, 2023, 2024, 2025])
    p.add_argument("--download-dir", type=Path, default=Path("data/raw/nvd_feeds"))
    p.add_argument("--output", type=Path, default=Path("data/raw/cve.csv"))
    p.add_argument("--force-download", action="store_true")
    args = p.parse_args()
    paths = download_years(args.years, args.download_dir, force=args.force_download)
    summary = convert_feeds(paths, args.output)
    manifest = args.output.with_suffix(".source.json")
    manifest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Next: python -m rcm.workflows.prepare_cve --input {args.output} --output data/processed/cve_25_22")


if __name__ == "__main__":
    main()
