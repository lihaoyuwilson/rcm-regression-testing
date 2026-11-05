# CVE-to-CWE dataset preparation

This repository does **not** include a CVE dataset. Obtain a trustworthy labeled CVE export separately and save it locally as `data/raw/cve.csv` with columns:

```csv
cve_id,description,cwe_id
CVE-EXAMPLE-0001,\"Example vulnerability description\",CWE-79
```

Rows must have one numeric CWE ID, for example `CWE-79`. The example above is schematic, not a real CVE identifier.

## Prepare and audit

```bash
python -m scripts.prepare_cve --input data/raw/cve.csv --output data/processed/cve_25_22
python -m pytest -q
```

Preparation filters missing/non-single-numeric labels, removes duplicate CVE IDs conservatively, selects the 47 most frequent CWEs meeting minimum sample counts, and creates deterministic per-CWE random train/val/test splits. The first 25 labels are old; the next 22 are incoming. Outputs are `train.csv`, `val.csv`, `test.csv`, and `manifest.json`.

**Research caveat:** random stratification is not a temporal deployment simulation. CVE records can contain near-duplicate descriptions and labeling changes. Review the manifest and inspect the dataset for temporal, label, and textual leakage before reporting results. The preparer does not train a classifier or download live CVE data.

**Privacy/reproducibility:** do not commit large raw CVE data, prepared splits, model checkpoints, or local experiment outputs. Add `data/`, `outputs/`, and `checkpoints/` to local Git exclusions if needed.
