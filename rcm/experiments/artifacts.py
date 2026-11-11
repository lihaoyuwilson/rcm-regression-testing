"""Content identities and atomic, verifiable experiment artifacts."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

SCHEMA = 1


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     default=str, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def tree_identity(path):
    path = Path(path)
    if not path.is_dir():
        raise ValueError(f"Expected checkpoint directory: {path}")
    files = {str(p.relative_to(path)): file_hash(p) for p in sorted(path.rglob("*"))
             if p.is_file() and not p.name.startswith(".")}
    if not files:
        raise ValueError(f"Empty checkpoint: {path}")
    return {"sha256": digest(files), "files": files}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r))
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def claim(directory, config, resume):
    """Never overwrite a different configuration or silently reuse an unclaimed run."""
    directory = Path(directory)
    identity = digest({"schema": SCHEMA, "config": config})
    config_path = directory / "identity.json"
    if config_path.exists():
        if read_json(config_path)["identity"] != identity:
            raise ValueError(f"Incompatible configuration in {directory}; use another output directory")
        if not resume:
            raise ValueError(f"Existing run in {directory}; pass --resume or use another directory")
    elif directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Refusing unclaimed nonempty directory {directory}")
    write_json(config_path, {"schema": SCHEMA, "identity": identity, "config": config})
    return identity


def mark_complete(directory, identity, paths):
    directory = Path(directory)
    hashes = {}
    for item in paths:
        path = directory / item
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for p in files:
            if p.is_file():
                hashes[str(p.relative_to(directory))] = file_hash(p)
    if not hashes:
        raise ValueError("Completion requires artifacts")
    write_json(directory / "complete.json", {"identity": identity, "artifacts": hashes})


def is_complete(directory, identity):
    directory = Path(directory)
    marker = directory / "complete.json"
    if not marker.exists():
        return False
    try:
        data = read_json(marker)
        return (data["identity"] == identity and bool(data["artifacts"]) and
                all((directory / p).is_file() and file_hash(directory / p) == sha
                    for p, sha in data["artifacts"].items()))
    except (OSError, ValueError, KeyError):
        return False
