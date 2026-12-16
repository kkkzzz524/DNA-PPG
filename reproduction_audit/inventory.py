"""Read-only inventory, excluding audit outputs, VCS and runtime caches."""

import csv
import hashlib
from collections import Counter
from pathlib import Path

A = Path(__file__).parent
totals = Counter()
sizes = Counter()
with (A / "logs/files.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["path", "bytes", "sha256_if_source_or_evidence"])
    for p in sorted(Path(".").rglob("*")):
        if (
            set(p.parts)
            & {
                ".git",
                ".venv",
                "__pycache__",
                ".mypy_cache",
                ".pytest_cache",
                ".ruff_cache",
                "reproduction_audit",
            }
            or not p.is_file()
        ):
            continue
        n = p.stat().st_size
        key = "/".join(p.parts[:2]) if len(p.parts) > 1 else "."
        totals[key] += 1
        sizes[key] += n
        sha = ""
        if p.suffix in {
            ".py",
            ".json",
            ".pt",
            ".pth",
            ".yaml",
            ".csv",
            ".gz",
            ".npz",
            ".md",
        } and (p.parts[0] != "data" or p.name == "vital.npz"):
            h = hashlib.sha256()
            with p.open("rb") as src:
                for chunk in iter(lambda: src.read(2**20), b""):
                    h.update(chunk)
            sha = h.hexdigest()
        w.writerow([p.as_posix(), n, sha])
with (A / "tables/tree.csv").open("w", encoding="utf-8", newline="") as f:
    w = csv.writer(f)
    w.writerow(["root", "files", "bytes"])
    for k in totals:
        w.writerow([k, totals[k], sizes[k]])
print(sum(totals.values()), sum(sizes.values()))
