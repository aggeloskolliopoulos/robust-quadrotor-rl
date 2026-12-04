#!/usr/bin/env python3
"""Package only the SAC checkpoints explicitly required by the benchmark evaluators.

No network calls, deletion, or GitHub uploads. Run from the repository root.
"""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = [
    "results/checkpoints/curriculum_ablation_baseline_seed42_20261114_145522_495268/checkpoints/sac_curriculum_ablation_030000_steps.zip",
    "results/checkpoints/sac_long_nominal_from_baseline30k_seed42_20261120_150049_642310/checkpoints/sac_long_nominal_020000_steps.zip",
]

def main() -> None:
    missing = [item for item in CHECKPOINTS if not (ROOT / item).is_file()]
    if missing:
        print("ERROR: Cannot create release ZIP; missing checkpoints:")
        for item in missing:
            print("  " + item)
        raise SystemExit(2)

    output = ROOT / "dist/release/sac_checkpoints_v1.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = []
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=6) as archive:
        for name in CHECKPOINTS:
            contents = (ROOT / name).read_bytes()
            archive.writestr(name, contents)
            manifest.append({
                "path": name,
                "bytes": len(contents),
                "sha256": sha256(contents).hexdigest(),
            })
        archive.writestr(
            "CHECKPOINT_SHA256.json", json.dumps(manifest, indent=2) + "\n"
        )

    with ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Corrupt archive member: {bad}")
    print(f"Created: {output.relative_to(ROOT)}")
    print(f"Archive size: {output.stat().st_size / 1024 / 1024:.2f} MiB")
    for rec in manifest:
        print(f"  {rec['sha256']}  {rec['path']}")
    print("[PASS] Checkpoint bundle integrity verified")
    print("Review files, then upload this ZIP to a GitHub Release manually.")

if __name__ == "__main__":
    main()
