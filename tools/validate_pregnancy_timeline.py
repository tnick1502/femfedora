"""Validate the complete pregnancy timeline: python tools/validate_pregnancy_timeline.py."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core/pregnancy_core"))

from timeline_spec import load_timeline_spec


def main() -> None:
    """Validate source references, all image rows and exact time expressions.

    :return: None
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-source-files", action="store_true", help="Verify bundled primary PDFs against SHA-256")
    args = parser.parse_args()
    spec = load_timeline_spec()
    checked_sources = []
    if args.verify_source_files:
        for source_id, source in spec["sources"].items():
            if not source.get("local_primary_pdf"):
                continue
            path = (ROOT / source["local_primary_pdf"]).resolve()
            if not path.is_relative_to(ROOT) or not path.is_file():
                raise ValueError(f"Primary PDF missing or outside project: {source_id}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
                raise ValueError(f"Primary PDF checksum mismatch: {source_id}")
            checked_sources.append(source_id)
    print(json.dumps({"valid": True, "schema_version": spec["schema_version"],
                      "items": len(spec["items"]), "photo_rows": len(spec["photo_reconciliation"]),
                      "legacy_module_decisions": len(spec["legacy_module_migration"]),
                      "clinical_activation_approved": spec["clinical_activation_approved"],
                      "primary_pdf_sha256_verified": checked_sources}, ensure_ascii=False))


if __name__ == "__main__":
    main()
