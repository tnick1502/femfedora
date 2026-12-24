"""Restore pinned PTB and HDP without a checkout, download, or pickle execution."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from src.inference.cdc_weights import DIGESTS, EXPORTS, checked_bytes  # noqa: E402

REVISION = "c931e360811238d4c13c9d0c0ac870785daead8c"


def restore(repository: Path, destination: Path = EXPORTS) -> None:
    pending = {}
    for name, digest in DIGESTS.items():
        path = destination / name
        if path.exists():
            checked_bytes(name, destination)  # Never replace another experiment.
            continue
        data = subprocess.check_output(
            ["git", "-C", str(repository), "cat-file", "blob", f"{REVISION}:models/exported/{name}"])
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {name}")
        pending[path] = data
    for target, data in pending.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository", type=Path, default=ROOT.parent / "femfedora-ml")
    parser.add_argument("--verify", action="store_true", help="Verify without modifying files or accessing Git")
    args = parser.parse_args()
    if not args.verify:
        restore(args.repository)
    for name in DIGESTS:
        checked_bytes(name)
        print("OK", name)


if __name__ == "__main__":
    main()
