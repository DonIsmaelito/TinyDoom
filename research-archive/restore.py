"""Reassemble the original Git bundle and verify it before making it available."""
import hashlib
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parent
DESTINATION = ROOT / "tinydoom-research-handoff.bundle"
SHA256 = "c81b7ac221eaf0a5018449de3e2ef4ed39d5c55e357dffc831328070437734a1"


def restore():
    if DESTINATION.exists():
        if hashlib.sha256(DESTINATION.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Existing archive has a different checksum: {DESTINATION}")
        return DESTINATION
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
        staged = Path(scratch) / "snapshot"
        with staged.open("wb") as output:
            for index in range(1, 14):
                part = (ROOT / "parts" / f"part-{index:02d}").read_bytes()
                output.write(part)
                digest.update(part)
        if digest.hexdigest() != SHA256:
            raise ValueError("The research archive checksum differs from the original")
        os.replace(staged, DESTINATION)
    return DESTINATION


if __name__ == "__main__":
    print(restore())
