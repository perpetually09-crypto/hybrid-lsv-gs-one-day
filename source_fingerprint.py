"""Record the fingerprint of the delivered Python source when running a benchmark."""
from hashlib import sha256
from pathlib import Path


def source_fingerprint(source: Path) -> str:
    entries = sorted(p for p in source.rglob("*.py") if p.is_file())
    payload = "".join(
        f"{p.relative_to(source).as_posix()} {sha256(p.read_bytes()).hexdigest()}\n"
        for p in entries
    )
    return sha256(payload.encode("utf-8")).hexdigest()
