"""Check distributed files using the SHA-256 digest for each path."""
from pathlib import Path
import hashlib

ROOT = Path(__file__).resolve().parent


def main():
    seen = set()
    failed = []
    for line in (ROOT / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        if not name or name in seen or ROOT not in path.parents:
            raise ValueError("Invalid or duplicate file name in checksums.sha256")
        seen.add(name)
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failed.append(name)
    if not seen:
        raise SystemExit("Empty checksum file")
    if failed:
        raise SystemExit("Missing or changed files:\n" + "\n".join(failed))
    print(f"OK  SHA-256 verified for {len(seen)} files")


if __name__ == "__main__":
    main()
