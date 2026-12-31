"""Install the two upstream GTG2Vid modules locally, with pinned checksums."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "49e3a98c8576c7faa41fe9f59cfd8971b8e95c8e"
BASE = f"https://raw.githubusercontent.com/robert80203/GTG2Vid/{REVISION}/datasets"
DIGESTS = {
    "gtg_dataset_loader.py": "6ffc42d1e7007a82ba1853daf50645445bf2282d941c08983dff1b1cf90f25bf",
    "loader_graph.py": "ebcf849728f67417531ac415eb25fdeacc81a9103decaddccee7b0bed58c07af",
}


def setup(target, check=False):
    pending = {}
    for name, digest in DIGESTS.items():
        dest = target / name
        if dest.exists() or check:
            content = dest.read_bytes()
        else:
            with urlopen(f"{BASE}/{name}", timeout=30) as response:
                content = response.read()
            pending[dest] = content
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch for {name}. No local files were replaced.")

    # Verify both files before creating either. Mode xb protects existing work.
    if not check:
        target.mkdir(parents=True, exist_ok=True)
        pending.setdefault(target / "__init__.py", b"")
        for dest, content in pending.items():
            if dest.name == "__init__.py" and dest.is_file():
                continue
            with dest.open("xb") as out:
                out.write(content)
    if not (target / "__init__.py").is_file():
        raise FileNotFoundError("Run scripts/setup_loaders.py to initialize the datasets package")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify local files offline")
    setup(Path(__file__).resolve().parents[1] / "datasets", parser.parse_args().check)
    print(f"Verified GTG2Vid loaders at {REVISION}")
