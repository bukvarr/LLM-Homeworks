"""Download the pinned course splits and scorer without executing them."""
import hashlib
import time
from pathlib import Path
from urllib.request import urlopen

from math_task import atomic_open

REVISION = "6bd8165e1b533c07225363bdc9271e70e660ed25"
BASE = f"https://raw.githubusercontent.com/Dustin-RS/LLM_MIPT/{REVISION}/homeworks/hw04_dpo_grpo"
BLOBS = {
    "data/train.jsonl": "ebfa6ae6cf91ff4098556745fe70a309c72c1f51",
    "data/dev.jsonl": "cb019d7fd7731246bf174e3dc141384a1a986778",
    "data/test_inputs.jsonl": "ec450b77a08d5de2c5ccada0d63f509f5bce365e",
    "score.py": "41dd4e1eb9127db619e24bbd4c07b575540a5a2b",
}


def blob_id(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def prepare(root=Path(".")):
    for name, sha in BLOBS.items():
        path = root / name
        if path.exists():
            if blob_id(path.read_bytes()) != sha:
                raise ValueError(f"{path} differs from pinned course file; refusing to overwrite")
            continue
        for attempt in range(3):
            try:
                with urlopen(f"{BASE}/{name}", timeout=60) as response:
                    data = response.read()
                if blob_id(data) != sha:
                    raise ValueError(f"Checksum mismatch: {name}")
                break
            except (OSError, ValueError):
                if attempt == 2:
                    raise
                time.sleep(2**attempt)
        with atomic_open(path, binary=True) as f:
            f.write(data)
        print(f"{name}: {len(data)} bytes verified", flush=True)


if __name__ == "__main__":
    prepare()
