"""Download pinned model weights: python -m forecast_service.fetch /models chronos-2@<commit> timesfm@<commit>

Runs before the service starts, so serving never needs internet access. Existing files are reused.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPOS = {"chronos-2": "amazon/chronos-2", "timesfm": "google/timesfm-2.5-200m-pytorch"}


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    from huggingface_hub import snapshot_download
    root = Path(argv[0])
    for item in argv[1:]:
        name, _, revision = item.partition("@")
        if name not in REPOS or not re.fullmatch(r"[0-9a-f]{40}", revision):
            print(f"{item}: use one of {sorted(REPOS)} followed by @ and a full commit id")
            return 2
        target, marker = root / name, root / f"{name}.json"
        if marker.exists() and json.loads(marker.read_text())["revision"] == revision:
            print(f"{name}: already present")
            continue
        snapshot_download(REPOS[name], revision=revision, local_dir=target, allow_patterns=["*.json", "*.safetensors"])
        marker.write_text(json.dumps({"repo": REPOS[name], "revision": revision}))  # written last: marks a complete download
        print(f"{name}: ready")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
