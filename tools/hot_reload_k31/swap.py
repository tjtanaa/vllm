# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Load one of the sets in sets.json into a running engine.

    python tools/hot_reload_k31/swap.py http://localhost:8000 decode
    python tools/hot_reload_k31/swap.py http://localhost:8000 stock

The server needs `--enable-reconfigure` and `VLLM_SERVER_DEV_MODE=1`. Each swap
replaces the whole set that is active, so `stock` (no code) brings the original
functions back.
"""

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent


def spec(name: str) -> dict:
    """The request body for a set."""
    entries = (
        json.loads((HERE / "sets.json").read_text())[name] if name != "stock" else []
    )
    code = [
        {
            "kind": e["kind"],
            "target": e["target"],
            "source": (HERE / e["file"]).read_text(),
        }
        for e in entries
    ]
    return {"spec": {"code": code}, "coverage": "host"}


if __name__ == "__main__":
    request = urllib.request.Request(
        sys.argv[1].rstrip("/") + "/v1/admin/engine",
        json.dumps(spec(sys.argv[2])).encode(),
        {"Content-Type": "application/json"},
        method="PUT",
    )
    try:
        print(urllib.request.urlopen(request, timeout=900).read().decode())
    except urllib.error.HTTPError as e:
        sys.exit(f"{e.code}: {e.read().decode()}")
