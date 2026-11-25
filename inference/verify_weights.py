#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify the supplied single-seed weights."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
    registry=json.loads((ROOT/"model_weights/checkpoints.json").read_text())
    for item in registry["checkpoints"]:
        path=ROOT/item["path"];digest=hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda:stream.read(1024*1024),b""):digest.update(block)
        if digest.hexdigest()!=item["sha256"]:raise ValueError(f"Checksum mismatch: {path}")
        print("OK",path.relative_to(ROOT))
if __name__=="__main__":main()
