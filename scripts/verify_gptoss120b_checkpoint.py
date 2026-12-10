"""Verify the pinned GPT-OSS 120B local download before enabling offline serving."""

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path


MODEL_ID = "openai/gpt-oss-120b"
REVISION = "b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
SHARDS = [f"model-{i:05d}-of-00014.safetensors" for i in range(15)]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    root = args.checkpoint.resolve()
    if (root / "deployment.json").exists():
        parser.error("deployment.json already exists; verify a fresh download separately")
    if (root / "metal").exists() or (root / "original").exists():
        parser.error("duplicate metal/original weights must be excluded")
    config = json.loads((root / "config.json").read_text())
    if config.get("model_type") != "gpt_oss":
        parser.error("checkpoint config is not GPT-OSS")
    index = json.loads((root / "model.safetensors.index.json").read_text())
    mapped = set(index["weight_map"].values())
    if mapped != set(SHARDS):
        parser.error("weight index does not reference exactly the 15 pinned shards")
    if {p.name for p in root.glob("*.safetensors")} != set(SHARDS):
        parser.error("checkpoint has missing or extra safetensors shards")

    checksums = []
    weight_bytes = 0
    for name in SHARDS:
        path = root / name
        metadata = root / ".cache" / "huggingface" / "download" / f"{name}.metadata"
        lines = metadata.read_text().splitlines()
        if len(lines) < 2 or lines[0] != REVISION or not re.fullmatch(r"[0-9a-f]{64}", lines[1]):
            parser.error(f"missing pinned SHA-256 metadata for {name}")
        actual = digest(path)
        if actual != lines[1]:
            parser.error(f"SHA-256 mismatch for {name}")
        weight_bytes += path.stat().st_size
        checksums.append(f"{actual}  {name}\n")
        print(f"verified {name}", flush=True)

    required = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                "generation_config.json", "config.json", "model.safetensors.index.json")
    if any(not (root / name).is_file() for name in required):
        parser.error("configuration or tokenizer files are missing")
    regular_files = [p for p in root.iterdir() if p.is_file()]
    (root / "checksums.sha256").write_text("".join(checksums))
    manifest = {
        "model_id": MODEL_ID,
        "revision": REVISION,
        "verified_at": datetime.now(timezone.utc).isoformat(),
        "verified_weight_bytes": weight_bytes,
        "verified_weight_files": len(SHARDS),
        "download_file_count": len(regular_files),
    }
    (root / "deployment.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
