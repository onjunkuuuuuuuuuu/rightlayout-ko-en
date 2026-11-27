"""Download a pinned public model snapshot; no user data is transmitted."""
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL_ID = "monologg/koelectra-small-v3-discriminator"
REVISION = "7488f8db0f208beff4a1f3f9bb3ed04650a89ed7"


def main():
    folder = ROOT / "pretrained"
    folder.mkdir(exist_ok=True)
    records = []
    for name in ("config.json", "tokenizer_config.json", "vocab.txt", "pytorch_model.bin"):
        path = folder / name
        if path.exists():
            raise FileExistsError(path)
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{name}"
        request = urllib.request.Request(url, headers={"User-Agent": "RightLayout-student-experiment"})
        with urllib.request.urlopen(request, timeout=120) as response, path.open("wb") as dest:
            while block := response.read(1024 * 1024):
                dest.write(block)
        records.append(dict(file=name, url=url, bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(f"downloaded {name}: {path.stat().st_size} bytes", flush=True)
    metadata = dict(model_id=MODEL_ID, revision=REVISION, files=records,
                    source_repository="https://github.com/monologg/KoELECTRA",
                    source_repository_license="Apache-2.0",
                    model_card_license="No model card/license metadata supplied by this HF snapshot.",
                    load_policy="local files only; torch weights_only=True; no remote code")
    (ROOT / "pretrained_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
