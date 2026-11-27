"""Generate a deterministic 12-class practice corpus and separate validation file."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import unicodedata

from common import ROOT, TRAINER, CLASSES, INPUT_LENGTH, UNK_IDX, encode, tokenize, load_original
from layout import en_to_ko, ko_to_en

EN_EXTRA = "python Python code coding computer keyboard mouse screen file folder save open close start stop run test train model data learning language word sentence hello thanks please sorry yes no go to do so my by we he me be am an as at if in is it of on or up us AI NLP ML VSCode GitHub Apple Mac book school student teacher class homework project team meeting today tomorrow yesterday morning evening night good great nice bad small large fast slow work home office coffee water food music game phone email internet love happy help wait ready done result error fix".split()


def prepare(output, per_class=1000, seed=42, layouts=None):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"{output}에 기존 데이터가 있습니다. --output으로 새 폴더 이름을 지정하세요.")
    generator = load_original("generate_data_fixed.py", "rightlayout_fixed_generator")
    path = layouts or TRAINER.parent.parent / "RightLayout/Sources/Resources/layouts.json"
    maps = generator.load_layout_map(str(path))
    if not maps or any(not variants or any(not m for m in variants) for variants in maps.values()):
        raise ValueError("변환표가 비어 있습니다. generate_data_fixed.py와 layouts.json을 확인하세요.")
    assert generator.convert_text("привет", maps["en_from_ru"][0]) == "ghbdtn"
    assert generator.convert_text("hello", maps["ru_from_en"][0]) == "руддщ"
    seeds = {lang: list(dict.fromkeys(words)) for lang, words in generator.SEEDS.items()}
    seeds["en"] = list(dict.fromkeys(seeds["en"] + EN_EXTRA))
    seeds["ko"] = list(dict.fromkeys((ROOT / "ko_words.txt").read_text(encoding="utf-8").split()))
    rng = random.Random(seed)
    by_input, labels_by_input = {}, defaultdict(set)
    for label in CLASSES:
        intended, typed = label.split("_from_") if "_from_" in label else (label, label)
        for _ in range(per_class):
            source = " ".join(rng.choice(seeds[intended]) for _ in range(rng.randint(1, 3)))
            if intended == typed:
                text = source
            elif label == "ko_from_en":
                text = ko_to_en(source)
            elif label == "en_from_ko":
                text = en_to_ko(source)
            else:
                text = generator.convert_text(source, rng.choice(maps[f"{typed}_from_{intended}"]))
            tokens = tokenize(text)
            if len(tokens) > INPUT_LENGTH or UNK_IDX in tokens:
                continue
            key = tuple(encode(text))
            group = intended + ":" + unicodedata.normalize("NFC", source).casefold()
            labels_by_input[key].add(label)
            by_input.setdefault((key, label), {"text": text, "label": label, "group": group})
    ambiguous = {key for key, labels in labels_by_input.items() if len(labels) > 1}
    rows = [row for (key, _), row in by_input.items() if key not in ambiguous]
    train, val = [], []
    for row in rows:
        digest = hashlib.sha256(f"{seed}:{row['group']}".encode()).hexdigest()
        (val if int(digest[:8], 16) % 10 == 0 else train).append(row)
    # Remove any residual identical model inputs across the boundary.
    train_keys = {tuple(encode(row["text"])) for row in train}
    val = [row for row in val if tuple(encode(row["text"])) not in train_keys]
    assert not {r["group"] for r in train} & {r["group"] for r in val}
    for split in (train, val):
        if set(row["label"] for row in split) != set(CLASSES):
            raise ValueError("일부 클래스의 데이터가 부족합니다. --per-class 값을 늘려주세요.")
    output.mkdir(parents=True, exist_ok=True)
    for name, split in (("train", train), ("val", val)):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["text", "label", "group"])
            writer.writeheader()
            writer.writerows(split)
        print(f"{name}: {len(split)} samples | {dict(Counter(r['label'] for r in split))}")
    english_words = sorted({w.lower() for w in seeds["en"] if w.isascii() and w.isalpha()})
    (output / "english_words.json").write_text(json.dumps(english_words), encoding="utf-8")
    summary = {"seed": seed, "classes": CLASSES, "train": len(train), "val": len(val),
               "ambiguous_inputs_removed": len(ambiguous), "source": "built-in practice seed words",
               "split": "source-phrase groups; shared vocabulary remains; not an unseen-word benchmark"}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"서로 다른 정답이 붙은 입력 제외: {len(ambiguous)}개")
    print(f"데이터 저장 완료: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--per-class", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--layouts", type=Path)
    args = parser.parse_args()
    if args.per_class < 100:
        parser.error("--per-class는 100 이상으로 지정하세요.")
    prepare(args.output.resolve(), args.per_class, args.seed, args.layouts)
