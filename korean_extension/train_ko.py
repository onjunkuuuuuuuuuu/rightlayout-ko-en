"""Train a new model; leave the original 9-class checkpoints untouched."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import ROOT, VERSION, ALPHABET, CLASSES, INPUT_LENGTH, KoreanTransformer, encode


def dataset(path, smoke=False):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if smoke:
        counts, selected = Counter(), []
        for row in rows:
            if counts[row["label"]] < 4:
                selected.append(row)
                counts[row["label"]] += 1
        rows = selected
    x = torch.tensor([encode(r["text"]) for r in rows], dtype=torch.long)
    y = torch.tensor([CLASSES.index(r["label"]) for r in rows], dtype=torch.long)
    return TensorDataset(x, y)


def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    with torch.inference_mode():
        for x, y in loader:
            predictions = model(x.to(device)).argmax(-1).cpu()
            confusion += torch.bincount(y * len(CLASSES) + predictions, minlength=len(CLASSES)**2).view(len(CLASSES), -1)
    tp = confusion.diag().float()
    support, predicted = confusion.sum(1), confusion.sum(0)
    f1 = 2 * tp / (support + predicted).clamp_min(1)
    return {"accuracy": float(tp.sum() / confusion.sum().clamp_min(1)),
            "macro_f1": float(f1.mean()), "confusion_matrix": confusion.tolist(),
            "per_class": {name: {"support": int(support[i]), "recall": float(tp[i] / support[i].clamp_min(1)),
                                  "f1": float(f1[i])} for i, name in enumerate(CLASSES)}}


def main(args):
    if args.output.exists():
        raise FileExistsError(f"{args.output} 파일이 이미 있습니다. --output으로 새 파일 이름을 지정하세요.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device_name = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    train = dataset(args.data / "train.csv", args.smoke_test)
    val = dataset(args.data / "val.csv", args.smoke_test)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, generator=generator, num_workers=0)
    val_loader = DataLoader(val, batch_size=args.batch_size, num_workers=0)
    model = KoreanTransformer().to(device)
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 1 if args.smoke_test else args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    english_words = json.loads((args.data / "english_words.json").read_text(encoding="utf-8"))
    data_hashes = {name: hashlib.sha256((args.data / name).read_bytes()).hexdigest() for name in ("train.csv", "val.csv")}
    print(f"Device: {device} | Classes: {len(CLASSES)} | Train: {len(train)} | Val: {len(val)}", flush=True)
    if args.smoke_test:
        print("실행 검사 모드: 이 모델의 예측은 성능 평가에 사용하지 마세요.", flush=True)
    best = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        total_loss, correct, count = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(x)
            correct += (logits.argmax(-1) == y).sum().item()
            count += len(x)
        metrics = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/count:.4f} | Train: {correct/count:.2%} | Val: {metrics['accuracy']:.2%} | Macro-F1: {metrics['macro_f1']:.4f}", flush=True)
        if metrics["accuracy"] > best:
            best = metrics["accuracy"]
            checkpoint = {"version": VERSION, "classes": CLASSES, "alphabet": ALPHABET,
                          "input_length": INPUT_LENGTH, "epoch": epoch+1, "metrics": metrics,
                          "seed": args.seed, "english_words": english_words, "data_hashes": data_hashes,
                          "smoke_test": args.smoke_test,
                          "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
            torch.save(checkpoint, args.output)
            args.output.with_suffix(".metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  Best model saved: {args.output.name}", flush=True)
        scheduler.step()
    print(f"Best validation accuracy: {best:.2%}\nModel: {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "model_ko.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.lr <= 0 or args.threads < 1:
        parser.error("학습 횟수, 묶음 크기, 학습률, 스레드 수는 양수여야 합니다.")
    main(args)
