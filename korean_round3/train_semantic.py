"""One predeclared controlled experiment; all selection uses validation only."""
import argparse
from datetime import datetime
import importlib.metadata
import json
import random
import time
from zoneinfo import ZoneInfo

from semantic import (ROOT, VERSION, FEATURE_DIM, SemanticFeatures, DecisionHead,
                      FrozenFeatures, feature_tensor, load_rows, sha, torch)
import sys
sys.path.insert(0, str(ROOT.parent / "korean_round2"))
from train_more import select_threshold, example_weight
from torch.utils.data import DataLoader, TensorDataset


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    total = denominator = 0.
    scores = []
    for features, labels, weights in loader:
        output = model(features)
        losses = torch.nn.functional.cross_entropy(output, labels, reduction="none")
        total += (losses * weights).sum().item()
        denominator += weights.sum().item()
        scores.extend(output.softmax(-1)[:, 1].tolist())
    return total / denominator, scores


def main(args):
    output = ROOT / "models"
    if output.exists():
        raise FileExistsError("Use a fresh experiment folder; never overwrite a completed run.")
    output.mkdir()
    logfile = (output / "training.log").open("w")
    def log(message):
        stamp = datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
        text = f"[{stamp}] {message}"
        print(text, flush=True)
        logfile.write(text + "\n")
        logfile.flush()
    torch.set_num_threads(2)
    data = ROOT.parent / "korean_round2/dataset"
    plan = dict(
        experiment="R06_FROZEN_SEMANTIC", data_source=str(data),
        train_hash=sha(data / "train.jsonl"), val_hash=sha(data / "val.jsonl"),
        epochs=args.epochs, seed=42, lr=.0005, batch_size=256,
        device="cpu", threads=2, optimizer="AdamW", weight_decay=.01,
        scheduler="CosineAnnealingLR", gradient_clip=1.,
        sample_weights={"authored_ambiguity":8, "nsmc_english_keep":4, "other":1},
        selection="minimum weighted validation loss, then validation F1 under overall and monitored English subgroup FPR <= 1%",
        arms="same fresh head, initialization, data, order and hyperparameters; control semantic inputs zeroed",
        pretrained_training=False, old_transformer_training=False,
        human_pilot_used_for_training=False, human_pilot_used_for_selection=False,
        test_status="Existing R04/R05 tests are regression only. Human pilot is a repeat diagnostic after model freeze; no new independent final test.",
        library_versions={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "tokenizers", "safetensors", "numpy")},
        pretrained_revision=json.loads((ROOT / "pretrained_manifest.json").read_text())["revision"],
        caveats=["Single-seed exploratory run.", "Pretraining corpora may overlap old public benchmarks; not auditable from available metadata."])
    (output / "run_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    train, val = (load_rows(data / f"{split}.jsonl") for split in ("train", "val"))
    log(f"train={len(train)}, val={len(val)}; test and human pilot not loaded")
    words = FrozenFeatures()
    cached = torch.load(ROOT.parent / "korean_round2/models/feature_cache.pt", map_location="cpu", weights_only=True)
    assert cached["base_hash"] == words.sha256
    words.cache = cached["cache"]
    words.prepare([row["target"] for row in train + val])
    semantic = SemanticFeatures()
    log(f"frozen KoELECTRA parameters={semantic.parameters}")
    semantic.prepare(train + val, log)
    torch.save(dict(cache=semantic.cache, pretrained_revision=plan["pretrained_revision"]), output / "semantic_cache.pt")
    torch.save(dict(base_hash=words.sha256, cache=words.cache), output / "word_cache.pt")
    summaries = {}
    for name, use_semantic in (("word_control", False), ("semantic", True)):
        random.seed(42)
        torch.manual_seed(42)
        model = DecisionHead()
        def dataset(rows):
            return TensorDataset(feature_tensor(rows, words, semantic, use_semantic),
                                 torch.tensor([r["label"] for r in rows]),
                                 torch.tensor([example_weight(r) for r in rows]))
        train_loader = DataLoader(dataset(train), batch_size=256, shuffle=True,
                                  generator=torch.Generator().manual_seed(42))
        val_loader = DataLoader(dataset(val), batch_size=256)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0005, weight_decay=.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        best_loss = float("inf")
        history = []
        for epoch in range(1, args.epochs+1):
            start = time.monotonic()
            model.train()
            numerator = denominator = 0.
            for features, labels, weights in train_loader:
                optimizer.zero_grad(set_to_none=True)
                losses = torch.nn.functional.cross_entropy(model(features), labels, reduction="none")
                loss = (losses * weights).sum() / weights.sum()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                numerator += (losses.detach() * weights).sum().item()
                denominator += weights.sum().item()
            val_loss, _ = evaluate(model, val_loader)
            entry = dict(epoch=epoch, train_loss=numerator/denominator, weighted_val_loss=val_loss,
                         lr=optimizer.param_groups[0]["lr"], elapsed_seconds=time.monotonic()-start)
            history.append(entry)
            log(name + " " + json.dumps(entry))
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            scheduler.step()
        model.load_state_dict(state)
        _, scores = evaluate(model, val_loader)
        selected = select_threshold(val, scores, .01)
        checkpoint = dict(version=VERSION, state_dict=state, use_semantic=use_semantic,
                          feature_dim=FEATURE_DIM, threshold=selected["threshold"], best_epoch=best_epoch,
                          base_hash=words.sha256, pretrained_revision=plan["pretrained_revision"],
                          training_plan=plan, history=history, validation_metrics=selected)
        torch.save(checkpoint, output / f"{name}.pt")
        summaries[name] = dict(best_epoch=best_epoch, trainable_parameters=sum(p.numel() for p in model.parameters()),
                               validation_metrics=selected, history=history,
                               checkpoint_sha256=sha(output / f"{name}.pt"))
        log(name + " selected: " + json.dumps(selected))
    (output / "training_summary.json").write_text(json.dumps(summaries, ensure_ascii=False, indent=2) + "\n")
    log("Model weights and thresholds frozen; no test or human-pilot results used for selection.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=12)
    main(parser.parse_args())
