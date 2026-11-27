"""Freeze-before-evaluate regression diagnostics; no test-driven threshold tuning."""
from datetime import datetime
import json
from zoneinfo import ZoneInfo

from semantic import (ROOT, SemanticFeatures, FrozenFeatures, DecisionHead, feature_tensor,
                      load_rows, metrics, sha, torch)
from predict_semantic import SemanticCorrector
import sys
sys.path.insert(0, str(ROOT.parent / "korean_round2"))
from evaluate_more import score_checkpoint, summarize


@torch.inference_mode()
def new_scores(rows, words, contexts, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = DecisionHead().eval()
    model.load_state_dict(checkpoint["state_dict"])
    features = feature_tensor(rows, words, contexts, checkpoint["use_semantic"])
    scores = []
    for start in range(0, len(rows), 256):
        scores.extend(model(features[start:start+256]).softmax(-1)[:, 1].tolist())
    return scores, checkpoint["threshold"]


def main():
    out = ROOT / "evaluation"
    if out.exists():
        raise FileExistsError("Preserve the first evaluation; do not tune on it.")
    out.mkdir()
    torch.set_num_threads(2)
    paths = [ROOT / "models" / (name + ".pt") for name in ("word_control", "semantic")]
    hashes = {p.name: sha(p) for p in paths}
    words = FrozenFeatures()
    cached = torch.load(ROOT / "models/word_cache.pt", map_location="cpu", weights_only=True)
    assert cached["base_hash"] == words.sha256
    words.cache = cached["cache"]
    contexts = SemanticFeatures()
    reports = {}
    for name, folder in (("movie_regression", ROOT.parent / "korean_round2/dataset"),
                          ("tatoeba_regression", ROOT.parent / "korean_context/dataset")):
        path = folder / "test.jsonl"
        rows = load_rows(path)
        words.prepare([r["target"] for r in rows])
        contexts.prepare(rows, log=lambda message: print(name + ": " + message, flush=True))
        systems = {}
        for model_name, checkpoint in zip(("R06_WORD_CONTROL", "R06_SEMANTIC"), paths):
            systems[model_name] = new_scores(rows, words, contexts, checkpoint)
        for kind in ("token_only", "context"):
            systems["R05_" + ("WORD" if kind == "token_only" else "CONTEXT")] = score_checkpoint(
                rows, words, ROOT.parent / "korean_round2/models" / (kind + ".pt"))
        result = dict(n=len(rows), test_sha256=sha(path), scope="Previously inspected public-source benchmark; regression diagnostic only; adapted automatic/weak labels.",
                      systems=summarize(rows, systems))
        (out / (name + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        (out / (name + "_predictions.json")).write_text(json.dumps([
            dict(id=r["id"], sentence=r["sentence"], target=r["target"], label=r["label"],
                 scores={system: scores[i] for system, (scores, _) in systems.items()})
            for i, r in enumerate(rows)], ensure_ascii=False) + "\n")
        reports[name] = result
        print(name + " RESULTS " + json.dumps({k: v["all"] for k, v in result["systems"].items()}), flush=True)
    # Repeated pilot results are reported separately and cannot select the model or threshold.
    labels_path = ROOT.parent / "human_evaluation/pilot_001_labeled.json"
    labels = json.loads(labels_path.read_text())
    pilot = {}
    for name, path in zip(("R06_WORD_CONTROL", "R06_SEMANTIC"), paths):
        corrector = SemanticCorrector(path)
        predictions = []
        for row in labels:
            actual, details = corrector.correct(row["input"])
            predictions.append(dict(id=row["id"], input=row["input"], expected=row["reviewer_output"], actual=actual,
                                    exact_match=actual == row["reviewer_output"], details=details))
        pilot[name] = dict(n=10, correct=sum(p["exact_match"] for p in predictions),
                           keep_correct=sum(p["exact_match"] for p, r in zip(predictions, labels) if not r["requires_correction"]),
                           correction_correct=sum(p["exact_match"] for p, r in zip(predictions, labels) if r["requires_correction"]),
                           failures=[p["id"] for p in predictions if not p["exact_match"]], predictions=predictions)
    pilot_report = dict(scope="Repeated diagnostic on 10 user-labeled synthetic scenarios; not a fresh test; not used for fit/threshold/model selection.",
                        labels_sha256=sha(labels_path), systems=pilot)
    (out / "human_pilot_repeat.json").write_text(json.dumps(pilot_report, ensure_ascii=False, indent=2) + "\n")
    print("HUMAN PILOT " + json.dumps({k: {a: b for a, b in v.items() if a != "predictions"} for k, v in pilot.items()}), flush=True)
    assert all(sha(p) == hashes[p.name] for p in paths)
    summary = dict(evaluated_at=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(), checkpoint_hashes=hashes,
                   regression=reports, human_pilot=pilot_report,
                   deployment="Existing R05 word default unchanged; semantic model remains preview only.",
                   next_evidence="Need newly sampled, human-labeled mixed-language messages after model freeze for independent evaluation.")
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
