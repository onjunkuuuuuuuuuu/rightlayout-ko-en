"""One shared frozen test; report overall, corpus, mixed, ambiguity, and OOV slices."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import torch

from shared import ROOT,VERSION,FrozenFeatures,DecisionModel,context_ids,load_rows,metrics
from predict_ko import correct_token


@torch.inference_mode()
def probabilities(rows,model,features,batch_size=256):
    model.eval();result=[]
    for offset in range(0,len(rows),batch_size):
        batch=rows[offset:offset+batch_size]
        words=torch.stack([features.get(r["target"]) for r in batch])
        contexts=torch.tensor([context_ids(r["sentence"],r["target_start"],r["target_end"]) for r in batch])
        result.extend(model(words,contexts).softmax(-1)[:,1].tolist())
    return result


def main(args):
    torch.set_num_threads(2)
    if args.output.exists(): raise FileExistsError(f"{args.output} 이미 있습니다. 평가 후 테스트 결과를 보고 재튜닝하지 마세요.")
    test=load_rows(args.data/"test.jsonl")
    frozen=FrozenFeatures()
    cache=torch.load(args.models/"feature_cache.pt",map_location="cpu",weights_only=True)
    assert cache["base_hash"]==frozen.sha256
    frozen.cache=cache["cache"]
    frozen.prepare([r["target"] for r in test])
    systems={}
    # Fixed pre-existing policy, not retuned against the new test set.
    scores=[]
    for r in test:
        actual,_=correct_token(r["target"],frozen.model,frozen.words,.85,.2)
        scores.append(float(actual!=r["target"]))
    systems["existing_v1_policy"]=(scores,.5)
    systems["always_convert"] = ([1.0]*len(test),.5)
    for name in ("token_only","context"):
        checkpoint=torch.load(args.models/f"{name}.pt",map_location="cpu",weights_only=True)
        assert checkpoint["version"]==VERSION and checkpoint["base_hash"]==frozen.sha256
        assert hashlib.sha256((args.data/"test.jsonl").read_bytes()).hexdigest()==checkpoint["data_hashes"]["test.jsonl"]
        model=DecisionModel(checkpoint["use_context"]);model.load_state_dict(checkpoint["state_dict"])
        systems[name]=(probabilities(test,model,frozen),checkpoint["threshold"])
    slices={"all":list(range(len(test))),
            "public_corpus_derived":[i for i,r in enumerate(test) if r["source_kind"].startswith("corpus")],
            "authored_mixed_english":[i for i,r in enumerate(test) if r["source_kind"]=="authored_mixed_english_keep"],
            "authored_ambiguity":[i for i,r in enumerate(test) if r["source_kind"]=="authored_ambiguity"],
            "target_not_seen_in_new_training":[i for i,r in enumerate(test) if not r["target_seen_in_new_training"]]}
    report={"test_count":len(test),"test_sha256":hashlib.sha256((args.data/"test.jsonl").read_bytes()).hexdigest(),
            "scope":"automatically corrupted public sentences + assistant-authored contexts; independent human labels pending",
            "single_seed":42,"systems":{},"slice_sizes":{k:len(v) for k,v in slices.items()}}
    for name,(scores,threshold) in systems.items():
        report["systems"][name]={s:metrics([test[i] for i in indexes],[scores[i] for i in indexes],threshold) for s,indexes in slices.items()}
    args.output.mkdir(parents=True)
    (args.output/"comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (args.output/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=["id","sentence","target","replacement","label","source_kind"]+list(systems)
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,r in enumerate(test):
            writer.writerow({**{k:r[k] for k in fields[:6]},**{name:int(scores[i]>=t) for name,(scores,t) in systems.items()}})
    for name,result in report["systems"].items():
        m=result["all"];a=result["authored_ambiguity"]
        print(f"{name}: accuracy={m['accuracy']:.2%}, F1={m['f1']:.4f}, recall={m['recall']:.2%}, English false correction={m['normal_english_false_correction_rate']:.2%}; ambiguity F1={a['f1']:.4f}")
    print("Frozen test evaluation saved:",args.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"dataset")
    parser.add_argument("--models",type=Path,default=ROOT/"models")
    parser.add_argument("--output",type=Path,default=ROOT/"evaluation")
    main(parser.parse_args())
