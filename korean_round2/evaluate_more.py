"""Fresh movie-domain evaluation, paired group bootstrap, and old-test regression."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
import torch

from bridge import ROOT,CONTEXT_ROOT
from shared import FrozenFeatures,DecisionModel,load_rows,metrics
from evaluate import probabilities
from predict_ko import correct_token


def group_bootstrap(rows,systems,repeats=500,seed=42):
    groups=sorted({r["group_id"] for r in rows});lookup={g:i for i,g in enumerate(groups)}
    inverse=np.array([lookup[r["group_id"]] for r in rows]);y=np.array([r["label"] for r in rows],dtype=bool)
    preds={name:np.array(scores)>=threshold for name,(scores,threshold) in systems.items()}
    samples={name:{key:[] for key in ("accuracy","f1","false_correction_rate")} for name in systems}
    rng=np.random.default_rng(seed)
    for _ in range(repeats):
        multiplicities=np.bincount(rng.integers(0,len(groups),size=len(groups)),minlength=len(groups))
        w=multiplicities[inverse]
        for name,pred in preds.items():
            tp=w[y&pred].sum();tn=w[~y&~pred].sum();fp=w[~y&pred].sum();fn=w[y&~pred].sum()
            values={"accuracy":(tp+tn)/w.sum(),"f1":2*tp/max(1,2*tp+fp+fn),"false_correction_rate":fp/max(1,fp+tn)}
            for key,value in values.items():samples[name][key].append(float(value))
    result={"method":"paired source-group percentile bootstrap","repeats":repeats,"seed":seed,"groups":len(groups),
            "scope":"test-sample uncertainty conditional on fixed models and automatically adapted labels; not annotation or training-seed uncertainty",
            "intervals":{name:{key:np.quantile(values,[.025,.975]).tolist() for key,values in ks.items()} for name,ks in samples.items()},"paired_deltas":{}}
    for new,old in (("additional_word","previous_word"),("additional_context","previous_context")):
        result["paired_deltas"][new+"_minus_"+old]={key:np.quantile(np.array(samples[new][key])-np.array(samples[old][key]),[.025,.975]).tolist() for key in samples[new]}
    return result


def score_checkpoint(rows,frozen,path):
    p=torch.load(path,map_location="cpu",weights_only=True)
    assert p["base_hash"]==frozen.sha256
    model=DecisionModel(p["use_context"]);model.load_state_dict(p["state_dict"])
    return probabilities(rows,model,frozen),p["threshold"]


def summarize(rows,systems):
    slices={"all":list(range(len(rows))),"nsmc_natural_mixed_english":[i for i,r in enumerate(rows) if r["source_kind"]=="nsmc_english_keep"],
        "nsmc_synthetic_keyboard_errors":[i for i,r in enumerate(rows) if r["source_kind"]=="nsmc_korean_corrupted"],
        "cornell_english":[i for i,r in enumerate(rows) if r["source_kind"]=="cornell_english_keep"],
        "target_unseen_in_round2_train":[i for i,r in enumerate(rows) if not r.get("target_seen_in_round2_training",True)]}
    return {name:{key:metrics([rows[i] for i in ids],[scores[i] for i in ids],threshold)
                  for key,ids in slices.items() if ids} for name,(scores,threshold) in systems.items()}


def main(args):
    if args.output.exists():raise FileExistsError("평가 결과 폴더가 이미 있습니다. 새 테스트에 맞춰 반복 튜닝하지 마세요.")
    torch.set_num_threads(2)
    rows=load_rows(args.data/"test.jsonl")
    frozen=FrozenFeatures();cache=torch.load(args.models/"feature_cache.pt",map_location="cpu",weights_only=True)
    assert cache["base_hash"]==frozen.sha256;frozen.cache=cache["cache"]
    frozen.prepare([r["target"] for r in rows])
    systems={"always_convert":([1.0]*len(rows),.5)}
    base_scores=[]
    for r in rows:
        out,_=correct_token(r["target"],frozen.model,frozen.words,.85,.2)
        base_scores.append(float(out!=r["target"]))
    systems["existing_v1_policy"]=(base_scores,.5)
    for name,folder in (("previous",CONTEXT_ROOT/"models"),("additional",args.models)):
        for kind in ("token_only","context"):
            path=folder/f"{kind}.pt"
            if name=="additional":
                p=torch.load(path,map_location="cpu",weights_only=True)
                assert p["data_hashes"]["test.jsonl"]==hashlib.sha256((args.data/"test.jsonl").read_bytes()).hexdigest()
            systems[name+"_"+("word" if kind=="token_only" else "context")]=score_checkpoint(rows,frozen,path)
    results=summarize(rows,systems)
    report={"test_n":len(rows),"test_sha256":hashlib.sha256((args.data/"test.jsonl").read_bytes()).hexdigest(),
            "scope":"new NSMC/Cornell source-held-out text; keyboard positives synthetic; native mixed-English keep labels weak and not human-reviewed",
            "systems":results,"uncertainty":group_bootstrap(rows,systems),
            "test_used_for_fit":False,"seed":42}
    args.output.mkdir(parents=True)
    (args.output/"fresh_comparison.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    with (args.output/"fresh_predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=["id","source_id","sentence","target","replacement","label","source_kind"]+list(systems)
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,r in enumerate(rows):writer.writerow({**{k:r[k] for k in fields[:7]},**{name:int(scores[i]>=threshold) for name,(scores,threshold) in systems.items()}})
    for name,result in results.items():
        m=result["all"];print(f"NEW TEST {name}: acc={m['accuracy']:.2%} F1={m['f1']:.4f} recall={m['recall']:.2%} English FPR={m['normal_english_false_correction_rate']:.2%}",flush=True)
    # The previous benchmark is now a regression diagnostic, not a fresh test.
    old=load_rows(CONTEXT_ROOT/"dataset/test.jsonl");frozen.prepare([r["target"] for r in old])
    old_result={}
    for kind in ("token_only","context"):
        scores,t=score_checkpoint(old,frozen,args.models/f"{kind}.pt")
        old_result["additional_"+("word" if kind=="token_only" else "context")]=metrics(old,scores,t)
    regression={"scope":"previously inspected Tatoeba benchmark; regression only","n":len(old),"new_models":old_result,
                "reference":str(CONTEXT_ROOT/"evaluation/comparison.json")}
    (args.output/"prior_test_regression.json").write_text(json.dumps(regression,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Saved fresh evaluation and separately labeled prior-test regression.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",type=Path,default=ROOT/"dataset")
    parser.add_argument("--models",type=Path,default=ROOT/"models");parser.add_argument("--output",type=Path,default=ROOT/"evaluation")
    main(parser.parse_args())
