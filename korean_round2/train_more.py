"""Fine-tune both fixed architectures on additional movie text, with full logs."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,platform,random,time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset

from bridge import ROOT,CONTEXT_ROOT
from shared import VERSION,ALPHABET,WORD_DIM,CONTEXT_SIDE,FrozenFeatures,DecisionModel,load_rows,context_ids,metrics


def example_weight(row):
    if row["source_kind"]=="authored_ambiguity":return 8.
    if row["source_kind"]=="nsmc_english_keep":return 4.
    return 1.


def tensor_data(rows,features):
    return TensorDataset(torch.stack([features.get(r["target"]) for r in rows]),
        torch.tensor([context_ids(r["sentence"],r["target_start"],r["target_end"]) for r in rows]),
        torch.tensor([r["label"] for r in rows],dtype=torch.long),
        torch.tensor([example_weight(r) for r in rows]))


@torch.inference_mode()
def evaluate(model,loader):
    model.eval();scores=[];numerator=denominator=0.
    for word,context,label,weight in loader:
        out=model(word,context)
        losses=torch.nn.functional.cross_entropy(out,label,reduction="none")
        numerator+=(losses*weight).sum().item();denominator+=weight.sum().item()
        scores.extend(out.softmax(-1)[:,1].tolist())
    return numerator/denominator,scores


def select_threshold(rows,scores,max_fpr):
    subsets={kind:[i for i,r in enumerate(rows) if r["source_kind"]==kind]
        for kind in ("nsmc_english_keep","authored_mixed_english_keep","authored_ambiguity")}
    best=None
    for threshold in sorted(set([.5,1.000001]+[p+1e-7 for p in scores])):
        result=metrics(rows,scores,threshold)
        if result["normal_english_false_correction_rate"]>max_fpr:continue
        audits={kind:metrics([rows[i] for i in ids],[scores[i] for i in ids],threshold)
                for kind,ids in subsets.items() if ids}
        if any(m["normal_english_false_correction_rate"]>max_fpr for m in audits.values()):continue
        if best is None or (result["f1"],-result["normal_english_false_correction_rate"],threshold)>(best["f1"],-best["normal_english_false_correction_rate"],best["threshold"]):
            best={**result,"subgroup_audit":audits}
    return best


def main(args):
    if args.output.exists():raise FileExistsError("학습 결과 폴더가 이미 있습니다. 새 --output을 지정하세요.")
    args.output.mkdir(parents=True)
    logfile=(args.output/"training.log").open("w",encoding="utf-8")
    def log(message):
        stamp=datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")
        line=f"[{stamp}] {message}";print(line,flush=True);logfile.write(line+"\n");logfile.flush()
    torch.set_num_threads(args.threads)
    plan={"date_kst":"2026-11-25","training_mode":"warm-start prior heads; optimizer state reset; fixed old Transformer",
          "epochs":args.epochs,"lr":args.lr,"batch_size":args.batch_size,"seed":args.seed,"threads":args.threads,
          "optimizer":"AdamW","weight_decay":.01,"scheduler":"CosineAnnealingLR","gradient_clip":1.,
          "weights":{"authored_ambiguity":8,"nsmc_english_keep":4,"other":1},
          "threshold_rule":"validation F1 maximum with overall and each monitored English subgroup FPR <= 1%",
          "model_epoch_selection":"lowest weighted validation loss","device":"cpu","torch":str(torch.__version__),
          "platform":platform.platform(),"machine":platform.machine(),
          "fresh_test_not_used_for_fit":True,"prior_test_regression_only":True}
    (args.output/"run_plan.json").write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding="utf-8")
    train=load_rows(args.data/"train.jsonl");val=load_rows(args.data/"val.jsonl")
    frozen=FrozenFeatures()
    oldcache=torch.load(CONTEXT_ROOT/"models/feature_cache.pt",map_location="cpu",weights_only=True)
    assert oldcache["base_hash"]==frozen.sha256;frozen.cache=oldcache["cache"]
    tokens=sorted({r["target"] for r in train+val}-frozen.cache.keys())
    log(f"train={len(train)}, val={len(val)}, additional feature targets={len(tokens)}")
    for start in range(0,len(tokens),512):
        frozen.prepare(tokens[start:start+512]);log(f"features {min(start+512,len(tokens))}/{len(tokens)}")
    torch.save({"base_hash":frozen.sha256,"cache":frozen.cache},args.output/"feature_cache.pt")
    train_data=tensor_data(train,frozen);val_data=tensor_data(val,frozen)
    val_loader=DataLoader(val_data,batch_size=args.batch_size)
    hashes={name:hashlib.sha256((args.data/name).read_bytes()).hexdigest() for name in ("train.jsonl","val.jsonl","test.jsonl")}
    summaries={}
    for name,use_context in (("token_only",False),("context",True)):
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        model=DecisionModel(use_context)
        initial_path=CONTEXT_ROOT/"models"/f"{name}.pt"
        initial=torch.load(initial_path,map_location="cpu",weights_only=True)
        assert initial["base_hash"]==frozen.sha256;model.load_state_dict(initial["state_dict"])
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
        loader=DataLoader(train_data,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
        best_loss=float("inf");best_epoch=None;best_state=None;history=[]
        log(f"start {name}; parameters={sum(p.numel() for p in model.parameters())}; warm-start SHA256={hashlib.sha256(initial_path.read_bytes()).hexdigest()}")
        for epoch in range(args.epochs):
            start=time.monotonic();model.train();total=count=0
            for word,context,label,weight in loader:
                optimizer.zero_grad(set_to_none=True)
                losses=torch.nn.functional.cross_entropy(model(word,context),label,reduction="none")
                loss=(losses*weight).sum()/weight.sum();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                total+=loss.item()*len(label);count+=len(label)
            val_loss,_=evaluate(model,val_loader)
            row={"epoch":epoch+1,"train_loss":total/count,"weighted_val_loss":val_loss,"elapsed_seconds":time.monotonic()-start,"lr":optimizer.param_groups[0]["lr"]}
            history.append(row)
            if val_loss<best_loss:
                best_loss=val_loss;best_epoch=epoch+1;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step();log(name+" "+json.dumps(row))
        model.load_state_dict(best_state);_,scores=evaluate(model,val_loader)
        selected=select_threshold(val,scores,.01)
        checkpoint={"version":VERSION,"use_context":use_context,"state_dict":best_state,"base_hash":frozen.sha256,
            "alphabet":ALPHABET,"word_dim":WORD_DIM,"context_side":CONTEXT_SIDE,"threshold":selected["threshold"],
            "best_epoch":best_epoch,"seed":args.seed,"data_hashes":hashes,"validation_metrics":selected,"history":history,
            "training_plan":plan,"initial_weights_sha256":hashlib.sha256(initial_path.read_bytes()).hexdigest()}
        torch.save(checkpoint,args.output/f"{name}.pt")
        summaries[name]={"best_epoch":best_epoch,"validation":selected,"parameters":sum(p.numel() for p in model.parameters()),"history":history}
        log(f"selected {name}: "+json.dumps(selected))
    (args.output/"training_summary.json").write_text(json.dumps(summaries,ensure_ascii=False,indent=2),encoding="utf-8")
    log("training complete; new test predictions have not been inspected");logfile.close()


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--data",type=Path,default=ROOT/"dataset")
    parser.add_argument("--output",type=Path,default=ROOT/"models");parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--batch-size",type=int,default=256);parser.add_argument("--lr",type=float,default=.0003)
    parser.add_argument("--seed",type=int,default=42);parser.add_argument("--threads",type=int,default=2)
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.threads)<1 or args.lr<=0:parser.error("양수 설정이 필요합니다.")
    main(args)
