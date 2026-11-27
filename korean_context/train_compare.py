"""Train token-only and context heads; select model/threshold using validation only."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from shared import ROOT,VERSION,ALPHABET,CONTEXT_SIDE,WORD_DIM,FrozenFeatures,DecisionModel,load_rows,context_ids,choose_threshold


def tensors(rows,features):
    return TensorDataset(torch.stack([features.get(r["target"]) for r in rows]),
                         torch.tensor([context_ids(r["sentence"],r["target_start"],r["target_end"]) for r in rows]),
                         torch.tensor([r["label"] for r in rows],dtype=torch.long),
                         torch.tensor([8.0 if r["source_kind"]=="authored_ambiguity" else 1.0 for r in rows]))


@torch.inference_mode()
def evaluate(model,loader):
    model.eval(); scores=[]; weighted_loss=0.; weight_sum=0.
    for word,context,label,weight in loader:
        logits=model(word,context)
        loss=torch.nn.functional.cross_entropy(logits,label,reduction="none")
        weighted_loss+=(loss*weight).sum().item(); weight_sum+=weight.sum().item()
        scores.extend(logits.softmax(-1)[:,1].tolist())
    return weighted_loss/weight_sum,scores


def main(args):
    torch.set_num_threads(args.threads)
    if args.output.exists(): raise FileExistsError(f"{args.output} 이미 존재합니다. 새 --output 폴더를 지정하세요.")
    args.output.mkdir(parents=True)
    train=load_rows(args.data/"train.jsonl"); val=load_rows(args.data/"val.jsonl")
    hashes={name:hashlib.sha256((args.data/name).read_bytes()).hexdigest() for name in ("train.jsonl","val.jsonl","test.jsonl")}
    frozen=FrozenFeatures()
    tokens=sorted({r["target"] for r in train+val})
    print(f"Train {len(train)}, validation {len(val)}; extracting frozen v1 features for {len(tokens)} unique targets",flush=True)
    for offset in range(0,len(tokens),512):
        frozen.prepare(tokens[offset:offset+512])
        print(f"Features: {min(offset+512,len(tokens))}/{len(tokens)}",flush=True)
    torch.save({"base_hash":frozen.sha256,"cache":frozen.cache},args.output/"feature_cache.pt")
    train_data=tensors(train,frozen); val_data=tensors(val,frozen)
    val_loader=DataLoader(val_data,batch_size=args.batch_size)
    summaries={}
    for name,use_context in (("token_only",False),("context",True)):
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        generator=torch.Generator().manual_seed(args.seed)
        train_loader=DataLoader(train_data,batch_size=args.batch_size,shuffle=True,generator=generator)
        model=DecisionModel(use_context)
        optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
        history=[];best_loss=float("inf");best_state=None;best_epoch=0
        print(f"Training {name}; trainable parameters {sum(p.numel() for p in model.parameters())}",flush=True)
        for epoch in range(args.epochs):
            model.train();total=0.;count=0;start=time.monotonic()
            for word,context,label,weight in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits=model(word,context)
                losses=torch.nn.functional.cross_entropy(logits,label,reduction="none")
                loss=(losses*weight).sum()/weight.sum()
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step()
                total+=loss.item()*len(label);count+=len(label)
            loss_val,_=evaluate(model,val_loader)
            history.append({"epoch":epoch+1,"training_loss":total/count,"validation_weighted_loss":loss_val})
            if loss_val<best_loss:
                best_loss=loss_val;best_epoch=epoch+1
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            scheduler.step()
            print(f"{name} {epoch+1}/{args.epochs}: train loss {total/count:.4f}, val loss {loss_val:.4f}, {time.monotonic()-start:.1f}s",flush=True)
        model.load_state_dict(best_state)
        _,probabilities=evaluate(model,val_loader)
        selected=choose_threshold(val,probabilities,args.max_fpr)
        checkpoint={"version":VERSION,"use_context":use_context,"state_dict":best_state,
                    "base_hash":frozen.sha256,"alphabet":ALPHABET,"word_dim":WORD_DIM,
                    "context_side":CONTEXT_SIDE,"threshold":selected["threshold"],
                    "best_epoch":best_epoch,"seed":args.seed,"data_hashes":hashes,
                    "selection":"lowest ambiguity-weighted validation loss; validation-only F1 subject to normal-English FPR bound",
                    "ambiguity_training_weight":8.0,"validation_max_fpr":args.max_fpr,
                    "validation_metrics":selected,"history":history}
        torch.save(checkpoint,args.output/f"{name}.pt")
        summaries[name]={"best_epoch":best_epoch,"validation":selected,"parameters":sum(p.numel() for p in model.parameters())}
        print(name,"validation operating point:",json.dumps(selected),flush=True)
    (args.output/"training_summary.json").write_text(json.dumps(summaries,indent=2),encoding="utf-8")
    print("Training finished. Test set has NOT been used to fit weights, select epochs, or tune thresholds.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=ROOT/"dataset")
    parser.add_argument("--output",type=Path,default=ROOT/"models")
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--batch-size",type=int,default=256)
    parser.add_argument("--lr",type=float,default=.001)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--max-fpr",type=float,default=.01)
    args=parser.parse_args()
    if min(args.epochs,args.batch_size,args.threads)<1 or args.lr<=0 or not 0<=args.max_fpr<=1:
        parser.error("Invalid training arguments")
    main(args)
