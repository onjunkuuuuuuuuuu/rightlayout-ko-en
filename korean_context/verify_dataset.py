"""Audit leakage, source attribution, target spans, and labels before training."""
from collections import Counter
import hashlib
import json
import re

from shared import ROOT,load_rows,normalized
from layout import en_to_ko


def main():
    root=ROOT/"dataset"
    rows={s:load_rows(root/f"{s}.jsonl") for s in ("train","val","test")}
    manifest=json.loads((root/"split_hashes.json").read_text())
    keys={};groups={};source_ids={};families={}
    train_targets={r["target"].casefold() for r in rows["train"]}
    for split,data in rows.items():
        assert hashlib.sha256((root/f"{split}.jsonl").read_bytes()).hexdigest()==manifest[f"{split}.jsonl"]
        keys[split]=set();groups[split]=set();source_ids[split]=set();families[split]=set()
        assert {r["label"] for r in data}=={0,1}
        for r in data:
            start,end=r["target_start"],r["target_end"]
            assert r["sentence"][start:end]==r["target"]
            assert r["corrected_sentence"]==r["sentence"][:start]+r["replacement"]+r["sentence"][end:]
            assert r["target_seen_in_new_training"]==(r["target"].casefold() in train_targets)
            if r["label"]:
                assert en_to_ko(r["target"])==r["replacement"]
            else:
                assert r["target"]==r["replacement"]
            keys[split].add((normalized(r["sentence"]),start,end))
            groups[split].add(r["group_id"])
            if r["source_kind"].startswith("corpus"):
                assert "CC-BY 2.0" in r["attribution"]
                source_ids[split].update(re.findall(r"#(\d+)",r["attribution"]))
            else:
                assert "human review pending" in r["annotation_status"]
                families[split].add(r["group_id"].split(":")[-1])
        assert len(keys[split])==len(data)
    for a,b in (("train","val"),("train","test"),("val","test")):
        for collection in (keys,groups,source_ids,families):
            assert not collection[a]&collection[b],(a,b,len(collection[a]&collection[b]))
    print("PASS: source sentence IDs, bilingual groups, exact inputs, and template families are disjoint across folds")
    print("PASS: attribution retained; target offsets and synthetic replacements validated; split hashes frozen")
    print({s:len(v) for s,v in rows.items()})


if __name__=="__main__":main()
