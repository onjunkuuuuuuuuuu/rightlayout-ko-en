"""Verify source grouping, frozen hashes, task labels, and no legacy-test replay."""
import hashlib,json
from bridge import ROOT,CONTEXT_ROOT
from shared import load_rows,normalized
from layout import en_to_ko


def main():
    root=ROOT/"dataset";manifest=json.loads((root/"split_hashes.json").read_text())
    rows={s:load_rows(root/f"{s}.jsonl") for s in ("train","val","test")}
    groups={};inputs={};ids={}
    legacy_test=load_rows(CONTEXT_ROOT/"dataset/test.jsonl")
    old_keys={(normalized(r["sentence"]),r["target_start"],r["target_end"]) for r in legacy_test}
    for split,data in rows.items():
        assert hashlib.sha256((root/f"{split}.jsonl").read_bytes()).hexdigest()==manifest[f"{split}.jsonl"]
        groups[split]={r["group_id"] for r in data}
        inputs[split]={(normalized(r["sentence"]),r["target_start"],r["target_end"]) for r in data}
        ids[split]={r["source_id"] for r in data if r["source_kind"].startswith(("nsmc","cornell"))}
        assert len(inputs[split])==len(data)
        assert not inputs[split]&old_keys
        for r in data:
            assert r["sentence"][r["target_start"]:r["target_end"]]==r["target"]
            assert r["label"] in (0,1)
            if r["label"]:assert en_to_ko(r["target"])==r["replacement"]
            else:assert r["target"]==r["replacement"]
            if r["source_kind"]=="nsmc_english_keep":assert "weak" in r["annotation_status"]
    for a,b in (("train","val"),("train","test"),("val","test")):
        for collection in (groups,inputs,ids):assert not collection[a]&collection[b],(a,b)
    assert all(r["source_kind"].startswith(("nsmc","cornell")) for r in rows["test"])
    print("PASS: new test is movie-source-only; IDs/groups/inputs disjoint; prior test excluded; labels/offsets/checksums verified")
    print({s:len(v) for s,v in rows.items()})


if __name__=="__main__":main()
