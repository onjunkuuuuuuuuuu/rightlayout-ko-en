"""Public-source-derived corruptions plus explicitly authored context challenges."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import urllib.request
import zipfile

from shared import ROOT, TARGET_RE, normalized
from layout import en_to_ko, ko_to_en
from contexts import KEEP_TEMPLATES, AMBIGUOUS, PREFIXES, SUFFIXES, family_split

URL = "https://www.manythings.org/anki/kor-eng.zip"


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def canonical(text):
    return " ".join(unicodedata.normalize("NFC",text).casefold().split())


class UnionFind:
    def __init__(self): self.parent={}
    def find(self,x):
        self.parent.setdefault(x,x)
        if self.parent[x]!=x: self.parent[x]=self.find(self.parent[x])
        return self.parent[x]
    def union(self,a,b):
        ra,rb=self.find(a),self.find(b)
        self.parent[max(ra,rb)]=min(ra,rb)


def make_record(sentence,start,end,replacement,label,split,group,kind,attribution="",source_id=""):
    target=sentence[start:end]
    return {"id":digest(f"{sentence}|{start}|{end}|{label}")[:20],"split":split,
            "sentence":sentence,"target_start":start,"target_end":end,"target":target,
            "replacement":replacement,"label":int(label),
            "corrected_sentence":sentence[:start]+replacement+sentence[end:],
            "group_id":group,"source_kind":kind,"source_id":source_id,"attribution":attribution,
            "annotation_status":"source-derived automatic label" if kind.startswith("corpus") else "assistant-authored synthetic; human review pending"}


def template_record(template,token,replacement,label,split,group,kind,prefix="",suffix=""):
    before,after=template.split("{t}")
    sentence=prefix+before+token+after+suffix
    start=len(prefix+before)
    return make_record(sentence,start,start+len(token),replacement,label,split,group,kind)


def main(args):
    if args.output.exists(): raise FileExistsError(f"{args.output} 이미 존재합니다. 새 출력 폴더를 지정하세요.")
    archive=ROOT/"raw/kor-eng.zip"
    if not archive.exists():
        archive.parent.mkdir(parents=True,exist_ok=True)
        req=urllib.request.Request(URL,headers={"User-Agent":"RightLayout-study/1.0"})
        with urllib.request.urlopen(req,timeout=60) as response:
            content=response.read(8_000_001)
        if len(content)>8_000_000: raise ValueError("예상보다 큰 원본 파일")
        archive.write_bytes(content)
    with zipfile.ZipFile(archive) as z:
        pairs=[line.split("\t",2) for line in z.read("kor.txt").decode("utf-8-sig").splitlines()]
        about=z.read("_about.txt").decode("utf-8-sig")
    pairs=[p for p in pairs if len(p)==3]
    graph=UnionFind()
    for en,ko,_ in pairs: graph.union("en:"+canonical(en),"ko:"+canonical(ko))
    records=[]
    rng=random.Random(args.seed)
    english_by_split=defaultdict(set)
    for en,ko,credit in pairs:
        component=graph.find("en:"+canonical(en))
        partition=int(digest(f"{args.seed}:{component}")[:8],16)%100
        split="train" if partition<80 else "val" if partition<90 else "test"
        group="tatoeba:"+digest(component)[:18]
        en_tokens=[m for m in TARGET_RE.finditer(en) if 2<=len(m.group())<=18]
        if en_tokens:
            for m in rng.sample(en_tokens,min(2,len(en_tokens))):
                english_by_split[split].add(m.group())
                records.append(make_record(en,m.start(),m.end(),m.group(),0,split,group,"corpus_english_keep",credit,credit))
        ko_tokens=[m for m in re.finditer(r"[가-힣]+",ko) if 1<=len(m.group())<=10]
        if ko_tokens:
            for m in rng.sample(ko_tokens,min(2,len(ko_tokens))):
                keys=ko_to_en(m.group())
                if not keys.isascii() or not keys.isalpha() or len(keys)>30: continue
                sentence=ko[:m.start()]+keys+ko[m.end():]
                records.append(make_record(sentence,m.start(),m.start()+len(keys),m.group(),1,split,group,"corpus_korean_corrupted",credit,credit))
    # Korean contexts containing legitimate English: prevent script-only shortcuts.
    for split,tokens in english_by_split.items():
        candidates=sorted(tokens)
        rng.shuffle(candidates)
        for i,token in enumerate(candidates[:1200 if split=="train" else 250]):
            families=[j for j in range(len(KEEP_TEMPLATES)) if family_split(j)==split]
            index=families[i%len(families)]
            records.append(template_record(KEEP_TEMPLATES[index],token,token,0,split,
                            f"mixed-template:{index}","authored_mixed_english_keep"))
    # Same target string with both labels, across unseen template families.
    for token,positive_templates in AMBIGUOUS.items():
        for index,positive in enumerate(positive_templates):
            split=family_split(index)
            for variant,(prefix,suffix) in enumerate(zip(PREFIXES,SUFFIXES)):
                group=f"ambiguity-family:{index}"
                for template,label in ((KEEP_TEMPLATES[index],0),(positive,1)):
                    replacement=en_to_ko(token) if label else token
                    records.append(template_record(template,token,replacement,label,split,group,
                                   "authored_ambiguity",prefix,suffix))
    # Remove contradictory identical inputs; deduplicate across all folds.
    keyed=defaultdict(list)
    for r in records: keyed[(normalized(r["sentence"]),r["target_start"],r["target_end"])].append(r)
    clean=[]; conflicts=0
    for rows in keyed.values():
        if len({r["label"] for r in rows})>1:
            conflicts+=1; continue
        if len({r["split"] for r in rows})>1:
            # Drop overlapping inputs entirely, do not preferentially select a test row.
            continue
        clean.append(rows[0])
    args.output.mkdir(parents=True)
    train_targets={r["target"].casefold() for r in clean if r["split"]=="train"}
    for r in clean: r["target_seen_in_new_training"]=r["target"].casefold() in train_targets
    for split in ("train","val","test"):
        rows=sorted((r for r in clean if r["split"]==split),key=lambda r:r["id"])
        with (args.output/f"{split}.jsonl").open("w",encoding="utf-8") as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
        print(split,len(rows),dict(Counter(r["source_kind"] for r in rows)),dict(Counter(r["label"] for r in rows)))
    # CSV review sheet is separate from the frozen machine-readable benchmark.
    review=[]
    review_rng=random.Random(args.seed+1)
    for token in sorted(AMBIGUOUS):
        for label in (0,1):
            pool=sorted((r for r in clean if r["split"]=="test" and r["source_kind"]=="authored_ambiguity" and r["target"]==token and r["label"]==label),key=lambda r:r["id"])
            review.extend(review_rng.sample(pool,min(5,len(pool))))
    review_rng.shuffle(review)
    with (args.output/"human_review_sample.csv").open("w",encoding="utf-8-sig",newline="") as f:
        fields=["id","sentence","target","candidate_ko","reviewer_label","reviewer_note"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in review: writer.writerow({"id":row["id"],"sentence":row["sentence"],"target":row["target"],"candidate_ko":en_to_ko(row["target"]),"reviewer_label":"","reviewer_note":""})
    (args.output/"TATOEBA_ABOUT.txt").write_text(about,encoding="utf-8")
    summary={"seed":args.seed,"original_pairs":len(pairs),"download_url":URL,
             "raw_sha256":hashlib.sha256(archive.read_bytes()).hexdigest(),
             "license":"CC BY 2.0 France; per-row original authors and sentence IDs retained",
             "source_page":"https://www.manythings.org/anki/","changes":"selected target words; synthesized wrong-keyboard corruptions; authored Korean-English contexts",
             "conflicting_inputs_removed":conflicts,
             "split_policy":"connected components of duplicate bilingual source sentences; authored template families held out",
             "limitations":["not naturally observed keyboard errors","authored context labels pending independent human review","shared target vocabulary allowed; OOV slice separately marked","source sentences can contain mistakes"],
             "splits":{s:sum(r["split"]==s for r in clean) for s in ("train","val","test")}}
    (args.output/"dataset_card.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    checksums={name:hashlib.sha256((args.output/name).read_bytes()).hexdigest() for name in ("train.jsonl","val.jsonl","test.jsonl")}
    (args.output/"split_hashes.json").write_text(json.dumps(checksums,indent=2),encoding="utf-8")
    print("Dataset frozen:",args.output)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=ROOT/"dataset")
    parser.add_argument("--seed",type=int,default=20261125)
    main(parser.parse_args())
