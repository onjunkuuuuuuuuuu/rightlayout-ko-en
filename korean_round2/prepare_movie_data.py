"""Task-adapt NSMC and Cornell movie text; sentiment labels are NOT task labels."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import zipfile

from bridge import ROOT,CONTEXT_ROOT
from shared import load_rows,TARGET_RE,normalized
from prepare_dataset import make_record,canonical
from layout import ko_to_en,en_to_ko

DOMAIN_WORDS=set("CG CGI TV SF OST BGM DVD IMAX VHS EBS KBS MBC SBS OCN BBC HBO VFX CGV LOL WOW GOOD BAD BEST FUN MOVIE FILM OK NO YES WOW OMG LOVE".lower().split())


def sha(text):return hashlib.sha256(text.encode()).hexdigest()


def read_nsmc(path):
    with path.open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f,delimiter="\t",quoting=csv.QUOTE_NONE))


def main(args):
    if args.output.exists():raise FileExistsError("출력 폴더가 이미 있습니다. 새 --output 폴더를 지정하세요.")
    raw=ROOT/"raw";rng=random.Random(args.seed)
    old={s:load_rows(CONTEXT_ROOT/"dataset"/f"{s}.jsonl") for s in ("train","val","test")}
    excluded={canonical(r[field]) for split in old.values() for r in split for field in ("sentence","corrected_sentence")}
    english=[]
    with zipfile.ZipFile(raw/"sentence_polarity.zip") as z:
        for member in ("sentence_polarity/rt-polarity.neg","sentence_polarity/rt-polarity.pos"):
            for line_no,line in enumerate(z.read(member).decode("latin-1").splitlines(),1):
                sentence=line.strip()
                if sentence and canonical(sentence) not in excluded:
                    english.append((sentence,f"{Path(member).name}:{line_no}"))
        english_readme=z.read("sentence_polarity/README.txt").decode("latin-1")
    # Dictionary is derived from the ENGLISH TRAIN partition only, never English test.
    english_vocab=Counter()
    for sentence,_ in english:
        value=int(sha(f"{args.seed}:cornell:{canonical(sentence)}")[:8],16)%100
        if value<80:english_vocab.update({m.group().lower() for m in TARGET_RE.finditer(sentence)})
    keep_words={w for w,n in english_vocab.items() if n>=3 and len(w)>=3}|DOMAIN_WORDS
    official_train=read_nsmc(raw/"nsmc_train.txt");official_test=read_nsmc(raw/"nsmc_test.txt")
    test_texts={canonical(r.get("document","")) for r in official_test}
    test_ids={r["id"] for r in official_test}
    pool=defaultdict(list);seen_sources=set();cross_official_removed=0
    for source,rows in (("official_train",official_train),("official_test",official_test)):
        for row in rows:
            sentence=row.get("document","").strip();canon=canonical(sentence)
            if not sentence or len(sentence)>250 or canon in excluded:continue
            if source=="official_train" and (canon in test_texts or row["id"] in test_ids):
                cross_official_removed+=1;continue
            if canon in seen_sources:continue
            seen_sources.add(canon)
            if source=="official_test":split="test"
            else:split="val" if int(sha(f"{args.seed}:nsmc:{canon}")[:8],16)%10==0 else "train"
            group="nsmc:"+sha(canon)[:20]
            source_id=f"nsmc:{row['id']}"
            credit="NSMC v1.0; Lucy Park/e9t; https://github.com/e9t/nsmc; original README marks CC0"
            korean=[m for m in re.finditer(r"[가-힣]+",sentence) if 1<=len(m.group())<=8]
            if korean:
                m=korean[int(sha(source_id)[:8],16)%len(korean)]
                keys=ko_to_en(m.group())
                if len(keys)<=30:
                    corrupted=sentence[:m.start()]+keys+sentence[m.end():]
                    adapted=make_record(corrupted,m.start(),m.start()+len(keys),m.group(),1,split,group,"nsmc_korean_corrupted",credit,source_id)
                    adapted["annotation_status"]="source-derived synthetic keyboard corruption; original sentiment label ignored"
                    pool[(split,"nsmc_korean_corrupted")].append(adapted)
            if re.search(r"[가-힣]",sentence):
                candidates=[m for m in TARGET_RE.finditer(sentence) if 2<=len(m.group())<=18
                            and m.group().lower() in keep_words]
                if candidates:
                    m=candidates[int(sha(source_id+":english")[:8],16)%len(candidates)]
                    r=make_record(sentence,m.start(),m.end(),m.group(),0,split,group,"nsmc_english_keep",credit,source_id)
                    r["annotation_status"]="weak keep label from English-train document frequency or movie acronym allowlist; human review pending"
                    pool[(split,"nsmc_english_keep")].append(r)
    seen_english=set()
    for sentence,source_id in english:
        canon=canonical(sentence)
        if canon in seen_english:continue
        seen_english.add(canon)
        number=int(sha(f"{args.seed}:cornell:{canon}")[:8],16)%100
        split="train" if number<80 else "val" if number<90 else "test"
        matches=[m for m in TARGET_RE.finditer(sentence) if 2<=len(m.group())<=18]
        if not matches:continue
        m=matches[int(sha(source_id)[:8],16)%len(matches)]
        adapted=make_record(sentence,m.start(),m.end(),m.group(),0,split,
              "cornell:"+sha(canon)[:20],"cornell_english_keep",
              "Bo Pang and Lillian Lee 2005; Sentence Polarity v1.0; NLTK distribution CC BY 4.0; original movie review authors retain rights",source_id)
        adapted["annotation_status"]="source-language-derived keep label; original sentiment label ignored"
        pool[(split,"cornell_english_keep")].append(adapted)
    budgets={"train":{"nsmc_korean_corrupted":6000,"nsmc_english_keep":4000,"cornell_english_keep":6000},
             "val":{"nsmc_korean_corrupted":1000,"nsmc_english_keep":600,"cornell_english_keep":800},
             "test":{"nsmc_korean_corrupted":1500,"nsmc_english_keep":1500,"cornell_english_keep":1200}}
    fresh=[]
    available={}
    for (split,kind),rows in sorted(pool.items()):
        available[f"{split}/{kind}"]=len(rows)
        rng.shuffle(rows);fresh.extend(rows[:budgets[split][kind]])
    # Prior train/val are retained for rehearsal; prior TEST is never added here.
    result={"train":old["train"][:],"val":old["val"][:],"test":[]}
    seen_inputs={s:{(normalized(r["sentence"]),r["target_start"],r["target_end"]) for r in result[s]} for s in result}
    for row in fresh:
        key=(normalized(row["sentence"]),row["target_start"],row["target_end"])
        if any(key in keys for keys in seen_inputs.values()):continue
        seen_inputs[row["split"]].add(key);result[row["split"]].append(row)
    args.output.mkdir(parents=True)
    round2_targets={r["target"].casefold() for r in result["train"]}
    for rows in result.values():
        for row in rows:
            if "target_seen_in_new_training" in row:
                row["target_seen_in_round1_training"]=row.pop("target_seen_in_new_training")
            row["target_seen_in_round2_training"]=row["target"].casefold() in round2_targets
    counts={}
    for split,rows in result.items():
        rows.sort(key=lambda r:r["id"])
        with (args.output/f"{split}.jsonl").open("w",encoding="utf-8") as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
        counts[split]={"n":len(rows),"by_kind":dict(Counter(r["source_kind"] for r in rows)),"by_label":dict(Counter(r["label"] for r in rows))}
        print(split,json.dumps(counts[split],ensure_ascii=False),flush=True)
    (args.output/"CORNELL_README.txt").write_text(english_readme,encoding="utf-8")
    manifest={name:hashlib.sha256((args.output/name).read_bytes()).hexdigest() for name in ("train.jsonl","val.jsonl","test.jsonl")}
    (args.output/"split_hashes.json").write_text(json.dumps(manifest,indent=2))
    card={"date_kst":"2026-11-25","seed":args.seed,"counts":counts,"available_before_sampling":available,
          "raw_sources":{"nsmc_train_reviews":len(official_train),"nsmc_test_reviews":len(official_test),"cornell_snippets":10662},
          "official_nsmc_train_test_overlap_removed":cross_official_removed,
          "english_dictionary":"document frequency >=3 in Cornell TRAIN only, plus disclosed film acronym allowlist",
          "dictionary_allowlist":sorted(DOMAIN_WORDS),"prior_test_in_training":False,
          "prior_test_usage":"later regression diagnostic only; not independent final evaluation after earlier failure analysis",
          "fresh_test":"only NSMC official test and hash-held-out Cornell source sentences; frozen before new training",
          "limitations":["original sentiment labels ignored; keyboard labels task-adapted automatically","NSMC native-English keep labels are weak and unreviewed","positive keyboard errors synthesized from Korean spans","Cornell sentence-disjoint, not movie-disjoint; no movie IDs","new training includes prior train/val only in their original roles","single seed; no proven population-level superiority"],
          "source_urls":["https://github.com/e9t/nsmc","https://www.cs.cornell.edu/people/pabo/movie-review-data/","https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/sentence_polarity.xml"]}
    (args.output/"dataset_card.json").write_text(json.dumps(card,ensure_ascii=False,indent=2),encoding="utf-8")
    # Review includes real mixed English and synthetic corruptions, with gold hidden.
    review=[];review_rng=random.Random(args.seed+1)
    for kind in ("nsmc_english_keep","nsmc_korean_corrupted","cornell_english_keep"):
        eligible=[r for r in result["test"] if r["source_kind"]==kind]
        review.extend(review_rng.sample(eligible,min(30,len(eligible))))
    review_rng.shuffle(review)
    with (args.output/"human_review_90.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","sentence","target","candidate_ko","reviewer_label","reviewer_note"]);writer.writeheader()
        for r in review:writer.writerow({"id":r["id"],"sentence":r["sentence"],"target":r["target"],"candidate_ko":en_to_ko(r["target"]),"reviewer_label":"","reviewer_note":""})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=ROOT/"dataset")
    parser.add_argument("--seed",type=int,default=20261125);main(parser.parse_args())
