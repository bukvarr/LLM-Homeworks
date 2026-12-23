"""Recompute metrics and auditable experiment table from saved predictions and training logs."""
import argparse
import csv
import json
from pathlib import Path
from math_task import GROUP, TASKS, rows, save_json
from score import compare, extract_answer, score

NAMES=("base","dpo","dpo_beta","grpo")
METHOD={"base":"base","dpo":"DPO","dpo_beta":"DPO","grpo":"GRPO"}
FIELDS=("name","method","generations","train_minutes","dev_accuracy","mean_answer_tokens")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate(preds, source):
    if [p.get("id") for p in preds] != [r["id"] for r in source]:
        raise ValueError("Prediction IDs/order do not match input")
    for p in preds:
        if set(p)!={"id","text","answer"} or not isinstance(p["text"],str):
            raise ValueError(f"Bad prediction record: {p.get('id')}")
        if p["answer"] != extract_answer(p["text"]):
            raise ValueError(f"Extracted answer differs from text: {p['id']}")


def check_stats(preds, stats):
    tokens=stats["tokens"]
    if set(tokens)!={p["id"] for p in preds} or stats["n"]!=len(preds):
        raise ValueError("Stats IDs/count differ from predictions")
    if stats["parsed"]!=sum(p["answer"] is not None for p in preds):
        raise ValueError("Stats parsed count mismatch")
    if not all(isinstance(x,int) and 0<=x<=256 for x in tokens.values()):
        raise ValueError("Invalid generation lengths")
    mean=sum(tokens.values())/len(tokens)
    if abs(mean-stats["mean_tokens"])>1e-6:
        raise ValueError("Mean generation length mismatch")
    return mean


def main(dev_only=False):
    dev=rows("data/dev.jsonl"); test=rows("data/test_inputs.jsonl")
    metrics={}; table=[]; diagnostics={}; settings=set()
    collection=read_json("runs/collection.json")
    expected=TASKS*GROUP
    if collection["generations"]!=expected:
        raise ValueError("DPO generation budget mismatch")
    counts = {int(k): v for k, v in collection["groups_by_number_correct"].items()}
    if (any(not 0 <= k <= GROUP or type(v) is not int or v < 0 for k, v in counts.items())
            or sum(counts.values()) != TASKS
            or sum(counts.get(k, 0) for k in range(1, GROUP)) != len(rows("outputs/pairs.jsonl"))):
        raise ValueError("Invalid pair collection histogram")
    for name in NAMES:
        folder=Path("runs")/name
        pred=rows(folder/"dev.jsonl");validate(pred,dev)
        metrics[name]=score(pred,dev)
        stats=read_json(folder/"dev_stats.json");mean=check_stats(pred,stats)
        settings.add((stats["style"],stats["batch_size"]))
        training={} if name=="base" else read_json(Path("adapters")/name/"training.json")
        if training and training["generations"]!=expected:
            raise ValueError(f"{name} budget differs: {training['generations']}")
        table.append({"name":name,"method":METHOD[name],"generations":training.get("generations",0),
            "train_minutes":round(training.get("train_minutes",0),4),
            "dev_accuracy":round(metrics[name]["accuracy"],6),"mean_answer_tokens":round(mean,3)})
        diagnostics[name]={"dev_correct":sum(metrics[name]["correct"].values()),
                           "dev_n":len(dev),"dev_parsed":stats["parsed"]}
        if name!="base":diagnostics[name]["vs_base"]=compare(metrics[name],metrics["base"])
        if not dev_only and name!="dpo_beta":
            test_preds=rows(f"test_answers_{name}.jsonl");validate(test_preds,test)
            test_stats=read_json(folder/"test_stats.json");check_stats(test_preds,test_stats)
            settings.add((test_stats["style"],test_stats["batch_size"]))
            parsed=sum(p["answer"] is not None for p in test_preds)
            diagnostics[name]["test_parsed"] = parsed
            diagnostics[name]["test_n"] = len(test)
            diagnostics[name]["test_format_pass"] = parsed >= .95 * len(test)
    if len(settings)!=1:raise ValueError(f"Unequal inference settings: {settings}")
    diagnostics["settings"]={"style":next(iter(settings))[0],"batch_size":next(iter(settings))[1]}
    diagnostics["grpo_vs_dpo"]=compare(metrics["grpo"],metrics["dpo"])
    diagnostics["dpo_vs_beta"]=compare(metrics["dpo"],metrics["dpo_beta"])
    save_json("runs/evaluation.json",diagnostics)
    with open("experiments.csv","w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS,lineterminator="\n");writer.writeheader();writer.writerows(table)
    print(diagnostics)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--dev-only",action="store_true");main(p.parse_args().dev_only)
