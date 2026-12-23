"""Validate saved final artifacts, pair collection and generation reproducibility."""
import argparse
import random
from pathlib import Path
from math_task import GROUP, TASKS, rows
from score import extract_answer, is_correct


def replay_subset(source):
    positions = sorted(random.Random(42).sample(range(len(source)), min(64, len(source))))
    return [source[i] for i in positions]


def validate_predictions(path, source):
    preds=rows(path)
    if [p.get("id") for p in preds] != [r["id"] for r in source]:
        raise ValueError(f"{path}: IDs/order mismatch")
    for p in preds:
        if set(p)!={"id","text","answer"} or not isinstance(p["text"],str):
            raise ValueError(f"{path}: bad fields for {p.get('id')}")
        if p["answer"]!=extract_answer(p["text"]):raise ValueError(f"{path}: extraction mismatch")
    return preds


def verify_training():
    train=rows("data/train.jsonl");selected={r["id"]:r for r in __import__("math_task").training_rows()}
    pairs=rows("outputs/pairs.jsonl")
    if any(p["id"] not in selected for p in pairs):raise ValueError("Pair outside train subset")
    for p in pairs:
        gold=selected[p["id"]]["answer"]
        if not is_correct(p["chosen"],gold) or is_correct(p["rejected"],gold):
            raise ValueError(f"Invalid DPO pair {p['id']}")
    audit=rows("outputs/dpo_samples.jsonl")
    if [r["id"] for r in audit] != list(selected):
        if set(r["id"] for r in audit)!=set(selected):raise ValueError("Sampling audit IDs mismatch")
    if any(len(r["solutions"])!=GROUP for r in audit):raise ValueError("Wrong DPO sample group size")
    rewards=rows("runs/grpo/rewards.jsonl", key="step")
    if len(rewards)!=TASKS*GROUP//32:raise ValueError("GRPO update count does not match generation budget")
    if sum(r["n"] for r in rewards)!=TASKS*GROUP:raise ValueError("GRPO budget differs from DPO")
    import json
    from train import validate_history
    with Path("runs/grpo/rollouts.jsonl").open(encoding="utf-8") as f:
        rollouts = [json.loads(line) for line in f if line.strip()]
    validate_history(rewards, rollouts, list(selected.values()), TASKS * GROUP // 32)
    print(f"Training data OK: {len(pairs)} pairs; {sum(r['n'] for r in rewards)} GRPO generations")


def main():
    p=argparse.ArgumentParser();p.add_argument("--training",action="store_true");p.add_argument("--replay",action="store_true");args=p.parse_args()
    test=rows("data/test_inputs.jsonl")
    base=validate_predictions("test_answers_base.jsonl",test)
    for name in ("dpo","grpo"):
        preds=validate_predictions(f"test_answers_{name}.jsonl",test)
        parsed = sum(x["answer"] is not None for x in preds)
        share = parsed / len(test)
        print(f"{name}: parsed {parsed}/{len(test)} ({share:.1%})")
        if share < .95:
            print(f"WARNING: {name} answer-format share is below the diagnostic 95% target; structural verification continues.")
        if args.replay:
            orig = {p["id"]: p["answer"] for p in preds}
            expected = replay_subset(test)
            replay = validate_predictions(f"runs/{name}/replay.jsonl", expected)
            agree=sum(orig[x["id"]] == x["answer"] for x in replay)
            if agree/len(replay)<.9:raise ValueError(f"{name}: replay agreement {agree}/{len(replay)}")
            print(name,"replay",agree,len(replay))
    if args.training:verify_training()
    print("Final prediction files passed structural checks.")

if __name__=="__main__":main()
