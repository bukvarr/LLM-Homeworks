"""Collect four sampled base-model answers per train task and construct verified DPO pairs."""
import argparse
import json
import time
from collections import Counter
from pathlib import Path
from math_task import GROUP, LIMIT, MODEL, REVISION, SEED, TASKS, TEMPERATURE, TOP_P, load_model, load_tokenizer, save_json, training_rows, write_jsonl
from predict import STYLE_NOTE

SAMPLES = Path("outputs/dpo_samples.jsonl")
PAIRS = Path("outputs/pairs.jsonl")
SMOKE_TASKS = 32


def sample_groups(model, tokenizer, data, batch_size=8, offset=0):
    """Generate fixed-size sampled groups, preserving each task's original position."""
    import torch
    from math_task import prompt
    prompts = [prompt(tokenizer, r["question"] + STYLE_NOTE, extra_examples=True) for r in data]
    token_ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    started = time.perf_counter()
    for start in range(0, len(data), batch_size):
        batch = tokenizer.pad({"input_ids": token_ids[start:start+batch_size]}, padding=True,
                              pad_to_multiple_of=8, return_tensors="pt").to(model.device)
        # A batch-local seed makes interrupted and uninterrupted collection agree.
        torch.manual_seed(SEED + offset + start)
        with torch.inference_mode():
            output = model.generate(**batch, max_new_tokens=LIMIT, do_sample=True, num_beams=1,
                num_return_sequences=GROUP, temperature=TEMPERATURE, top_p=TOP_P, top_k=0,
                use_cache=True, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id])
        suffix = output[:, batch["input_ids"].shape[1]:].cpu()
        texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        lengths = ((suffix != tokenizer.pad_token_id) & (suffix != tokenizer.eos_token_id)).sum(1).tolist()
        groups = []
        for i in range(len(data[start:start+batch_size])):
            sl = slice(i*GROUP, (i+1)*GROUP)
            groups.append(list(zip(texts[sl], map(int, lengths[sl]))))
        yield start, groups
        print(f"sampled {min(start+batch_size,len(data))}/{len(data)} tasks; {time.perf_counter()-started:.1f}s",flush=True)


def select_pair(group, answer):
    from score import is_correct
    chosen = next((text for text, _ in group if is_correct(text, answer)), None)
    rejected = next((text for text, _ in group if not is_correct(text, answer)), None)
    if chosen is None or rejected is None:
        return None
    return {"chosen": chosen, "rejected": rejected}


def build_pairs(data, samples):
    from score import is_correct
    if [r["id"] for r in data] != [s["id"] for s in samples]:
        raise ValueError("Sampling order/IDs differ from train subset")
    histogram, pairs = Counter(), []
    for row, sample in zip(data, samples):
        group = sample["solutions"]
        if len(group) != GROUP:
            raise ValueError(f"{row['id']}: expected {GROUP} candidates")
        correct = sum(is_correct(x["text"], row["answer"]) for x in group)
        histogram[correct] += 1
        pair = select_pair([(x["text"], x["length"]) for x in group], row["answer"])
        if pair:
            pairs.append({"id": row["id"], **pair})
    return pairs, dict(sorted(histogram.items()))


def main(batch_size=8, smoke=False):
    root = Path("smoke" if smoke else ".")
    data = training_rows(SMOKE_TASKS if smoke else TASKS)
    checkpoint = root / "runs/collection_progress.json"
    settings = {"model": MODEL, "revision": REVISION, "ids": [r["id"] for r in data],
                "seed": SEED, "batch_size": batch_size, "group_size": GROUP,
                "limit": LIMIT, "temperature": TEMPERATURE, "top_p": TOP_P,
                "style_note": STYLE_NOTE}
    state = {"settings": settings, "samples": [], "seconds": 0., "peak_gib": 0.}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["settings"] != settings:
            raise ValueError(f"{checkpoint}: cannot resume with different sampling settings")
    samples = state["samples"]
    offset = len(samples)
    if offset > len(data) or (offset != len(data) and offset % batch_size):
        raise ValueError("Sampling checkpoint is not a complete batch prefix")
    if [s["id"] for s in samples] != settings["ids"][:offset]:
        raise ValueError("Sampling checkpoint does not match the selected task prefix")
    if offset < len(data):
        import torch
        torch.cuda.reset_peak_memory_stats()
        model, tokenizer = load_model(), load_tokenizer()
        started = time.perf_counter()
        prior_seconds = state["seconds"]
        for start, groups in sample_groups(model, tokenizer, data[offset:], batch_size, offset):
            batch = data[offset+start:offset+start+len(groups)]
            samples.extend({"id": row["id"], "solutions": [{"text": text, "length": length} for text,length in group]}
                           for row,group in zip(batch,groups))
            state["seconds"] = prior_seconds + time.perf_counter()-started
            state["peak_gib"] = max(state["peak_gib"], torch.cuda.max_memory_allocated()/2**30)
            save_json(checkpoint, state)
    pairs, histogram = build_pairs(data, samples)
    if not pairs:
        raise RuntimeError(f"No mixed groups in {checkpoint}; DPO requires at least one preference pair")
    write_jsonl(root / SAMPLES, samples)
    write_jsonl(root / PAIRS, pairs)
    audit = {"tasks": len(data), "group_size": GROUP, "generations": len(data)*GROUP,
             "seed": SEED, "temperature": TEMPERATURE, "top_p": TOP_P,
             "batch_size": batch_size, "pairs": len(pairs), "groups_by_number_correct": histogram,
             "minutes": state["seconds"]/60, "peak_gib": state["peak_gib"]}
    save_json(root / "runs/collection.json", audit)
    print(audit, flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if not 1 <= args.batch_size <= 8:
        parser.error("--batch-size must be between 1 and 8")
    main(args.batch_size, args.smoke)
