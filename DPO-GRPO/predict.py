"""Deterministic inference used identically for baseline, DPO and GRPO."""
import argparse
import time
from pathlib import Path
from math_task import load_model, load_tokenizer, prompt, rows, save_json, write_jsonl

STYLE_NOTE = "\nUse short calculations, at most five lines of math, then a separate line with #### and the final number. No extra explanation."


def generate(model, tokenizer, data, batch_size=32):
    import torch
    prompts = [prompt(tokenizer, row["question"] + STYLE_NOTE, extra_examples=True) for row in data]
    ids = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    started = time.perf_counter()
    for start in range(0, len(data), batch_size):
        batch_ids = ids[start:start + batch_size]
        batch = tokenizer.pad({"input_ids": batch_ids}, padding=True, pad_to_multiple_of=8,
                              return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**batch, max_new_tokens=256, do_sample=False, num_beams=1,
                                 use_cache=True, pad_token_id=tokenizer.pad_token_id,
                                 eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id])
        suffix = out[:, batch["input_ids"].shape[1]:].cpu()
        texts = tokenizer.batch_decode(suffix, skip_special_tokens=True)
        lengths = ((suffix != tokenizer.pad_token_id) & (suffix != tokenizer.eos_token_id)).sum(1).tolist()
        yield start, texts, lengths
        print(f"{min(len(data), start + len(texts))}/{len(data)} {time.perf_counter()-started:.1f}s", flush=True)


def predict(model, tokenizer, data, output, batch_size=32, stats_path=None):
    from score import extract_answer
    import torch
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    predictions, lengths = [], {}
    for start, texts, counts in generate(model, tokenizer, data, batch_size):
        for offset, (text, count) in enumerate(zip(texts, counts)):
            row = data[start + offset]
            predictions.append({"id": row["id"], "text": text, "answer": extract_answer(text)})
            lengths[row["id"]] = int(count)
    write_jsonl(output, predictions)
    stats = {"seconds": time.perf_counter()-started, "batch_size": batch_size,
             "style": "compact", "peak_gib": torch.cuda.max_memory_allocated()/2**30,
             "parsed": sum(row["answer"] is not None for row in predictions),
             "n": len(predictions), "mean_tokens": sum(lengths.values())/max(1, len(lengths)),
             "tokens": lengths}
    print(output, stats, flush=True)
    if stats_path:
        save_json(stats_path, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    data = rows(args.input)
    tokenizer = load_tokenizer()
    predict(load_model(args.adapter), tokenizer, data, args.output, args.batch_size, args.stats)


if __name__ == "__main__":
    main()
