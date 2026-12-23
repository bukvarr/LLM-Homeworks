"""Shared prompt, deterministic train subset, model loader and file helpers for HW4."""
import json
import random
import os
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

MODEL = "Qwen/Qwen3.5-0.8B"
REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "data/train.jsonl"
SEED = 42
TASKS = 512
GROUP = 4
LIMIT = 256
TEMPERATURE = 0.9
TOP_P = 0.95
EXAMPLE_ID = "tr_0002"
SYSTEM = ("Solve the math word problem step by step. Write short labeled calculations, "
          "one per line, in plain text. No LaTeX. End with a separate line: #### followed "
          "by the final number only. Do not write anything after the number.")


DEMO_IDS = {EXAMPLE_ID, "tr_0006", "tr_0028"}


@contextmanager
def atomic_open(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": "\n"}
    with tempfile.NamedTemporaryFile(mode="wb" if binary else "w", dir=path.parent,
                                     prefix=f".{path.name}.", delete=False, **options) as f:
        temp = Path(f.name)
        try:
            yield f
            f.flush()
            os.fsync(f.fileno())
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def rows(path, *, key="id"):
    with Path(path).open(encoding="utf-8") as f:
        data = [json.loads(line) for line in f if line.strip()]
    if not data or any(not isinstance(r, dict) or key not in r for r in data) or len({r[key] for r in data}) != len(data):
        raise ValueError(f"{path}: empty input or missing/duplicate {key}")
    return data


def write_jsonl(path, records):
    path = Path(path)
    with atomic_open(path) as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def save_json(path, value):
    path = Path(path)
    with atomic_open(path) as f:
        f.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@lru_cache(maxsize=3)
def example_question(uid=EXAMPLE_ID):
    for row in rows(TRAIN):
        if row["id"] == uid:
            return row["question"]
    raise ValueError(f"Missing train example {uid}")


def training_rows(count=TASKS):
    if not 1 <= count <= 1000 - len(DEMO_IDS):
        raise ValueError("Sampled tasks plus demonstrations must fit the 1000-task budget")
    pool = [r for r in rows(TRAIN) if r["id"] not in DEMO_IDS]
    return random.Random(SEED).sample(pool, count)


def prompt(tokenizer, question, extra_examples=False, labels=False):
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": example_question()},
        {"role": "assistant", "content": "Mountain Dew: 6 * 12 = 72 oz\nTotal: 72 + 28 + 40 = 140 oz\nServings: 140 / 10 = 14\n#### 14"},
    ]
    if extra_examples:
        if labels:
            flowers = "Pansies: 5 * 2.50 = 12.50 dollars\nPetunias: 5 * 1 = 5 dollars\nSubtotal: 12.50 + 12.50 + 5 = 30 dollars\nDiscount: 30 * 0.10 = 3 dollars\nPrice: 30 - 3 = 27 dollars\nChange: 50 - 27 = 23 dollars\n#### 23"
            pages = "Lucy: 40 + 20 = 60 pages per hour\nCarter: 60 / 2 = 30 pages per hour\n#### 30"
        else:
            flowers = "The pansies cost 5 * 2.50 = 12.50 dollars.\nThe petunias cost 5 * 1 = 5 dollars.\nThe total before discount is 12.50 + 12.50 + 5 = 30 dollars.\nThe discount is 30 * 0.10 = 3 dollars.\nSimon pays 30 - 3 = 27 dollars.\nChange: 50 - 27 = 23 dollars.\n#### 23"
            pages = "Lucy reads 40 + 20 = 60 pages per hour.\nCarter reads 60 / 2 = 30 pages per hour.\n#### 30"
        for uid, solution in (("tr_0006", flowers), ("tr_0028", pages)):
            messages.extend([{"role": "user", "content": example_question(uid)},
                             {"role": "assistant", "content": solution}])
    messages.append({"role": "user", "content": question})
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False, add_generation_prompt=True)


def load_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")


def load_model(adapter="none", training=False):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, device_map={"": 0},
        dtype=torch.float32 if training else torch.float16,
    )
    if training:
        return model
    if str(adapter) != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()
