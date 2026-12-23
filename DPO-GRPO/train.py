"""Train independent DPO/GRPO LoRA adapters from the same pinned base."""
import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

from collect_pairs import PAIRS, SMOKE_TASKS
from math_task import (GROUP, LIMIT, MODEL, REVISION, SEED, TASKS, TEMPERATURE, TOP_P,
                       load_model, load_tokenizer, prompt, rows, save_json, training_rows, write_jsonl)
from predict import STYLE_NOTE

DPO_BETA = {"dpo": 0.1, "dpo_beta": 0.3}
GROUP_ROLLOUTS = 32
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                  "in_proj_a", "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"]


def peft_config():
    from peft import LoraConfig
    return LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=TARGET_MODULES,
                      lora_dropout=0.0, bias="none")


def task_prompt(tokenizer, row):
    return prompt(tokenizer, row["question"] + STYLE_NOTE, extra_examples=True)


def make_dpo_dataset(tokenizer, problems, pairs_path=PAIRS):
    from datasets import Dataset
    from score import is_correct

    by_id = {row["id"]: row for row in problems}
    out = []
    for pair in rows(pairs_path):
        row = by_id.get(pair["id"])
        if row is None:
            raise ValueError(f"Pair is outside selected train subset: {pair['id']}")
        if not is_correct(pair["chosen"], row["answer"]) or is_correct(pair["rejected"], row["answer"]):
            raise ValueError(f"Bad preference labels: {row['id']}")
        out.append({"prompt": task_prompt(tokenizer, row), "chosen": pair["chosen"], "rejected": pair["rejected"]})
    return Dataset.from_list(out)


def make_grpo_dataset(tokenizer, problems):
    from datasets import Dataset
    return Dataset.from_list([{"task_id": row["id"], "prompt": task_prompt(tokenizer, row),
                               "answer": str(row["answer"])} for row in problems])


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def load_json(path):
    return json.loads(read_json(path))


def json_metrics(value):
    """Use null for undefined logging diagnostics, never for the training loss."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_metrics(item) for item in value]
    return value


def read_recovery(path, signature):
    path = Path(path)
    state = load_json(path / "recovery.json")
    step = load_json(path / "trainer_state.json")["global_step"]
    if state["signature"] != signature or state["step"] != step:
        raise ValueError(f"{path}: checkpoint does not match this run")
    return state


def validate_history(rewards, rollouts, problems, steps):
    expected_ids = {row["id"] for row in problems}
    ids = []
    if len(rewards) != steps or len(rollouts) != steps * GROUP_ROLLOUTS:
        raise ValueError("GRPO reward/rollout history does not match checkpoint step")
    for step, item in enumerate(rewards, start=1):
        batch = rollouts[(step-1)*GROUP_ROLLOUTS:step*GROUP_ROLLOUTS]
        counts = Counter(r["task_id"] for r in batch)
        values = [r["reward"] for r in batch]
        if (item["step"] != step or item["n"] != GROUP_ROLLOUTS
                or set(counts.values()) != {GROUP} or list(counts) != item["task_ids"]
                or any(r["step"] != step for r in batch) or any(v not in (0., 1.) for v in values)
                or item["reward"] != sum(values)/GROUP_ROLLOUTS
                or not 0 <= item["formatted"] <= GROUP_ROLLOUTS):
            raise ValueError(f"Malformed GRPO history at step {step}")
        ids.extend(counts)
    if len(set(ids)) != len(ids) or set(ids) - expected_ids:
        raise ValueError("GRPO sampled duplicate or unselected training IDs")
    if steps * GROUP_ROLLOUTS == len(problems) * GROUP and set(ids) != expected_ids:
        raise ValueError("GRPO did not cover the selected train subset exactly once")


def train(name, problems, output, root=Path('.'), smoke=False, resume=None):
    import torch
    from transformers import TrainerCallback, set_seed
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer

    output, root = Path(output), Path(root)
    grpo = name == "grpo"
    signature = {"name": name, "smoke": smoke, "model": MODEL, "revision": REVISION,
                 "ids": [row["id"] for row in problems], "style_note": STYLE_NOTE}
    if not grpo:
        pairs_path = root / PAIRS
        signature["pairs_sha256"] = hashlib.sha256(pairs_path.read_bytes()).hexdigest()
    if (output / "training.json").exists():
        finished = load_json(output / "training.json")
        if resume or finished.get("signature") != signature or not all(
            (output / file).is_file() for file in ("adapter_config.json", "adapter_model.safetensors")
        ):
            raise ValueError(f"{output}: existing final metadata does not match this run")
        print(f"{name}: completed adapter already exists at {output}", flush=True)
        return finished

    if not resume:
        checkpoints = sorted(output.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
        resume = next((p for p in checkpoints if (p / "recovery.json").is_file()), None)
        if checkpoints and not resume:
            raise ValueError(f"{output}: no complete recovery checkpoint; move the incomplete output aside")
    recovery = read_recovery(resume, signature) if resume else {}
    rewards, rollouts = recovery.get("rewards", []), recovery.get("rollouts", [])
    if grpo:
        validate_history(rewards, rollouts, problems, recovery.get("step", 0))

    if torch.cuda.device_count() != 1:
        raise RuntimeError("This single-device configuration requires exactly one visible CUDA GPU")
    set_seed(SEED)
    torch.cuda.reset_peak_memory_stats()
    tokenizer = load_tokenizer()
    model = load_model(training=True)
    config = dict(output_dir=str(output), num_train_epochs=1, seed=SEED, data_seed=SEED,
                  fp16=True, bf16=False, gradient_checkpointing=False, warmup_steps=0 if smoke else 4,
                  lr_scheduler_type="cosine", max_grad_norm=1., weight_decay=0., logging_steps=1,
                  save_strategy="steps", save_steps=1 if smoke else 8, save_total_limit=2, report_to="none",
                  optim="adamw_torch_fused", remove_unused_columns=False)
    if grpo:
        if len(problems)*GROUP % GROUP_ROLLOUTS:
            raise ValueError("GRPO task count does not produce complete generation batches")
        config.update(max_steps=len(problems)*GROUP//GROUP_ROLLOUTS)
    else:
        config.update(max_steps=1 if smoke else -1)

    class RecoveryLog(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            if grpo:
                validate_history(rewards, rollouts, problems, state.global_step)
            checkpoint = output / f"checkpoint-{state.global_step}"
            save_json(checkpoint / "recovery.json", {
                "signature": signature, "step": state.global_step, "rewards": rewards, "rollouts": rollouts,
                "seconds": total_seconds(), "peak_gib": peak_gib(),
            })

    if grpo:
        from score import extract_answer, is_correct

        def numeric_reward(completions, answer, task_id, trainer_state, **kwargs):
            if len(completions) != GROUP_ROLLOUTS or not len(completions) == len(answer) == len(task_id):
                raise ValueError(f"Expected {GROUP_ROLLOUTS} completions/update, got {len(completions)}")
            counts = Counter(task_id)
            if set(counts.values()) != {GROUP}:
                raise ValueError(f"Incorrect GRPO group sizes: {counts}")
            step = trainer_state.global_step + 1
            if step != len(rewards) + 1:
                raise ValueError(f"Unexpected GRPO sampling step {step}")
            values = [float(is_correct(text, gold)) for text, gold in zip(completions, answer)]
            rewards.append({"step": step, "reward": sum(values)/len(values), "n": len(values),
                            "formatted": sum(extract_answer(t) is not None for t in completions),
                            "task_ids": list(counts)})
            rollouts.extend({"step": step, "task_id": uid, "text": text, "reward": value}
                            for uid, text, value in zip(task_id, completions, values))
            return values

        class T4GRPOTrainer(GRPOTrainer):
            def _generate_single_turn(self, *args, **kwargs):
                with torch.autocast("cuda", dtype=torch.float16):
                    return super()._generate_single_turn(*args, **kwargs)

        data = make_grpo_dataset(tokenizer, problems)
        args = GRPOConfig(**config, per_device_train_batch_size=2, gradient_accumulation_steps=16,
            learning_rate=1e-5, generation_batch_size=GROUP_ROLLOUTS, num_generations=GROUP,
            num_iterations=1, max_completion_length=LIMIT, loss_type="grpo", scale_rewards="group", beta=0.,
            temperature=TEMPERATURE, top_p=TOP_P, top_k=0, generation_kwargs={"use_cache": True})
        trainer = T4GRPOTrainer(model=model, args=args, processing_class=tokenizer,
            reward_funcs=[numeric_reward], train_dataset=data, peft_config=peft_config(), callbacks=[RecoveryLog()])
        generations = len(problems)*GROUP
    else:
        data = make_dpo_dataset(tokenizer, problems, root / PAIRS)
        collection = load_json(root / "runs/collection.json")
        generations = collection["generations"]
        if collection["pairs"] != len(data) or generations != len(problems)*GROUP:
            raise ValueError("DPO collection counts do not match the chosen training subset")
        args = DPOConfig(**config, per_device_train_batch_size=1, gradient_accumulation_steps=4,
            learning_rate=1.5e-5, beta=DPO_BETA[name], loss_type=["sigmoid"], max_length=1024,
            precompute_ref_log_probs=False)
        trainer = DPOTrainer(model=model, args=args, processing_class=tokenizer,
            peft_config=peft_config(), train_dataset=data, callbacks=[RecoveryLog()])

    params = {n: p for n, p in trainer.model.named_parameters() if p.requires_grad}
    if not params or any("lora_" not in n for n in params):
        raise RuntimeError(f"{name}: expected only LoRA trainable parameters")
    # LoRA B starts at zero. A nonzero B distinguishes a trained adapter from an untouched one,
    # including a recovered run whose final checkpoint is already at the target step.
    scaler = trainer.accelerator.scaler
    if scaler is not None and not resume:
        scaler.scale(torch.ones((), device="cuda"))
        scaler.update(new_scale=128. if name == "dpo" else 16.)
    torch.cuda.synchronize()
    started = time.perf_counter()

    def total_seconds():
        return recovery.get("seconds", 0.) + time.perf_counter() - started

    def peak_gib():
        return max(recovery.get("peak_gib", 0.), torch.cuda.max_memory_allocated()/2**30)

    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    history = trainer.state.log_history
    if resume and trainer.state.global_step == recovery['step']:
        # A completed checkpoint can be resumed solely to finalize artifacts.
        # The zero-step Trainer summary is not a measurement of that run.
        history = load_json(Path(resume) / 'trainer_state.json')['log_history']
    if trainer.state.global_step <= 0 or trainer.state.global_step != trainer.state.max_steps:
        raise RuntimeError(f"{name}: incomplete training: {trainer.state.global_step}/{trainer.state.max_steps} steps")
    torch.cuda.synchronize()
    elapsed = total_seconds()
    if not all(torch.isfinite(p).all().item() for p in params.values()):
        raise RuntimeError(f"{name}: non-finite LoRA weights")
    if not any(torch.count_nonzero(p).item() for n, p in params.items() if "lora_B" in n):
        raise RuntimeError(f"{name}: LoRA B remained zero; no effective update occurred")
    if any(not math.isfinite(item[key]) for item in history for key in ('loss', 'train_loss') if key in item):
        raise RuntimeError(f"{name}: non-finite loss in training history")
    if grpo:
        validate_history(rewards, rollouts, problems, config["max_steps"])
        write_jsonl(root / "runs/grpo/rewards.jsonl", rewards)
        write_jsonl(root / "runs/grpo/rollouts.jsonl", rollouts)
    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
    info = {"name": name, "method": "GRPO" if grpo else "DPO", "generations": generations,
            "trainable_params": sum(p.numel() for p in params.values()), "train_minutes": elapsed/60,
            "peak_gib": peak_gib(), "steps": trainer.state.global_step, "history": json_metrics(history),
            "model": MODEL, "revision": REVISION, "signature": signature}
    if not grpo:
        info.update(beta=DPO_BETA[name], pairs=len(data))
    save_json(output / "training.json", info)
    print({k: v for k, v in info.items() if k not in ("history", "signature")}, flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["dpo", "dpo_beta", "grpo"])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke and args.output:
        parser.error("--smoke always writes under smoke/; do not pass --output")
    root = Path("smoke" if args.smoke else ".")
    problems = training_rows(SMOKE_TASKS if args.smoke else TASKS)
    if args.smoke and args.method == "grpo":
        problems = problems[:GROUP_ROLLOUTS//GROUP]
    train(args.method, problems, args.output or root / "adapters" / args.method,
          root, args.smoke, args.resume)


if __name__ == "__main__":
    main()
