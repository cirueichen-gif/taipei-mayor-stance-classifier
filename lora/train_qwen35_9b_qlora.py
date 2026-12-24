#!/usr/bin/env python3
"""Colab 用 4-bit QLoRA：以 lora.md 的結構化語料微調 Qwen/Qwen3.5-9B。

依指示這支腳本不會自動啟動；要有人明確執行才會下載權重與開始訓練。
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import re
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

HERE = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--data-dir", default=str(HERE / "data"))
    parser.add_argument("--output-dir", default=str(HERE / "output" / "qwen35_9b_lora"))
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--max-length", type=int, default=1536)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--no-epoch-benchmark", action="store_true")
    parser.add_argument("--save-steps", type=int, default=25)
    parser.add_argument("--resume-from-checkpoint", default="auto")
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def render_chat(tokenizer, messages: list[dict], add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def encode_example(tokenizer, row: dict, max_length: int) -> dict | None:
    messages = row["messages"]
    full_text = render_chat(tokenizer, messages, add_generation_prompt=False)
    prompt_text = render_chat(tokenizer, messages[:-1], add_generation_prompt=True)
    full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
    common = 0
    while (
        common < min(len(full_ids), len(prompt_ids))
        and full_ids[common] == prompt_ids[common]
    ):
        common += 1
    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
    labels = list(full_ids)
    prompt_len = min(common, len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    if not any(label != -100 for label in labels):
        return None
    return {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }


class CausalCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict]) -> dict:
        max_len = max(len(feature["input_ids"]) for feature in features)
        input_ids, attention_mask, labels = [], [], []
        for feature in features:
            pad_len = max_len - len(feature["input_ids"])
            input_ids.append(feature["input_ids"] + [self.pad_token_id] * pad_len)
            attention_mask.append(feature["attention_mask"] + [0] * pad_len)
            labels.append(feature["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def filtered_kwargs(cls, kwargs: dict) -> dict:
    params = inspect.signature(cls.__init__).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def prepare_kbit_model_low_memory(model):
    """T4 專用：不把 embedding／lm_head 等大權重從 fp16 升成 fp32。"""
    for param in model.parameters():
        param.requires_grad = False
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    elif hasattr(model, "gradient_checkpointing_enable"):
        try:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        except TypeError:
            model.gradient_checkpointing_enable()
    return model


def parse_model_label(text: str) -> str | None:
    raw = text.strip()
    candidates = [raw]
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(parsed, dict):
            continue
        green = parsed.get("green_score")
        blue = parsed.get("blue_score")
        try:
            green, blue = float(green), float(blue)
            if green > blue:
                return "綠"
            if blue > green:
                return "藍"
            return "中立"
        except (TypeError, ValueError):
            pass
        ans = str(parsed.get("ans", "")).strip().upper()
        if ans in ("A", "1", "綠", "GREEN"):
            return "綠"
        if ans in ("B", "0", "藍", "BLUE"):
            return "藍"
        if ans in ("中立", "NEUTRAL", "N", "無法判定"):
            return "中立"
    green_match = re.search(r'"green_score"\s*:\s*([0-9.]+)', raw)
    blue_match = re.search(r'"blue_score"\s*:\s*([0-9.]+)', raw)
    if green_match and blue_match:
        green, blue = float(green_match.group(1)), float(blue_match.group(1))
        if green > blue:
            return "綠"
        if blue > green:
            return "藍"
        return "中立"
    return None


def generate_label(model, tokenizer, system_prompt: str, text: str) -> tuple[str | None, str]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text[:1500]},
    ]
    prompt = render_chat(tokenizer, messages, add_generation_prompt=True)
    encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        generated = model.generate(
            **encoded,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    reply = tokenizer.decode(
        generated[0][encoded["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )
    return parse_model_label(reply), reply


def score_rows(model, tokenizer, system_prompt: str, rows: list[dict], expected_key: str) -> dict:
    model.eval()
    previous_cache = model.config.use_cache
    model.config.use_cache = True
    correct, neutral_count = 0, 0
    predictions = []
    for row in rows:
        predicted, reply = generate_label(model, tokenizer, system_prompt, row["t"])
        if predicted == "中立":
            neutral_count += 1
        if expected_key == "y":
            expected = "綠" if int(row["y"]) == 1 else "藍"
        else:
            expected = row[expected_key]
        if predicted == expected:
            correct += 1
        predictions.append(
            {
                "id": row.get("id"),
                "expected": expected,
                "pred": predicted,
                "correct": predicted == expected,
                "reply": reply,
            }
        )
    model.config.use_cache = previous_cache
    score = correct / len(rows) if rows else 0.0
    return {
        "n": len(rows),
        "correct": correct,
        "accuracy": round(score, 4),
        "neutral_predictions": neutral_count,
        "rows": predictions,
    }


class EpochBenchmarkCallback(TrainerCallback):
    def __init__(self, tokenizer, system_prompt: str, manual_rows: list[dict], log_path: Path):
        self.tokenizer = tokenizer
        self.system_prompt = system_prompt
        self.manual_rows = manual_rows
        self.log_path = log_path
        self.model = None

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.model is None or not self.manual_rows:
            return control
        print(f"\n[Epoch {state.epoch}] 執行手冊 10 題 benchmark…", flush=True)
        result = score_rows(self.model, self.tokenizer, self.system_prompt, self.manual_rows, "expected")
        entry = {
            "epoch": state.epoch,
            "correct": result["correct"],
            "n": result["n"],
            "accuracy": result["accuracy"],
            "neutral_predictions": result["neutral_predictions"],
        }
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        print(json.dumps(entry, ensure_ascii=False), flush=True)
        if hasattr(self.model, "train"):
            self.model.train()
        return control


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    if not torch.cuda.is_available():
        raise SystemExit("找不到 CUDA GPU；請在 Colab 選 T4、L4 或其他 GPU 執行環境。")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({gpu_gb:.1f} GB)", flush=True)

    system_prompt = (data_dir / "system_prompt.txt").read_text(encoding="utf-8")
    train_rows = read_jsonl(data_dir / "train.jsonl")
    dev_rows = read_jsonl(data_dir / "dev.jsonl")
    manual_rows = json.loads((data_dir / "benchmark_manual10.json").read_text(encoding="utf-8"))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizer pad:", tokenizer.pad_token, "eos:", tokenizer.eos_token, flush=True)

    encoded_train, skipped_train = [], 0
    for row in train_rows:
        encoded = encode_example(tokenizer, row, args.max_length)
        if encoded is None:
            skipped_train += 1
        else:
            encoded_train.append(encoded)
    encoded_dev, skipped_dev = [], 0
    for row in dev_rows:
        encoded = encode_example(tokenizer, row, args.max_length)
        if encoded is None:
            skipped_dev += 1
        else:
            encoded_dev.append(encoded)
    print(f"訓練 {len(encoded_train)} 筆（略過 {skipped_train}）；驗證 {len(encoded_dev)} 筆（略過 {skipped_dev}）", flush=True)
    if not encoded_train or not encoded_dev:
        raise SystemExit("切分後的訓練或驗證資料為空；請確認 max_length 是否太小。")

    train_dataset = Dataset.from_list(encoded_train)
    dev_dataset = Dataset.from_list(encoded_dev)

    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    print("載入 base model（4-bit NF4）…", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=compute_dtype,
        low_cpu_mem_usage=True,
    )
    model = prepare_kbit_model_low_memory(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    use_bf16 = torch.cuda.is_bf16_supported()
    training_kwargs = {
        "output_dir": str(output_dir / "checkpoints"),
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": args.grad_accum,
        "num_train_epochs": args.epochs,
        "learning_rate": args.learning_rate,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.05,
        "logging_steps": 5,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "save_total_limit": 3,
        "optim": "paged_adamw_8bit",
        "bf16": use_bf16,
        "fp16": not use_bf16,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "max_grad_norm": 0.3,
        "report_to": "none",
        "remove_unused_columns": False,
        "dataloader_pin_memory": False,
        "seed": args.seed,
        "eval_strategy": "epoch",
    }
    if "eval_strategy" not in inspect.signature(TrainingArguments.__init__).parameters and "evaluation_strategy" in inspect.signature(TrainingArguments.__init__).parameters:
        training_kwargs["evaluation_strategy"] = "epoch"
    training_args = TrainingArguments(**filtered_kwargs(TrainingArguments, training_kwargs))

    callbacks = []
    benchmark_log = output_dir / "epoch_benchmarks.jsonl"
    if not args.no_epoch_benchmark:
        cb = EpochBenchmarkCallback(tokenizer, system_prompt, manual_rows, benchmark_log)
        cb.model = model
        callbacks.append(cb)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": dev_dataset,
        "data_collator": CausalCollator(tokenizer.pad_token_id),
        "callbacks": callbacks,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = Trainer(**filtered_kwargs(Trainer, trainer_kwargs))

    resume_arg = args.resume_from_checkpoint
    if str(resume_arg).lower() == "auto":
        checkpoints = sorted(
            (output_dir / "checkpoints").glob("checkpoint-*"),
            key=lambda p: int(p.name.rsplit("-", 1)[-1]) if p.name.rsplit("-", 1)[-1].isdigit() else -1,
        )
        resume_arg = str(checkpoints[-1]) if checkpoints else None
    elif resume_arg in ("", "none", "None"):
        resume_arg = None
    if resume_arg:
        print(f"從 checkpoint 續訓：{resume_arg}", flush=True)
    started = time.time()
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    elapsed = time.time() - started
    print(f"訓練完成，花費 {elapsed / 60:.1f} 分鐘", flush=True)

    adapter_dir = output_dir / "lora_adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    metrics = {
        "base_model": args.base_model,
        "gpu": gpu_name,
        "gpu_gb": round(gpu_gb, 2),
        "train_examples": len(encoded_train),
        "dev_examples": len(encoded_dev),
        "skipped_train": skipped_train,
        "skipped_dev": skipped_dev,
        "epochs": args.epochs,
        "max_length": args.max_length,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_runtime_sec": round(elapsed, 1),
        "train_loss": train_result.training_loss,
        "system_prompt_sha256": hashlib.sha256(system_prompt.encode("utf-8")).hexdigest(),
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)

    if args.skip_eval:
        return

    print("開始評估 dlg / gold / PTT 150 / 手冊 10 題 benchmark…", flush=True)
    eval_specs = [
        ("dlg", data_dir / "eval_dlg.json", "y"),
        ("gold", data_dir / "eval_gold.json", "y"),
        ("ptt_150", data_dir / "eval_ptt.json", "y"),
        ("manual_benchmark", data_dir / "benchmark_manual10.json", "expected"),
    ]
    eval_results = {}
    for name, path, expected_key in eval_specs:
        if not path.is_file():
            continue
        rows = json.loads(path.read_text(encoding="utf-8"))
        result = score_rows(model, tokenizer, system_prompt, rows, expected_key)
        eval_results[name] = result
        print(
            f"{name}: {result['correct']}/{result['n']} = {result['accuracy']:.4f} (中立 {result['neutral_predictions']})",
            flush=True,
        )
    (output_dir / "eval_results.json").write_text(
        json.dumps(eval_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("全部完成，adapter 在", adapter_dir, flush=True)


if __name__ == "__main__":
    main()
