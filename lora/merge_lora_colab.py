#!/usr/bin/env python3
"""在 Colab 把 LoRA adapter 合併回 Qwen/Qwen3.5-9B，輸出可轉 GGUF 的 HF 資料夾。"""
from __future__ import annotations

import argparse
import gc
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-9B")
    parser.add_argument("--adapter", default="/content/output/qwen35_9b_lora/lora_adapter")
    parser.add_argument("--merged-dir", default="/content/merged_qwen35_9b")
    args = parser.parse_args()

    mem_gb = 0.0
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_gb = int(line.split()[1]) / 1024 / 1024
    print(f"system RAM: {mem_gb:.1f} GB", flush=True)
    if mem_gb and mem_gb < 24:
        raise SystemExit(
            "合併 9B fp16 權重需要至少約 24GB 系統 RAM；請改用 Colab 高記憶體 T4、L4 或 A100，或把 Colab 工作階段設為 high-RAM 後重跑這一步。"
        )

    adapter_dir = Path(args.adapter)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise SystemExit(f"找不到 adapter：{adapter_dir}")
    merged_dir = Path(args.merged_dir)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)

    print("載入 base model（CPU fp16）…", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        dtype=torch.float16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    print("掛上 LoRA adapter…", flush=True)
    model = PeftModel.from_pretrained(base, str(adapter_dir), is_trainable=False)
    print("合併權重…", flush=True)
    model = model.merge_and_unload()
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(merged_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    tokenizer.save_pretrained(str(merged_dir))
    del model, base
    gc.collect()
    files = sorted(p.name for p in merged_dir.iterdir())
    print("merged files:", files, flush=True)
    print("合併完成：", merged_dir, flush=True)


if __name__ == "__main__":
    main()
