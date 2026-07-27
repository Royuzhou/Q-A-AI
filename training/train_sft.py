"""
SFT 训练脚本 — 两阶段串联：CMRC2018 阅读理解 → campus 回答风格
Stage 1: 基座3B → LoRA → finetuned/
Stage 2: 加载Stage1 → 合并 → 新LoRA → finetuned/ (覆盖)
"""

import os
import sys
import json
import argparse
import torch
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))
from config import *


def parse_args():
    parser = argparse.ArgumentParser(description="SFT 训练")
    parser.add_argument("--stage", type=int, choices=[1, 2], default=1)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--quick", action="store_true")
    return parser.parse_args()


def load_qwen_dataset(file_path: str, max_samples: int = None):
    data = []
    with open(file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            data.append(json.loads(line))
    texts = []
    for item in data:
        messages = item["messages"]
        conversation = ""
        for msg in messages:
            role, content = msg["role"], msg["content"]
            if role == "system":
                conversation += f"<|im_start|>system\n{content}<|im_end|>\n"
            elif role == "user":
                conversation += f"<|im_start|>user\n{content}<|im_end|>\n"
            elif role == "assistant":
                conversation += f"<|im_start|>assistant\n{content}<|im_end|>\n"
        texts.append(conversation)
    return Dataset.from_dict({"text": texts})


def load_campus_dataset(file_path: str):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [{"messages": [{"role": m["role"], "content": m["content"]}
             for m in item.get("conversations", [])]} for item in data]


def load_model(model_path, use_cuda, stage):
    """统一的模型加载：Stage 1 加载基座，Stage 2 加载 LoRA adapter"""
    os.makedirs(OUTPUT_DIR_SFT, exist_ok=True)

    if use_cuda and USE_4BIT:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
            bnb_4bit_use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
        )
        base = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_PATH, quantization_config=bnb_config,
            device_map="auto", trust_remote_code=True,
        )
        if stage == 2:
            from peft import PeftModel
            model = PeftModel.from_pretrained(base, model_path)
            print("  已加载 Stage 1 LoRA adapter，合并后加新 LoRA")
            model = model.merge_and_unload()
            model = prepare_model_for_kbit_training(model)
            return model
        return base
    else:
        return AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.float32,
            device_map=None, trust_remote_code=True, low_cpu_mem_usage=True,
        )


def main():
    args = parse_args()
    print("=" * 60)
    print(f"Qwen2.5-3B SFT 训练 — Stage {args.stage}")
    print("=" * 60)

    stage_label = {1: "CMRC2018 阅读理解", 2: "校园问答风格"}[args.stage]

    # Stage 2 需要 Stage 1 的输出
    model_path = BASE_MODEL_PATH if args.stage == 1 else OUTPUT_DIR_SFT
    if args.stage == 2 and not os.path.exists(model_path):
        print(f"\n错误: 需要先运行 Stage 1 ({OUTPUT_DIR_SFT} 不存在)")
        sys.exit(1)

    use_cuda = torch.cuda.is_available()

    # 1. Tokenizer
    print(f"\n[1/5] Tokenizer ({model_path})")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 模型
    print(f"\n[2/5] 模型 (Stage {args.stage}: {stage_label})")
    model = load_model(model_path, use_cuda, args.stage)

    # 3. LoRA
    print("\n[3/5] LoRA rank=8 Q/K/V/O/gate/up/down")
    model = get_peft_model(model, LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # 4. 数据
    print(f"\n[4/5] 数据: {stage_label}")
    if args.stage == 1:
        n = args.max_samples or (50 if args.quick else 1000)
        train_ds = load_qwen_dataset(Qwen_TRAIN, max_samples=n)
        eval_ds = load_qwen_dataset(Qwen_TEST, max_samples=max(10, n // 10))
    else:
        train_ds = Dataset.from_list(load_campus_dataset(CAMPUS_DATA))
        eval_ds = None
    print(f"  训练: {len(train_ds)} 样本")

    # 5. 训练
    print(f"\n[5/5] 训练")
    training_args_dict = SFT_TRAINING_ARGS.copy()
    if args.quick:
        training_args_dict["num_train_epochs"] = 1
    if args.epochs:
        training_args_dict["num_train_epochs"] = args.epochs
    if eval_ds is None:
        training_args_dict["eval_strategy"] = "no"

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR_SFT, **training_args_dict, report_to="none")

    from trl import SFTTrainer
    trainer = SFTTrainer(
        model=model, args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        processing_class=tokenizer,
    )
    trainer.train()

    trainer.save_model(OUTPUT_DIR_SFT)
    tokenizer.save_pretrained(OUTPUT_DIR_SFT)

    print("\n" + "=" * 60)
    print(f"Stage {args.stage} 完成 -> {OUTPUT_DIR_SFT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
