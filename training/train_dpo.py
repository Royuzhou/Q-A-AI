"""
DPO 偏好对齐训练 — 在 SFT 模型基础上做人类偏好对齐
"""

import os
import sys
import json
import argparse
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training, PeftModel
from trl import DPOTrainer, DPOConfig

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))
from config import *


def parse_args():
    parser = argparse.ArgumentParser(description="DPO 偏好对齐训练")
    parser.add_argument("--sft_model", type=str, default=OUTPUT_DIR_SFT)
    parser.add_argument("--dataset", type=str, default="data/dpo_shareai.jsonl")
    parser.add_argument("--epochs", type=int, default=None)
    return parser.parse_args()


def load_dpo_dataset(data_path: str):
    """加载本地 DPO 数据，自动识别 JSONL 和 JSON 格式"""
    print(f"  加载: {data_path}")

    data = []
    if data_path.endswith(".jsonl"):
        # JSONL 格式: 每行一个 JSON 对象
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        print(f"  格式: JSONL, {len(data)} 行")
    else:
        with open(data_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"  格式: JSON array, {len(data)} 条")

    # 统一字段名，兼容多种格式
    formatted = []
    for d in data:
        prompt = d.get("prompt") or d.get("question") or ""
        chosen = d.get("chosen") or d.get("answer_zh") or ""
        rejected = d.get("rejected") or d.get("answer_en") or ""
        if prompt and chosen and rejected:
            formatted.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
        elif prompt and chosen and not rejected:
            # 没有 rejected 时用固定短回复（适配纯中文数据）
            formatted.append({"prompt": prompt, "chosen": chosen, "rejected": "抱歉，无法回答。"})

    print(f"  有效: {len(formatted)} (跳过 {len(data) - len(formatted)} 条)")
    return Dataset.from_list(formatted)


def main():
    args = parse_args()

    print("=" * 60)
    print("Qwen2.5-3B DPO 偏好对齐训练")
    print("=" * 60)

    use_cuda = torch.cuda.is_available()

    # 1. Tokenizer
    print(f"\n[1/5] Tokenizer: {args.sft_model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.sft_model, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 2. 模型 = 基座 + SFT LoRA → 合并 → 新 LoRA
    print(f"\n[2/5] 模型: 加载 SFT LoRA 并准备 DPO")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
        bnb_4bit_use_double_quant=BNB_4BIT_USE_DOUBLE_QUANT,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    # 加载 SFT LoRA → 合并到基座 → DPOTrainer 接管新 LoRA
    model = PeftModel.from_pretrained(base_model, args.sft_model)
    print("  SFT LoRA 已加载")
    model = model.merge_and_unload()
    model = prepare_model_for_kbit_training(model)
    print("  已合并 SFT 权重到基座模型")

    # 不手动加 LoRA，由 DPOTrainer 通过 peft_config 参数接管
    dpo_peft_config = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM",
    )

    # 3. 数据
    print(f"\n[3/5] DPO 数据")
    train_dataset = load_dpo_dataset(args.dataset)

    # 4. 配置
    print(f"\n[4/5] DPO 配置 (beta={DPO_CONFIG['beta']})")
    dpo_config = DPO_CONFIG.copy()
    if args.epochs:
        dpo_config["num_train_epochs"] = args.epochs

    training_args = DPOConfig(
        output_dir=OUTPUT_DIR_DPO, **dpo_config, report_to="none")

    # 5. 训练
    print(f"\n[5/5] DPO 训练")
    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=dpo_peft_config,
    )
    trainer.train()

    trainer.save_model(OUTPUT_DIR_DPO)
    tokenizer.save_pretrained(OUTPUT_DIR_DPO)

    print("\n" + "=" * 60)
    print(f"DPO 完成 -> {OUTPUT_DIR_DPO}")
    print("=" * 60)


if __name__ == "__main__":
    main()
