"""
训练配置模块 — 统一管理 SFT/DPO 所有参数
"""

import os
from pathlib import Path

# ==================== 项目路径 ====================
ROOT_DIR = Path(__file__).parent.parent  # project/
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = Path(__file__).parent / "data"

# ==================== 模型路径 ====================
BASE_MODEL_PATH = str(MODEL_DIR / "base")  # Qwen2.5-3B-Instruct
OUTPUT_DIR_SFT = str(MODEL_DIR / "finetuned")  # SFT 输出
OUTPUT_DIR_DPO = str(MODEL_DIR / "finetuned-dpo")  # DPO 输出

# ==================== 数据集路径 ====================
CMRC_TRAIN = str(DATA_DIR / "raw" / "cmrc2018" / "train")
CMRC_VALID = str(DATA_DIR / "raw" / "cmrc2018" / "validation")
Qwen_TRAIN = str(DATA_DIR / "processed" / "train.jsonl")
Qwen_VALID = str(DATA_DIR / "processed" / "valid.jsonl")
Qwen_TEST = str(DATA_DIR / "processed" / "test.jsonl")
CAMPUS_DATA = str(ROOT_DIR.parent / "大作业" / "campus_data_qwen.json")  # 原路径

# ==================== LoRA 配置 ====================
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
# Qwen2 的 attention + FFN 投影层
TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

# ==================== 量化配置 ====================
USE_4BIT = True  # QLoRA（低显存） vs LoRA
BNB_4BIT_QUANT_TYPE = "nf4"
BNB_4BIT_COMPUTE_DTYPE = "float16"
BNB_4BIT_USE_DOUBLE_QUANT = True

# ==================== SFT 训练参数 ====================
SFT_MAX_SEQ_LENGTH = 1024
SFT_SEED = 42

SFT_TRAINING_ARGS = {
    "num_train_epochs": 3,          # 恢复完整训练
    "per_device_train_batch_size": 4,  # GPU能跑
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "cosine",
    "logging_steps": 1,
    "save_strategy": "epoch",
    "eval_strategy": "epoch",
    "save_total_limit": 2,
    "fp16": False,
    "bf16": False,
    "seed": SFT_SEED,
}

# ==================== DPO 训练参数 ====================
DPO_CONFIG = {
    "num_train_epochs": 1,
    "per_device_train_batch_size": 2,
    "per_device_eval_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 5e-7,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "cosine",
    "logging_steps": 10,
    "save_strategy": "epoch",
    "eval_strategy": "no",
    "save_total_limit": 1,
    "fp16": False,
    "bf16": False,
    "max_length": 1024,
    "beta": 0.1,  # KL penalty
    "seed": 42,
}

# ==================== 评估参数 ====================
EVAL_SPLIT_RATIO = 0.2  # 训练/验证集拆分比例
EVAL_MAX_SAMPLES = 200  # 评估最大样本数
