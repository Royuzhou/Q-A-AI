"""
数据预处理脚本 — CMRC2018 → Qwen 对话格式
"""

import json
import os
import sys
from datasets import load_from_disk
from tqdm import tqdm

sys.path.insert(0, str(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import *

SYSTEM_PROMPT = "你是一个专业的阅读理解助手。请根据问题给出准确、简洁的回答。"


def preprocess_cmrc2018():
    """将 CMRC2018 转换为 Qwen chat 格式"""
    print("=" * 60)
    print("预处理 CMRC2018 → Qwen 对话格式")
    print("=" * 60)

    os.makedirs(str(DATA_DIR / "processed"), exist_ok=True)

    for split, output_name in [
        (str(CMRC_TRAIN), "train.jsonl"),
        (str(CMRC_VALID), "validation.jsonl"),
    ]:
        print(f"\n处理 {split}...")
        ds = load_from_disk(split)

        with open(str(DATA_DIR / "processed" / output_name), "w", encoding="utf-8") as f:
            for item in tqdm(ds, desc=f"  写入 {output_name}"):
                qa = {
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": item["question"]},
                        {
                            "role": "assistant",
                            "content": (
                                item["answers"]["text"][0]
                                if item["answers"]["text"]
                                else "暂无相关信息"
                            ),
                        },
                    ]
                }
                f.write(json.dumps(qa, ensure_ascii=False) + "\n")

        # 统计
        print(f"  写入完成: {DATA_DIR / 'processed' / output_name}")

    # 从验证集中分出测试集（取后100条）
    print("\n生成测试集...")
    val_path = str(DATA_DIR / "processed" / "validation.jsonl")
    test_path = str(DATA_DIR / "processed" / "test.jsonl")

    with open(val_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    test_lines = lines[-100:]
    val_lines = lines[:-100]

    with open(val_path, "w", encoding="utf-8") as f:
        f.writelines(val_lines)
    with open(test_path, "w", encoding="utf-8") as f:
        f.writelines(test_lines)

    print(f"  train: {str(DATA_DIR / 'processed' / 'train.jsonl')}")
    print(f"  valid: {str(DATA_DIR / 'processed' / 'validation.jsonl')} ({len(val_lines)} samples)")
    print(f"  test:  {test_path} ({len(test_lines)} samples)")
    print("\n✅ 预处理完成")


if __name__ == "__main__":
    preprocess_cmrc2018()
