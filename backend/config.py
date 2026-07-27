"""
统一配置模块
管理所有模型路径、RAG参数、生成参数、服务器配置
"""

import os
from pathlib import Path

# ==================== 项目根目录 ====================
ROOT_DIR = Path(__file__).parent.parent  # project/
MODEL_DIR = ROOT_DIR / "models"
KB_DIR = Path("C:/llm_project/knowledge_base")

# ==================== 模型路径 ====================
BASE_MODEL_PATH = str(MODEL_DIR / "base")
FINETUNED_MODEL_PATH = str(MODEL_DIR / "finetuned")
EMBEDDING_MODEL_PATH = str(MODEL_DIR / "embedding")

# ==================== RAG 参数 ====================
TOP_K = 3  # 检索返回数量
SIMILARITY_THRESHOLD = 0.5  # 最低相似度阈值
MAX_CONTEXT_LENGTH = 800  # 最大上下文长度（字符数）

# ==================== 生成参数 ====================
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_NEW_TOKENS = 500
DEFAULT_REPETITION_PENALTY = 1.1

# ==================== 对话参数 ====================
MAX_TURNS = 5  # 保留的对话轮数

# ==================== 服务器配置 ====================
HOST = "0.0.0.0"
PORT = 8000
CORS_ORIGINS = ["*"]  # 开发阶段允许所有来源
