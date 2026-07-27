"""
FastAPI 应用入口
"""

import sys
from pathlib import Path

# 确保项目根目录在 path 中
sys.path.insert(0, str(Path(__file__).parent.parent))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from config import (
    HOST,
    PORT,
    CORS_ORIGINS,
    KB_DIR,
    EMBEDDING_MODEL_PATH,
    FINETUNED_MODEL_PATH,
    TOP_K,
    SIMILARITY_THRESHOLD,
    MAX_TURNS,
)
from inference.pipeline import ChatPipeline
from api.chat import router as chat_router, set_pipeline


def create_app() -> FastAPI:
    app = FastAPI(
        title="华南理工大学校园问答 AI",
        description="基于 Qwen2.5-3B + RAG 的校园智能助手",
        version="2.0.0",
    )

    # CORS 中间件
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    app.include_router(chat_router)

    # 挂载前端静态文件（如果存在构建产物）
    frontend_dist = Path(__file__).parent.parent / "frontend" / "dist"
    if frontend_dist.exists():
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True))

    return app


def init_pipeline():
    """初始化 pipeline（启动时调用）"""
    print("\n正在初始化对话系统...\n")
    pipeline = ChatPipeline(
        knowledge_base_dir=str(KB_DIR),
        embedding_model_name=EMBEDDING_MODEL_PATH,
        llm_model_path=FINETUNED_MODEL_PATH,
        top_k=TOP_K,
        similarity_threshold=SIMILARITY_THRESHOLD,
        max_turns=MAX_TURNS,
    )
    set_pipeline(pipeline)
    return pipeline


app = create_app()


@app.on_event("startup")
async def startup_event():
    init_pipeline()
    print(f"\n🚀 服务已启动: http://localhost:{PORT}")
    print(f"📖 API 文档: http://localhost:{PORT}/docs\n")


@app.get("/health")
async def health_check():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=HOST,
        port=PORT,
        reload=False,
        log_level="info",
    )
