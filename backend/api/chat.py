"""
SSE 流式聊天接口
"""

import json
import time
from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse
from api.schemas import ChatRequest
from inference.pipeline import ChatPipeline

router = APIRouter(prefix="/api", tags=["chat"])

# 全局 pipeline 实例（由 main.py 注入）
_pipeline: ChatPipeline = None


def set_pipeline(pipeline: ChatPipeline):
    global _pipeline
    _pipeline = pipeline


@router.post("/chat")
async def chat(request: ChatRequest):
    """非流式聊天（一次性返回）"""
    result = _pipeline.process_query(
        user_query=request.message,
        temperature=request.temperature,
        top_p=request.top_p,
        max_new_tokens=request.max_new_tokens,
    )
    return result


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """流式聊天（SSE）"""

    async def event_generator():
        try:
            gen = _pipeline.process_query_stream(
                user_query=request.message,
                temperature=request.temperature,
                top_p=request.top_p,
                max_new_tokens=request.max_new_tokens,
            )

            # 逐 token 推送
            while True:
                try:
                    token = next(gen)
                    chunk = json.dumps(
                        {"token": token, "done": False}, ensure_ascii=False
                    )
                    yield f"data: {chunk}\n\n"
                except StopIteration as e:
                    # e.value 是 generator 的 return 值（metadata）
                    metadata = e.value if e.value else {}
                    done_chunk = json.dumps(
                        {
                            "token": "",
                            "done": True,
                            "retrieval_used": metadata.get("retrieval_used", False),
                            "sources": metadata.get("sources", []),
                        },
                        ensure_ascii=False,
                    )
                    yield f"data: {done_chunk}\n\n"
                    break

        except Exception as e:
            error_chunk = json.dumps(
                {"token": "", "done": True, "error": str(e)}, ensure_ascii=False
            )
            yield f"data: {error_chunk}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/reset")
async def reset_chat():
    """重置对话记忆"""
    _pipeline.reset_memory()
    return {"status": "ok", "message": "对话记忆已重置"}
