"""
API 数据模型
"""

from pydantic import BaseModel, Field
from typing import Optional, List


class ChatRequest(BaseModel):
    """聊天请求"""

    message: str = Field(..., description="用户消息", min_length=1, max_length=2000)
    temperature: float = Field(0.7, ge=0.1, le=1.5, description="生成温度")
    top_p: float = Field(0.9, ge=0.1, le=1.0, description="nucleus sampling")
    max_new_tokens: int = Field(500, ge=100, le=2000, description="最大生成 token 数")
    session_id: Optional[str] = Field(None, description="会话ID（新会话留空）")


class ChatResponse(BaseModel):
    """聊天响应（非流式）"""

    response: str
    retrieval_used: bool
    sources: List[str] = []


class ErrorResponse(BaseModel):
    """错误响应"""

    detail: str
