"""
对话记忆管理模块 — 短期记忆 + 指代消解
"""

from typing import List, Dict
from datetime import datetime


class SessionMemory:
    """会话记忆管理器"""

    def __init__(self, max_turns: int = 5):
        self.max_turns = max_turns
        self.history: List[Dict] = []
        self.session_id = None

    def start_session(self, session_id: str = None):
        if session_id is None:
            session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.session_id = session_id
        self.history = []
        print(f"新会话已创建: {self.session_id}")

    def add_turn(self, role: str, content: str):
        turn = {
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat(),
        }
        self.history.append(turn)

        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2 :]

    def get_history(self, last_n_turns: int = None) -> List[Dict]:
        if last_n_turns is None:
            return self.history
        return self.history[-last_n_turns * 2 :]

    def format_history_for_model(self, last_n_turns: int = 5) -> str:
        history = self.get_history(last_n_turns)
        if not history:
            return ""

        formatted = "对话历史：\n"
        for turn in history:
            role_name = "用户" if turn["role"] == "user" else "助手"
            formatted += f"{role_name}: {turn['content']}\n"
        return formatted

    def resolve_reference(self, current_query: str) -> str:
        reference_words = ["它", "他", "她", "这个", "那个", "这", "那", "呢"]

        if len(current_query) < 15 and any(
            word in current_query for word in reference_words
        ):
            recent_user_queries = [
                turn["content"]
                for turn in self.history
                if turn["role"] == "user"
            ]
            if recent_user_queries:
                last_query = recent_user_queries[-1]
                return f"{last_query}。具体来说，{current_query}"

        return current_query

    def clear_history(self):
        self.history = []
        print("对话历史已清空")

    def get_summary(self) -> str:
        return (
            f"会话ID: {self.session_id}\n"
            f"对话轮数: {len(self.history) // 2}\n"
            f"最后更新: {self.history[-1]['timestamp'] if self.history else 'N/A'}"
        )
