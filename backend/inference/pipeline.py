"""
对话 Pipeline — 整合 RAG + 模型推理 + 记忆管理
"""

import re
from typing import Dict, Generator
from .rag import RAGSystem
from .model import QwenModel
from .memory import SessionMemory


class ChatPipeline:
    """完整的对话 Pipeline"""

    def __init__(
        self,
        knowledge_base_dir: str,
        embedding_model_name: str,
        llm_model_path: str,
        top_k: int = 3,
        similarity_threshold: float = 0.5,
        max_turns: int = 5,
    ):
        print("=" * 60)
        print("初始化对话系统")
        print("=" * 60 + "\n")

        print("【1/3】初始化 RAG 系统...")
        self.rag_system = RAGSystem(
            knowledge_base_dir=knowledge_base_dir,
            embedding_model_name=embedding_model_name,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
            max_context_length=800,
        )

        print("【2/3】初始化 Qwen 模型...")
        self.model = QwenModel(model_path=llm_model_path)

        print("【3/3】初始化记忆管理...")
        self.memory = SessionMemory(max_turns=max_turns)
        self.memory.start_session()

        self.similarity_threshold = similarity_threshold

        print("\n" + "=" * 60)
        print("对话系统初始化完成！")
        print("=" * 60 + "\n")

    def process_query(
        self,
        user_query: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 500,
    ) -> Dict:
        """处理用户查询（非流式）"""
        # 问候语检测
        greeting_words = [
            "你好", "您好", "hi", "hello", "早上好", "在吗", "在不在",
        ]
        if any(word in user_query.lower() for word in greeting_words) and len(
            user_query
        ) < 10:
            response = "你好！我是华南理工大学的校园助手，有什么可以帮你的吗？"
            self.memory.add_turn("user", user_query)
            self.memory.add_turn("assistant", response)
            return {"response": response, "retrieval_used": False, "sources": []}

        # 指代消解
        resolved_query = self.memory.resolve_reference(user_query)

        # RAG 检索
        rag_result = self.rag_system.query(resolved_query)
        context = rag_result["context"]
        retrieval_results = rag_result["retrieval_results"]

        # 判断是否使用检索
        use_retrieval = False
        if retrieval_results:
            max_score = max(r["score"] for r in retrieval_results)
            use_retrieval = max_score >= self.similarity_threshold

        # 构建对话历史
        history = self.memory.format_history_for_model(last_n_turns=3)

        # 模型生成
        if use_retrieval:
            response = self.model.chat(
                question=user_query,
                context=context,
                history=history,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )
        else:
            response = self.model.chat(
                question=user_query,
                context="",
                history=history,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
            )

        response = self._clean_response(response)
        response = self._post_process(response, retrieval_results, use_retrieval)

        self.memory.add_turn("user", user_query)
        self.memory.add_turn("assistant", response)

        return {
            "response": response,
            "retrieval_used": use_retrieval,
            "sources": [r["id"] for r in retrieval_results] if use_retrieval else [],
        }

    def process_query_stream(
        self,
        user_query: str,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_new_tokens: int = 500,
    ) -> Generator[str, None, Dict]:
        """
        处理用户查询（流式）

        逐 token yield 回答内容，最后 return metadata dict
        用法:
            metadata = yield from pipeline.process_query_stream(q)
        """
        # 问候语检测
        greeting_words = [
            "你好", "您好", "hi", "hello", "早上好", "在吗", "在不在",
        ]
        if any(word in user_query.lower() for word in greeting_words) and len(
            user_query
        ) < 10:
            response = "你好！我是华南理工大学的校园助手，有什么可以帮你的吗？"
            self.memory.add_turn("user", user_query)
            self.memory.add_turn("assistant", response)
            yield response
            return {
                "response": response,
                "retrieval_used": False,
                "sources": [],
            }

        # 指代消解
        resolved_query = self.memory.resolve_reference(user_query)

        # RAG 检索
        rag_result = self.rag_system.query(resolved_query)
        context = rag_result["context"]
        retrieval_results = rag_result["retrieval_results"]

        # 判断是否使用检索
        use_retrieval = False
        if retrieval_results:
            max_score = max(r["score"] for r in retrieval_results)
            use_retrieval = max_score >= self.similarity_threshold

        # 对话历史
        history = self.memory.format_history_for_model(last_n_turns=3)

        # 流式生成
        full_response = ""
        for token in self.model.chat_stream(
            question=user_query,
            context=context if use_retrieval else "",
            history=history,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
        ):
            full_response += token
            yield token

        full_response = self._clean_response(full_response)
        full_response = self._post_process(
            full_response, retrieval_results, use_retrieval
        )

        self.memory.add_turn("user", user_query)
        self.memory.add_turn("assistant", full_response)

        metadata = {
            "response": full_response,
            "retrieval_used": use_retrieval,
            "sources": (
                [r["id"] for r in retrieval_results] if use_retrieval else []
            ),
        }
        return metadata

    def _clean_response(self, response: str) -> str:
        response = response.strip()
        lines = response.split("\n")
        cleaned_lines = []
        prev_empty = False

        for line in lines:
            if line.strip():
                cleaned_lines.append(line)
                prev_empty = False
            else:
                if not prev_empty:
                    cleaned_lines.append("")
                prev_empty = True

        result = "\n".join(cleaned_lines)
        result = re.sub(r"\n{3,}", "\n\n", result)
        return result

    def _post_process(
        self, response: str, retrieval_results: list, use_retrieval: bool
    ) -> str:
        if use_retrieval and retrieval_results:
            if "以上信息" not in response and "来自" not in response:
                response += "\n\n💡 以上信息来自学校官方文档。"
        return response

    def reset_memory(self):
        self.memory.clear_history()

    def get_session_info(self):
        return self.memory.get_summary()
