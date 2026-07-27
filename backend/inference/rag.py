"""
RAG检索模块 — 向量检索器 + 上下文构建器
"""

import os
import pickle
import numpy as np
from typing import List, Dict
from sentence_transformers import SentenceTransformer
import faiss


class RAGRetriever:
    """向量检索器"""

    def __init__(
        self,
        knowledge_base_dir: str,
        embedding_model_name: str,
        top_k: int = 3,
        similarity_threshold: float = 0.5,
    ):
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        print("加载 Embedding 模型...")
        self.embedding_model = SentenceTransformer(embedding_model_name)
        print(f"  Embedding 模型加载完成\n")

        self._load_knowledge_base(knowledge_base_dir)

    def _load_knowledge_base(self, kb_dir: str):
        print("加载知识库...")

        index_path = os.path.join(kb_dir, "index.faiss")
        self.index = faiss.read_index(index_path)
        print(f"  索引加载完成: {self.index.ntotal} 个向量")

        chunks_path = os.path.join(kb_dir, "chunks.pkl")
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        print(f"  文本数据加载完成: {len(self.chunks)} 个 chunks\n")

    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        if top_k is None:
            top_k = self.top_k

        query_embedding = self.embedding_model.encode(
            [query], normalize_embeddings=True
        )

        distances, indices = self.index.search(
            query_embedding.astype("float32"), k=top_k
        )

        results = []
        for idx, score in zip(indices[0], distances[0]):
            if score < self.similarity_threshold:
                continue
            results.append(
                {
                    "text": self.chunks[idx]["text"],
                    "score": float(score),
                    "id": self.chunks[idx]["id"],
                }
            )

        return results


class ContextBuilder:
    """上下文构建器"""

    def __init__(self, max_context_length: int = 1000):
        self.max_context_length = max_context_length

    def build_context(self, retrieval_results: List[Dict]) -> str:
        if not retrieval_results:
            return ""

        sorted_results = sorted(
            retrieval_results, key=lambda x: x["score"], reverse=True
        )

        context_parts = ["检索到的相关信息：\n"]
        current_length = len(context_parts[0])

        for i, result in enumerate(sorted_results, 1):
            chunk_text = result["text"]
            if current_length + len(chunk_text) + 10 > self.max_context_length:
                remaining = self.max_context_length - current_length - 10
                if remaining > 50:
                    chunk_text = chunk_text[:remaining] + "..."
                    context_parts.append(f"\n[{i}] {chunk_text}")
                break
            context_parts.append(f"\n[{i}] {chunk_text}\n")
            current_length += len(chunk_text) + 10

        return "".join(context_parts)


class RAGSystem:
    """完整的 RAG 系统"""

    def __init__(
        self,
        knowledge_base_dir: str,
        embedding_model_name: str,
        top_k: int = 3,
        similarity_threshold: float = 0.5,
        max_context_length: int = 1000,
    ):
        self.retriever = RAGRetriever(
            knowledge_base_dir=knowledge_base_dir,
            embedding_model_name=embedding_model_name,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )
        self.context_builder = ContextBuilder(max_context_length=max_context_length)
        print("RAG 系统初始化完成\n")

    def query(self, question: str, verbose: bool = False) -> Dict:
        if verbose:
            print(f"查询: {question}\n")

        retrieval_results = self.retriever.retrieve(question)

        if verbose:
            print(f"检索到 {len(retrieval_results)} 个相关片段:")
            for i, result in enumerate(retrieval_results, 1):
                preview = (
                    result["text"][:100] + "..."
                    if len(result["text"]) > 100
                    else result["text"]
                )
                print(f"   [{i}] 相似度: {result['score']:.4f} | {preview}\n")

        context = self.context_builder.build_context(retrieval_results)

        return {
            "context": context,
            "retrieval_results": retrieval_results,
            "has_relevant_info": len(retrieval_results) > 0,
        }
