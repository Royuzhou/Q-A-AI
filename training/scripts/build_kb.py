"""
知识库构建脚本 — 文档分块 → 向量化 → FAISS 索引
"""

import os
import sys
import pickle
import argparse
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

sys.path.insert(0, str(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from config import MODEL_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="构建 FAISS 知识库")
    parser.add_argument(
        "--docs",
        type=str,
        required=True,
        help="文档目录（含 .txt / .md 文件）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="输出目录（默认: project/knowledge_base）",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=300,
        help="分块大小（字符数）",
    )
    parser.add_argument(
        "--chunk_overlap",
        type=int,
        default=50,
        help="分块重叠（字符数）",
    )
    return parser.parse_args()


def split_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list:
    """简单的固定窗口分块"""
    chunks = []
    start = 0
    chunk_id = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        chunks.append(
            {
                "id": f"chunk_{chunk_id:04d}",
                "text": chunk_text,
            }
        )
        chunk_id += 1
        start += chunk_size - overlap
    return chunks


def main():
    args = parse_args()

    # 默认输出路径
    if args.output is None:
        args.output = str(MODEL_DIR.parent / "knowledge_base")

    embedding_path = str(MODEL_DIR / "embedding")

    print("=" * 60)
    print("构建 FAISS 知识库")
    print("=" * 60)
    print(f"  文档目录: {args.docs}")
    print(f"  分块大小: {args.chunk_size}")
    print(f"  输出目录: {args.output}")
    print(f"  Embedding: {embedding_path}")

    # 1. 加载文档
    print("\n[1/4] 加载文档...")
    all_texts = []
    for root, _, files in os.walk(args.docs):
        for fname in sorted(files):
            if fname.endswith((".txt", ".md")):
                fpath = os.path.join(root, fname)
                with open(fpath, "r", encoding="utf-8") as f:
                    all_texts.append((fname, f.read()))
    print(f"  找到 {len(all_texts)} 个文档")

    # 2. 分块
    print("\n[2/4] 分块...")
    chunks = []
    for doc_name, text in all_texts:
        doc_chunks = split_text(text, args.chunk_size, args.chunk_overlap)
        for ch in doc_chunks:
            ch["id"] = f"{doc_name}_{ch['id']}"
        chunks.extend(doc_chunks)
    print(f"  生成 {len(chunks)} 个 chunk")

    # 3. 向量化
    print("\n[3/4] 向量化...")
    embedding_model = SentenceTransformer(embedding_path)
    texts = [c["text"] for c in chunks]
    embeddings = embedding_model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    print(f"  向量维度: {embeddings.shape[1]}")

    # 4. 构建 FAISS 索引
    print("\n[4/4] 构建 FAISS 索引...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product（适合归一化向量）
    index.add(embeddings.astype("float32"))
    print(f"  索引大小: {index.ntotal}")

    # 保存
    os.makedirs(args.output, exist_ok=True)
    faiss.write_index(index, os.path.join(args.output, "index.faiss"))
    with open(os.path.join(args.output, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)

    print("\n" + "=" * 60)
    print(f"✅ 知识库构建完成: {args.output}")
    print(f"   index.faiss ({index.ntotal} 向量)")
    print(f"   chunks.pkl ({len(chunks)} chunks)")
    print("=" * 60)


if __name__ == "__main__":
    main()
