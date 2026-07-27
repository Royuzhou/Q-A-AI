# 🎓 华南理工大学校园问答 AI

基于 **Qwen2.5-3B-Instruct** + **RAG** + **LoRA 微调** 的智能校园助手。

---

## 📁 项目结构

```
project/
├── backend/                # FastAPI 推理后端 + SSE 流式输出
│   ├── inference/          #   RAG 检索、模型推理、对话记忆、Pipeline
│   ├── api/                #   SSE 流式聊天接口
│   ├── main.py             #   入口
│   └── config.py           #   统一配置
│
├── frontend/               # React 前端
│   └── src/
│       ├── components/     #   ChatInput, ChatMessage, ThinkingBlock, SourceCard
│       └── hooks/          #   useSSE
│
├── training/               # 训练模块
│   ├── train_sft.py        #   SFT 训练
│   ├── train_dpo.py        #   DPO 训练
│   ├── scripts/            #   数据预处理 / 知识库构建
│
├── models/                 # 模型文件
│   ├── base/               #   Qwen2.5-3B-Instruct
│   ├── finetuned/          #   SFT LoRA 权重
│   └── embedding/          #   BGE-base-zh-v1.5
│
└── knowledge_base/         # FAISS 知识库
    ├── chunks.pkl
    └── index.faiss
```

---

## 🚀 快速启动

### 1. 环境准备

```bash
# 推理后端
cd backend
pip install -r requirements.txt

# 前端
cd frontend
npm install
```

### 2. 启动后端

```bash
cd backend
python main.py
# → http://localhost:8000/docs (API 文档)
# → POST /api/chat/stream (SSE 流式接口)
```

### 3. 启动前端

```bash
cd frontend
npm run dev
# → http://localhost:5173
```

### 4. 开始对话

在浏览器打开 `http://localhost:5173`，输入校园相关问题即可。

---

## 📡 API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/chat` | 非流式聊天（一次性返回） |
| POST | `/api/chat/stream` | 流式聊天（SSE，逐 token 推送） |
| POST | `/api/chat/reset` | 重置对话记忆 |
| GET | `/health` | 健康检查 |

### SSE 流式响应格式

```
data: {"token": "你", "done": false}
data: {"token": "好", "done": false}
data: {"token": "！", "done": false}
data: {"token": "", "done": true, "retrieval_used": true, "sources": ["doc1", "doc2"]}
```

---

## 🧠 模型信息

| 组件 | 模型 |
|------|------|
| LLM (微调后) | Qwen2.5-3B-Instruct + LoRA |
| Embedding | BAAI/bge-base-zh-v1.5 |
| 向量索引 | FAISS (Inner Product) |

---

## 📊 微调参数

| 参数 | 值 |
|------|------|
| 方法 | QLoRA (4-bit) |
| Rank | 8 |
| Alpha | 16 |
| Target | q/k/v/o/gate/up/down |
