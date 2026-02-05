# 🔥 PyTorch RAG Demo

一个基于 RAG 技术的 PyTorch 文档问答系统，支持代码检索优先展示。

## ✨ 特色功能

- **🎯 代码检索优先**：自动识别并优先展示代码示例，在UI上分两栏展示（左边解释，右边代码）
- **🔍 语义搜索**：基于向量相似度的智能检索
- **📌 版本感知**：自动识别文档中的 PyTorch 版本信息

## 🚀 Quick Start

### 1. 克隆项目

```bash
git clone https://github.com/your-username/pytorch-rag-demo.git
cd pytorch-rag-demo
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp env.example .env
```

### 4. 准备文档数据

将 PyTorch HTML 文档放入 `data/raw_docs/` 目录。

### 5. 构建索引

```bash
python ingest.py
```

这会：
- 从 HTML 文档中提取内容并分块
- 自动识别代码块并标记
- 提取 PyTorch 版本信息
- 构建 FAISS 向量索引
- 保存索引到 `embeddings/`

### 6. 启动应用

```bash
streamlit run app.py
```

或者使用一键启动脚本：

```bash
python run.py
```

应用会在 `http://localhost:8501` 启动。

> **💡 提示**：首次启动时，系统会下载嵌入模型（~80MB）。

## 📁 项目结构

```
pytorch-rag-demo/
├── data/
│   ├── raw_docs/      # PyTorch HTML 文档
│   └── chunks.json    # 提取的文本块（自动生成）
├── embeddings/        # FAISS 索引和元数据（自动生成）
│   ├── faiss.index
│   └── metadata.json
├── src/
│   ├── ingestion.py    # 数据清洗、切分、入库
│   ├── retrieval.py    # 检索逻辑（向量搜索）
│   ├── chain.py       # LLM 调用逻辑
│   └── ui.py          # Streamlit 界面
├── env.example        # 环境变量模板
├── requirements.txt   # 依赖包
├── README.md          # 本文件
├── ingest.py          # 索引构建入口
├── app.py             # Streamlit 应用入口
└── run.py             # 一键启动脚本
```

## 🔧 核心模块说明

### `src/ingestion.py`
- 从 HTML 提取 PyTorch 文档内容
- 智能分块（按 section 切分，代码块优先保留）
- 添加元数据（版本号、代码类型等）

### `src/retrieval.py`
- **向量搜索**：基于 FAISS 的语义检索
- 支持 Hybrid Search（可选，默认关闭）
- 支持 Reranking（可选，默认关闭）

### `src/chain.py`
- **PyTorchRAGChain**：LLM 调用链
- 支持 DeepSeek API 和 Ollama（可选）
- 代码检索优先展示

### `src/ui.py`
- Streamlit 界面
- 左右分栏：左边解释文本，右边代码示例
- 显示检索详情

## ⚙️ 配置选项

在 `.env` 文件中配置：

```bash
# LLM API Configuration
# DeepSeek API
DEEPSEEK_API_KEY=your_key_here

# Optional: Ollama Configuration (local llm, no need for API Key)
# OLLAMA_MODEL=llama3.1:3b
# OLLAMA_BASE_URL=http://localhost:11434

# Embedding Model (optional，by defalt use all-MiniLM-L6-v2)
# EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Reranker Model (optional，by defalt use bge-reranker-base)
# RERANKER_MODEL=BAAI/bge-reranker-base

# Advanced Features (optional)
# USE_RERANK=false  # set to true to use reranking (need to download ~1.1GB model for first use)
# USE_HYBRID=true  # set to false to disable hybrid search（faster）
# RETRIEVE_TOP_K=5  # default set to 5, can be set to 10 to improve accuracy
```

## 📝 开发说明

### 添加新文档

1. 将 HTML 文件放入 `data/raw_docs/`
2. 运行 `python ingest.py` 重新构建索引

### 自定义分块策略

修改 `src/ingestion.py` 中的 `chunk_by_sections` 函数。

### 更换 LLM

在 `src/chain.py` 中支持 DeepSeek 和 Ollama，可以扩展支持其他 LLM。

## 🤝 贡献

欢迎提交 Issue 和 Pull Request！

## 📄 许可证

MIT License

## 🙏 致谢

- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io/)
