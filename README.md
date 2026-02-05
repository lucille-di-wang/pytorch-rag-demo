# 🔥 PyTorch RAG System (Production-Oriented Demo)

A Retrieval-Augmented Generation (RAG) system for PyTorch documentation QA, designed with engineering constraints, cost control, and extensibility in mind.
This project demonstrates how a real-world RAG pipeline can be built, optimized, and safeguarded for practical usage.

Focus: system design, retrieval quality, cost-aware LLM usage, and production-ready safeguards — not just a toy demo.

## ✨ Key Features

### Code-Aware Retrieval

- Automatically detects and prioritizes code blocks

- UI renders explanations and code examples side-by-side

### Semantic Search with Metadata

- FAISS-based vector retrieval

- Enriched metadata (document section, code type, PyTorch version)

### Version Awareness

- Extracts and surfaces PyTorch version information from documentation

### Modular RAG Architecture

- Clear separation between ingestion, retrieval, generation, and UI layers



## 🏗️ System Architecture Overview
```
HTML Docs
   ↓
[Ingestion]
 - HTML parsing
 - Section-based chunking
 - Code block detection
 - Metadata enrichment
   ↓
[Embedding + Indexing]
 - Sentence Transformers
 - FAISS vector index
   ↓
[Retrieval]
 - Top-K semantic search
 - Code-first prioritization
   ↓
[LLM Chain]
 - Prompt assembly with hard limits
 - Controlled context size
   ↓
[UI]
 - Explanation / Code split view
```

## 🚀 Quick Start
### 1. Clone the Repository
```bash
git clone https://github.com/your-username/pytorch-rag-demo.git
cd pytorch-rag-demo
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables
```bash
cp env.example .env
```

Important: API keys are never hard-coded and must be provided via environment variables.

### 4. Prepare Documentation Data

Place PyTorch HTML documentation files under:

`data/raw_docs/`

5. Build the Index
```bash
python ingest.py
```

This step will:

- Parse HTML documentation

- Chunk content by semantic sections

- Detect and label code blocks

- Extract PyTorch version metadata

- Build a FAISS vector index

- Persist embeddings and metadata locally

6. Launch the Application
```bash
streamlit run app.py
```

Or use the one-click launcher:

```bash
python run.py
```

The app will be available at: 
`http://localhost:8501`


💡 On first run, the embedding model (~80MB) will be downloaded automatically.

## 📁 Project Structure
```
pytorch-rag-demo/
├── data/
│   ├── raw_docs/          # Raw PyTorch HTML documentation
│   └── chunks.json        # Generated text/code chunks
├── embeddings/
│   ├── faiss.index        # Vector index
│   └── metadata.json     # Chunk metadata
├── src/
│   ├── ingestion.py       # Parsing, chunking, metadata enrichment
│   ├── retrieval.py       # Vector retrieval logic
│   ├── chain.py           # LLM prompt + generation logic
│   └── ui.py              # Streamlit UI
├── notebooks/             # Exploratory analysis
├── env.example            # Environment variable template
├── requirements.txt
├── ingest.py              # Index build entry point
├── app.py                 # Application entry point
├── run.py                 # Convenience launcher
└── README.md
```

## 🔧 Core Components
### `src/ingestion.py`

- HTML parsing and cleanup

- Section-aware chunking

- Code block extraction and tagging

- Metadata enrichment (e.g., version, content type)

### `src/retrieval.py`
 
- FAISS-based semantic search
 
- Configurable Top-K retrieval
 
- Optional Hybrid Search (BM25 + vectors)
 
- Optional reranking (disabled by default)

### `src/chain.py`

- Central RAG orchestration logic

- Prompt construction with hard limits

- Supports LLM APIs and Local Ollama models (optional)

- Code-first response formatting

### `src/ui.py`

- Streamlit-based interactive UI

- Dual-pane layout:

Left: natural language explanation

Right: retrieved code examples

- Retrieval transparency for debugging

## ⚙️ Configuration

Environment variables (in `.env`):

```bash
# LLM API
DEEPSEEK_API_KEY=your_api_key_here

# Optional: Local LLM via Ollama
# OLLAMA_MODEL=llama3.1:3b
# OLLAMA_BASE_URL=http://localhost:11434

# Retrieval settings
RETRIEVE_TOP_K=3

# Optional advanced features (disabled by default)
# USE_RERANK=false
# USE_HYBRID=false
```

## 🔐 Cost & Safety Considerations (Important)

This demo intentionally includes explicit safeguards to prevent uncontrolled usage and API cost explosion.

### API Key Handling

API keys are loaded **only from environment variables**

The application fails fast if no key is provided:

```bash
if not os.getenv("DEEPSEEK_API_KEY"):
    raise RuntimeError("DEEPSEEK_API_KEY is not set")
```

### Input & Context Limits

- LLM output tokens are explicitly limited (e.g., max_tokens=300)

These constraints reflect real-world engineering trade-offs in production LLM systems.

## 🛠️ Development Notes
### Adding New Documentation

#### 1. Place new HTML files under data/raw_docs/

#### 2. Re-run:

```bash
python ingest.py
```

### Custom Chunking Strategy

Modify the `chunk_by_sections` logic in `src/ingestion.py`.

### Switching LLM Providers

The LLM abstraction in `src/chain.py` allows easy extension to other APIs or local models.

## 📌 Scope & Intent

This project is **not** intended to be a full SaaS product.
Its purpose is to demonstrate:

- Practical RAG system design

- Cost-aware LLM usage

- Engineering trade-offs in real-world AI systems

## 📄 License

MIT License

## 🙏 Acknowledgements

- [Sentence Transformers](https://www.sbert.net/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io/)
