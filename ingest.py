"""
数据索引构建入口脚本
运行: python ingest.py
"""

import os
import json
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

# 导入ingestion模块
from src.ingestion import ingest_documents


def build_index(chunks_path: Path, index_path: Path, metadata_path: Path):
    """
    构建FAISS索引
    
    Args:
        chunks_path: chunks JSON文件路径
        index_path: 输出索引路径
        metadata_path: 输出元数据路径
    """
    print("="*60)
    print("🔨 Building FAISS Index")
    print("="*60)
    
    # 1. 加载chunks
    print("\n1️⃣ Loading chunks...")
    if not chunks_path.exists():
        print(f"❌ Chunks file not found: {chunks_path}")
        print("   Please run data ingestion first.")
        return False
    
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    
    print(f"   Loaded {len(chunks)} chunks")
    
    if not chunks:
        print("❌ No chunks to index")
        return False
    
    # 2. 提取文本
    texts = [chunk["text"] for chunk in chunks]
    
    # 3. 加载嵌入模型
    print("\n2️⃣ Loading embedding model...")
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    model = SentenceTransformer(model_name)
    print(f"   Model: {model_name}")
    
    # 4. 生成嵌入
    print("\n3️⃣ Encoding texts...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    print(f"   Encoded {len(texts)} texts into embeddings of shape {embeddings.shape}")
    
    # 5. 构建FAISS索引
    print("\n4️⃣ Building FAISS index...")
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)  # Inner Product (cosine similarity after normalization)
    index.add(embeddings)
    print(f"   Index built with {index.ntotal} vectors")
    
    # 6. 保存索引和元数据
    print("\n5️⃣ Saving index and metadata...")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    print(f"   ✅ Index saved to {index_path}")
    
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"   ✅ Metadata saved to {metadata_path}")
    
    print("\n" + "="*60)
    print("✅ Index building completed!")
    print("="*60)
    
    return True


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Build RAG index from documents")
    parser.add_argument(
        "--docs-dir",
        type=str,
        default=os.getenv("DOCS_DIR", "data/raw_docs"),
        help="Directory containing HTML documents"
    )
    parser.add_argument(
        "--chunks-output",
        type=str,
        default=os.getenv("CHUNKS_OUTPUT", "data/chunks.json"),
        help="Output path for chunks JSON"
    )
    parser.add_argument(
        "--index-output",
        type=str,
        default="embeddings/faiss.index",
        help="Output path for FAISS index"
    )
    parser.add_argument(
        "--metadata-output",
        type=str,
        default="embeddings/metadata.json",
        help="Output path for metadata JSON"
    )
    parser.add_argument(
        "--skip-ingestion",
        action="store_true",
        help="Skip document ingestion, only build index from existing chunks"
    )
    
    args = parser.parse_args()
    
    docs_dir = Path(args.docs_dir)
    chunks_path = Path(args.chunks_output)
    index_path = Path(args.index_output)
    metadata_path = Path(args.metadata_output)
    
    # 步骤1: 文档摄取（如果未跳过）
    if not args.skip_ingestion:
        print("="*60)
        print("📚 Document Ingestion")
        print("="*60)
        
        if not docs_dir.exists():
            print(f"❌ Docs directory not found: {docs_dir}")
            print("   Please create the directory and add HTML documents.")
            return
        
        ingest_documents(docs_dir, chunks_path)
        print()
    
    # 步骤2: 构建索引
    success = build_index(chunks_path, index_path, metadata_path)
    
    if success:
        print("\n🎉 Ready to use! Run `streamlit run app.py` to start the UI.")
    else:
        print("\n❌ Index building failed. Please check the errors above.")


if __name__ == "__main__":
    main()
