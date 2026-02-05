"""
一键启动脚本
运行: python run.py
"""

import subprocess
import sys
from pathlib import Path


def check_requirements():
    """检查必要文件是否存在"""
    index_path = Path("embeddings/faiss.index")
    metadata_path = Path("embeddings/metadata.json")
    
    if not index_path.exists() or not metadata_path.exists():
        print("❌ Index files not found!")
        print("\n📝 Please run the following commands first:")
        print("   1. python ingest.py  # Build index")
        print("   2. streamlit run app.py  # Start UI")
        return False
    
    return True


def main():
    """主函数"""
    print("="*60)
    print("🚀 PyTorch RAG Demo - Quick Start")
    print("="*60)
    
    # 检查索引
    if not check_requirements():
        sys.exit(1)
    
    # 启动Streamlit
    print("\n🌐 Starting Streamlit app...")
    print("   Open http://localhost:8501 in your browser")
    print("\n   Press Ctrl+C to stop\n")
    
    try:
        subprocess.run([
            sys.executable, "-m", "streamlit", "run", "app.py"
        ])
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")


if __name__ == "__main__":
    main()

