"""
Streamlit UI界面
- 左右分栏：左边是解释文本，右边是检索到的代码示例
"""

import streamlit as st
from pathlib import Path
import sys
import os

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.retrieval import HybridRetriever
from src.chain import PyTorchRAGChain


@st.cache_resource
def load_rag_system():
    """加载RAG系统（缓存）"""
    # 使用项目根目录的相对路径
    project_root = Path(__file__).parent.parent
    index_path = project_root / "embeddings" / "faiss.index"
    metadata_path = project_root / "embeddings" / "metadata.json"
    
    if not index_path.exists() or not metadata_path.exists():
        st.error("❌ 索引文件不存在！请先运行 `python ingest.py` 构建索引。")
        st.stop()
    
    # 初始化检索器（默认禁用hybrid和rerank，保持和旧版本一致）
    import os
    use_rerank = os.getenv("USE_RERANK", "false").lower() == "true"
    use_hybrid = os.getenv("USE_HYBRID", "false").lower() == "true"  # 默认禁用
    
    # 使用和旧版本一致的top_k=5
    top_k = int(os.getenv("RETRIEVE_TOP_K", "5"))
    
    retriever = HybridRetriever(
        index_path=index_path,
        metadata_path=metadata_path,
        top_k=top_k,
        rerank_top_k=3,
        use_hybrid=use_hybrid,  # 默认禁用，只用向量搜索
        use_rerank=use_rerank  # 默认关闭
    )
    
    # 初始化Chain
    mode = os.getenv("LLM_MODE", "deepseek")
    chain = PyTorchRAGChain(
        retriever=retriever,
        mode=mode
    )
    
    return chain


def extract_code_from_chunk(chunk: dict) -> str:
    """从chunk中提取代码"""
    text = chunk.get("text", "")
    
    # 方法1：查找"代码示例:"标记
    if "代码示例:" in text or "代码示例：" in text:
        parts = text.split("代码示例:") if "代码示例:" in text else text.split("代码示例：")
        if len(parts) > 1:
            code = parts[1].strip()
            # 移除可能的后续文本（如果代码后面还有文本）
            # 简单处理：取第一个代码块
            lines = code.split('\n')
            code_lines = []
            for line in lines:
                # 如果遇到明显的非代码行（如"来源:"），停止
                if line.strip().startswith('来源:') or line.strip().startswith('章节:'):
                    break
                code_lines.append(line)
            return '\n'.join(code_lines).strip()
    
    # 方法2：如果chunk标记为代码类型，尝试提取代码块
    if chunk.get("has_code", False) or chunk.get("chunk_type") == "code":
        # 尝试提取```python```代码块
        import re
        code_pattern = r'```(?:python)?\s*\n(.*?)\n```'
        matches = re.findall(code_pattern, text, re.DOTALL)
        if matches:
            return matches[0].strip()
        
        # 尝试提取缩进的代码块（通常代码会有缩进）
        lines = text.split('\n')
        code_lines = []
        in_code = False
        for line in lines:
            # 跳过标题和元数据
            if line.strip().startswith('来源:') or line.strip().startswith('章节:') or line.strip().startswith('PyTorch版本:'):
                continue
            # 如果行有缩进或包含常见Python关键字，可能是代码
            if line.startswith('    ') or any(kw in line for kw in ['import ', 'def ', 'class ', 'torch.', 'nn.']):
                code_lines.append(line)
                in_code = True
            elif in_code and line.strip():
                code_lines.append(line)
            elif in_code and not line.strip():
                break
        
        if code_lines:
            return '\n'.join(code_lines).strip()
    
    return ""


def highlight_code(code: str) -> str:
    """代码高亮（简单实现，可以后续用pygments）"""
    return f"```python\n{code}\n```"


def main():
    st.set_page_config(
        page_title="🔥 PyTorch RAG Demo",
        page_icon="🔥",
        layout="wide"
    )
    
    st.title("🔥 PyTorch 文档助手")
    
    st.markdown("""
    **特色功能：**
    - 🎯 **代码检索优先**：自动识别并优先展示代码示例
    - 🔍 **语义搜索**：基于向量相似度的智能检索
    """)
    
    # 加载RAG系统
    try:
        chain = load_rag_system()
    except Exception as e:
        st.error(f"加载RAG系统失败: {e}")
        st.stop()
    
    # 侧边栏配置
    with st.sidebar:
        st.markdown("### 📚 使用说明")
        st.markdown("""
        1. 在下方输入你的PyTorch问题
        2. 系统会自动检索相关文档
        3. 左侧显示详细解释
        4. 右侧显示代码示例
        """)
    
    # 聊天历史
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "chunks_history" not in st.session_state:
        st.session_state.chunks_history = []
    
    # 显示历史消息
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # 用户输入
    if prompt := st.chat_input("问我 PyTorch 问题..."):
        # 添加用户消息
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # 生成回答
        with st.chat_message("assistant"):
            with st.spinner("🔍 检索文档中..."):
                try:
                    result = chain.answer(
                        prompt,
                        prioritize_code=True,
                        return_chunks=True
                    )
                    answer = result["answer"]
                    chunks = result.get("chunks", [])
                    st.session_state.chunks_history.append({
                        "query": prompt,
                        "chunks": chunks
                    })
                except Exception as e:
                    answer = f"❌ 错误: {str(e)}"
                    st.error(answer)
                    st.stop()
            
            # 左右分栏布局
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.markdown("### 💬 回答")
                st.markdown(answer)
            
            with col2:
                st.markdown("### 💻 代码示例")
                
                # 显示检索到的代码chunks
                if "chunks" in result:
                    code_chunks = [
                        c for c in result["chunks"]
                        if c.get("has_code", False) or c.get("chunk_type") == "code"
                    ]
                    
                    if code_chunks:
                        for i, chunk in enumerate(code_chunks[:3], 1):
                            with st.expander(f"代码示例 {i} ({chunk.get('source', 'unknown')})"):
                                code = extract_code_from_chunk(chunk)
                                if code:
                                    st.code(code, language="python")
                                else:
                                    st.text(chunk.get("text", "")[:200] + "...")
                                
                                # 显示元数据
                                st.caption(f"来源: {chunk.get('source', 'unknown')}")
                                if chunk.get('pytorch_version'):
                                    st.caption(f"版本: {chunk.get('pytorch_version')}")
                    else:
                        st.info("未找到代码示例")
            
            # 显示检索详情（可展开）
            with st.expander("📋 检索详情"):
                if "chunks" in result:
                    for i, chunk in enumerate(result["chunks"], 1):
                        st.markdown(f"**结果 {i}** (分数: {chunk.get('score', 0):.3f})")
                        st.caption(f"来源: {chunk.get('source')} | 章节: {chunk.get('section')}")
                        if chunk.get('pytorch_version'):
                            st.caption(f"PyTorch版本: {chunk.get('pytorch_version')}")
                        st.text(chunk.get('text', '')[:300] + "...")
                        st.markdown("---")
        
        # 保存助手回答
        st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()

