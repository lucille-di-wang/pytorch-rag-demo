"""
数据清洗、切分、入库模块
- 从HTML文档中提取PyTorch文档内容
- 智能分块（按section切分，代码块优先保留）
- 添加元数据（版本号、代码类型等）
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Optional
from bs4 import BeautifulSoup, Tag


def clean_text(text: str) -> str:
    """清理文本：去除多余空白"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def extract_pytorch_version(html_content: str, file_name: str = "") -> Optional[str]:
    """从HTML内容或文件名中提取PyTorch版本号"""
    # 首先尝试从文件名提取（更可靠）
    if file_name:
        # 匹配 "torch.nn — PyTorch 2.9 documentation.html" 或类似格式
        version_match = re.search(r'PyTorch\s+(\d+\.\d+(?:\.\d+)?)', file_name, re.IGNORECASE)
        if version_match:
            return version_match.group(1)
        
        # 匹配文件名中的版本号（如 "torch.nn-2.9.html"）
        version_match = re.search(r'[_-](\d+\.\d+(?:\.\d+)?)', file_name)
        if version_match:
            return version_match.group(1)
    
    # 然后尝试从HTML内容中提取
    version_patterns = [
        r'PyTorch\s+(\d+\.\d+(?:\.\d+)?)',
        r'version\s+(\d+\.\d+(?:\.\d+)?)',
    ]
    
    for pattern in version_patterns:
        match = re.search(pattern, html_content, re.IGNORECASE)
        if match:
            return match.group(1)
    
    # 如果都找不到，返回unknown而不是默认值
    return "unknown"


def is_code_block(element: Tag) -> bool:
    """判断是否为代码块"""
    if element.name == "pre":
        return True
    if element.name == "code":
        # 检查父元素
        parent = element.parent
        if parent and parent.name == "pre":
            return True
    return False


def extract_code_from_element(element: Tag) -> Optional[str]:
    """从元素中提取代码"""
    if element.name == "pre":
        code_elem = element.find("code")
        if code_elem:
            return code_elem.get_text()
        return element.get_text()
    return None


def load_html(file_path: Path) -> BeautifulSoup:
    """加载HTML文件"""
    with open(file_path, "r", encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    return soup


def extract_main_content(soup: BeautifulSoup):
    """提取PyTorch文档的主体内容"""
    main = soup.find("article")
    if main is None:
        main = soup.find("main", {"role": "main"})
    if main is None:
        main = soup.find("div", {"role": "main"})
    return main


def chunk_by_sections(
    main_content: BeautifulSoup,
    source_name: str,
    url: str,
    pytorch_version: str,
    max_chars: int = 1000
) -> List[Dict]:
    """
    按section切分文档，优先保留代码块
    
    Args:
        main_content: BeautifulSoup对象
        source_name: 文档来源名称
        url: 文档URL
        pytorch_version: PyTorch版本号
        max_chars: 每个chunk的最大字符数
    """
    chunks = []
    current_section = None
    buffer = []
    code_blocks = []

    def flush_buffer():
        """将buffer中的内容写入chunk"""
        if not buffer and not code_blocks:
            return
        
        # 优先保留代码块
        text_parts = []
        if buffer:
            text_parts.append(" ".join(buffer).strip())
        
        # 合并代码块
        if code_blocks:
            code_text = "\n\n".join(code_blocks)
            text_parts.append(f"\n\n代码示例:\n{code_text}")
        
        text = "\n".join(text_parts).strip()
        if text:
            # 判断chunk类型
            is_code_chunk = len(code_blocks) > 0
            chunk_type = "code" if is_code_chunk else "text"
            
            chunks.append({
                "text": text,
                "source": source_name,
                "section": current_section or "Introduction",
                "url": url,
                "pytorch_version": pytorch_version,
                "chunk_type": chunk_type,
                "has_code": is_code_chunk,
                "code_count": len(code_blocks)
            })
        
        buffer.clear()
        code_blocks.clear()

    def process_element(element):
        """递归处理元素"""
        nonlocal current_section
        
        if not isinstance(element, Tag):
            return
        
        # 处理header
        if element.name in ["h1", "h2", "h3", "h4"]:
            flush_buffer()
            current_section = element.get_text(strip=True)
        
        # 处理代码块（优先）- 需要先检查代码块，再处理其他元素
        if is_code_block(element):
            code = extract_code_from_element(element)
            if code and code.strip():  # 确保代码不为空
                code_blocks.append(code)
                # 代码块单独成chunk或与少量文本合并
                if sum(len(x) for x in buffer) > 200:
                    flush_buffer()
            return  # 代码块处理完就返回，不再处理子元素
        
        # 检查元素内部是否有代码块（递归查找）
        code_elements = element.find_all(["pre", "code"])
        if code_elements:
            for code_elem in code_elements:
                if is_code_block(code_elem):
                    code = extract_code_from_element(code_elem)
                    if code and code.strip():
                        code_blocks.append(code)
        
        # 处理文本内容
        if element.name in ["p", "ul", "ol", "li", "div", "dl", "dt", "dd"]:
            # 跳过包含代码的元素（避免重复）
            if element.find("pre") or element.find("code"):
                # 如果包含代码，只提取文本部分（代码已在上面处理）
                text_content = element.get_text(" ", strip=True)
                # 移除代码部分（简单处理）
                if text_content:
                    buffer.append(text_content)
            else:
                content = element.get_text(" ", strip=True)
                if content:
                    buffer.append(content)
            
            # 防止chunk过长
            total_size = sum(len(x) for x in buffer) + sum(len(x) for x in code_blocks)
            if total_size > max_chars:
                flush_buffer()
        else:
            # 递归处理子元素（但跳过已处理的代码块）
            for child in element.children:
                if isinstance(child, Tag):
                    # 如果子元素是代码块，跳过（已在上面处理）
                    if not is_code_block(child):
                        process_element(child)
    
    # 处理所有子元素
    for element in main_content.children:
        process_element(element)
    
    flush_buffer()
    return chunks


def ingest_html_file(file_path: Path, docs_dir: Path) -> List[Dict]:
    """
    处理单个HTML文件
    
    Args:
        file_path: HTML文件路径
        docs_dir: 文档根目录（用于计算相对路径）
    """
    print(f"Processing: {file_path.name}")
    
    soup = load_html(file_path)
    main = extract_main_content(soup)
    
    if main is None:
        print(f"  Warning: Could not extract main content from {file_path.name}")
        return []
    
    # 提取版本号（从文件名和HTML内容）
    html_text = str(soup)
    pytorch_version = extract_pytorch_version(html_text, file_path.name)
    
    if pytorch_version == "unknown":
        print(f"  Warning: Could not extract version from {file_path.name}, using 'unknown'")
    
    # 构建URL（简化处理）
    source_name = file_path.stem
    url = f"https://pytorch.org/docs/stable/{source_name}.html"
    
    # 分块
    chunks = chunk_by_sections(
        main_content=main,
        source_name=source_name,
        url=url,
        pytorch_version=pytorch_version
    )
    
    print(f"  Extracted {len(chunks)} chunks (version: {pytorch_version})")
    return chunks


def ingest_documents(docs_dir: Path, output_path: Path):
    """
    批量处理文档并保存chunks
    
    Args:
        docs_dir: 文档目录
        output_path: 输出JSON文件路径
    """
    all_chunks = []
    
    # 处理所有HTML文件
    html_files = list(docs_dir.glob("*.html"))
    if not html_files:
        print(f"Warning: No HTML files found in {docs_dir}")
        return
    
    print(f"Found {len(html_files)} HTML files")
    
    for html_file in html_files:
        chunks = ingest_html_file(html_file, docs_dir)
        all_chunks.extend(chunks)
    
    # 保存结果
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    
    print(f"\n✅ Saved {len(all_chunks)} chunks to {output_path}")
    
    # 统计信息
    code_chunks = sum(1 for c in all_chunks if c.get("has_code", False))
    versions = set(c.get("pytorch_version", "unknown") for c in all_chunks)
    print(f"  - Code chunks: {code_chunks}")
    print(f"  - PyTorch versions: {', '.join(sorted(versions))}")


if __name__ == "__main__":
    # 默认路径（可通过环境变量或参数修改）
    import os
    from pathlib import Path
    
    docs_dir = Path(os.getenv("DOCS_DIR", "data/raw_docs"))
    output_path = Path(os.getenv("CHUNKS_OUTPUT", "data/chunks.json"))
    
    ingest_documents(docs_dir, output_path)

