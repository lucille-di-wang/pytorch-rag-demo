"""
LLM调用链模块
- 支持DeepSeek API和Ollama（可选）
- 代码检索优先展示
- 版本感知回答
"""

import os
from typing import List, Dict, Optional
from dotenv import load_dotenv
from pathlib import Path

# 加载环境变量：优先加载 .env，如果不存在则尝试 env.example
env_file = Path(".env")
if not env_file.exists():
    env_example = Path("env.example")
    if env_example.exists():
        print(f"[INFO] .env not found, loading from {env_example}")
        load_dotenv(env_example)
    else:
        load_dotenv()  # 尝试从环境变量读取
else:
    load_dotenv(env_file)

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


class PyTorchRAGChain:
    """
    PyTorch RAG Chain: 检索 + LLM生成
    """
    
    def __init__(
        self,
        retriever,  # HybridRetriever实例
        mode: str = "deepseek",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 300
    ):
        """
        Args:
            retriever: HybridRetriever实例
            mode: "deepseek" 或 "ollama"
            api_key: API密钥（可选，从环境变量读取）
            model: 模型名称（可选）
            temperature: 生成温度
            max_tokens: 最大token数
        """
        self.retriever = retriever
        self.mode = mode
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        if mode == "deepseek":
            if not OPENAI_AVAILABLE:
                raise ImportError("openai package is required for DeepSeek mode")
            
            self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")
            
            if not self.api_key:
                raise ValueError(
                    "DEEPSEEK_API_KEY not found. "
                    "Please set it in .env file or environment variable."
                )
            
            self.client = OpenAI(
                api_key=self.api_key,
                base_url="https://api.deepseek.com"
            )
            self.model = model or "deepseek-chat"
            print(f"[Chain] Initialized with DeepSeek API (model: {self.model})")
        
        elif mode == "ollama":
            if not REQUESTS_AVAILABLE:
                raise ImportError("requests package is required for Ollama mode")
            
            self.ollama_model = model or os.getenv("OLLAMA_MODEL", "llama3.1:3b")
            self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            print(f"[Chain] Initialized with Ollama (model: {self.ollama_model})")
        
        else:
            raise ValueError(f"Unsupported mode: {mode}. Use 'deepseek' or 'ollama'")
    
    def _separate_code_and_text(self, chunks: List[Dict]) -> tuple:
        """分离代码chunk和文本chunk"""
        code_chunks = []
        text_chunks = []
        
        for chunk in chunks:
            if chunk.get("has_code", False) or chunk.get("chunk_type") == "code":
                code_chunks.append(chunk)
            else:
                text_chunks.append(chunk)
        
        return code_chunks, text_chunks
    
    def _build_context(
        self, 
        chunks: List[Dict], 
        prioritize_code: bool = True,
        max_chars: int = 8000
    ) -> str:
        """
        构建上下文，优先展示代码
        
        Args:
            chunks: 检索到的chunks
            prioritize_code: 是否优先展示代码
            max_chars: 最大字符数
        """
        if prioritize_code:
            code_chunks, text_chunks = self._separate_code_and_text(chunks)
            # 先添加代码，再添加文本
            ordered_chunks = code_chunks + text_chunks
        else:
            ordered_chunks = chunks
        
        pieces = []
        total_chars = 0
        
        for chunk in ordered_chunks:
            # 构建chunk header
            header_parts = [f"来源: {chunk.get('source', 'unknown')}"]
            
            if chunk.get('section'):
                header_parts.append(f"章节: {chunk['section']}")
            
            if chunk.get('pytorch_version'):
                header_parts.append(f"PyTorch版本: {chunk['pytorch_version']}")
            
            header = " | ".join(header_parts) + "\n"
            content = chunk['text'].strip()
            chunk_text = header + content + "\n\n"
            
            if total_chars + len(chunk_text) > max_chars:
                break
            
            pieces.append(chunk_text)
            total_chars += len(chunk_text)
        
        return "".join(pieces)
    
    def _build_prompt(
        self, 
        query: str, 
        context: str,
        code_chunks_count: int = 0
    ) -> str:
        """构建Prompt模板"""
        code_note = ""
        if code_chunks_count > 0:
            code_note = f"\n注意：检索到 {code_chunks_count} 个包含代码示例的文档片段，请优先参考这些代码示例。"
        
        return f"""你是一个专业的 PyTorch 文档助手。

任务：
1. **只根据下面的文档内容回答**，不要使用外部知识或猜测
2. 回答要**准确、详细**，用中文回复
3. 如果文档中包含代码示例，请优先展示和解释代码
4. 如果文档信息不足，直接回复："文档中没有找到相关信息。"
5. 可以引用文档来源和版本信息

{code_note}

---

文档内容：
{context}

---

用户问题：
{query}

请开始回答："""
    
    def _call_deepseek(self, prompt: str) -> str:
        """调用DeepSeek API"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        return response.choices[0].message.content.strip()
    
    def _call_ollama(self, prompt: str) -> str:
        """调用Ollama API"""
        response = requests.post(
            f"{self.ollama_base_url}/api/generate",
            json={
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            },
            timeout=60
        )
        
        if response.status_code != 200:
            raise RuntimeError(f"Ollama API error: {response.text}")
        
        return response.json()["response"].strip()
    
    def answer(
        self, 
        query: str,
        prioritize_code: bool = True,
        return_chunks: bool = False
    ) -> Dict:
        """
        回答问题
        
        Args:
            query: 用户问题
            prioritize_code: 是否优先展示代码
            return_chunks: 是否返回检索到的chunks
        
        Returns:
            Dict with 'answer' and optionally 'chunks'
        """
        # 步骤1: 检索
        chunks = self.retriever.search(query)
        
        if not chunks:
            return {
                "answer": "抱歉，没有找到相关的文档内容。",
                "chunks": []
            }
        
        # 步骤2: 构建上下文
        code_chunks, _ = self._separate_code_and_text(chunks)
        context = self._build_context(chunks, prioritize_code=prioritize_code)
        
        # 步骤3: 构建Prompt
        prompt = self._build_prompt(
            query, 
            context, 
            code_chunks_count=len(code_chunks)
        )
        
        # 步骤4: 调用LLM
        if self.mode == "deepseek":
            answer = self._call_deepseek(prompt)
        elif self.mode == "ollama":
            answer = self._call_ollama(prompt)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")
        
        result = {"answer": answer}
        if return_chunks:
            result["chunks"] = chunks
        
        return result
    

