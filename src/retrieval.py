"""
检索模块：实现 Hybrid Search (BM25 + 向量) 和 Reranking
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False
    print("Warning: rank_bm25 not installed. BM25 search will be disabled.")

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import torch
    RERANKER_AVAILABLE = True
except ImportError:
    RERANKER_AVAILABLE = False
    print("Warning: transformers not installed. Reranking will be disabled.")


class HybridRetriever:
    """
    Hybrid Retriever: 结合 BM25 (关键词) 和 向量搜索 (语义)
    """
    
    def __init__(
        self,
        index_path: Path,
        metadata_path: Path,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: Optional[str] = None,
        top_k: int = 10,
        rerank_top_k: int = 3,
        use_hybrid: bool = True,
        use_rerank: bool = True,
        hybrid_alpha: float = 0.5
    ):
        """
        Args:
            index_path: FAISS索引路径
            metadata_path: 元数据JSON路径
            embedding_model: 嵌入模型名称
            reranker_model: 重排序模型（None则使用默认）
            top_k: 初始检索数量
            rerank_top_k: 重排序后返回数量
            use_hybrid: 是否使用混合检索
            use_rerank: 是否使用重排序
            hybrid_alpha: 混合权重 (0=纯BM25, 1=纯向量, 0.5=平衡)
        """
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.use_hybrid = use_hybrid and BM25_AVAILABLE
        self.use_rerank = use_rerank and RERANKER_AVAILABLE
        self.hybrid_alpha = hybrid_alpha
        
        # 加载索引和元数据
        print("[Retrieval] Loading FAISS index...")
        self.index = faiss.read_index(str(index_path))
        
        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        
        print(f"[Retrieval] Loaded {len(self.metadata)} chunks")
        
        # 加载嵌入模型
        print(f"[Retrieval] Loading embedding model: {embedding_model}...")
        self.embedding_model = SentenceTransformer(embedding_model)
        print("[Retrieval] Embedding model loaded")
        
        # 初始化BM25（如果启用）
        if self.use_hybrid:
            print("[Retrieval] Building BM25 index...")
            texts = [chunk["text"] for chunk in self.metadata]
            tokenized_texts = [self._tokenize(text) for text in texts]
            self.bm25 = BM25Okapi(tokenized_texts)
            print("[Retrieval] BM25 index built")
        else:
            self.bm25 = None
        
        # 初始化Reranker（如果启用）
        if self.use_rerank:
            reranker_model = reranker_model or os.getenv(
                "RERANKER_MODEL", 
                "BAAI/bge-reranker-base"
            )
            print(f"[Retrieval] Loading reranker: {reranker_model}...")
            try:
                self.reranker_tokenizer = AutoTokenizer.from_pretrained(reranker_model)
                self.reranker_model = AutoModelForSequenceClassification.from_pretrained(
                    reranker_model
                )
                self.reranker_model.eval()
                if torch.cuda.is_available():
                    self.reranker_model = self.reranker_model.cuda()
                print("[Retrieval] Reranker loaded")
            except Exception as e:
                print(f"[Retrieval] Warning: Failed to load reranker: {e}")
                self.use_rerank = False
        else:
            self.reranker_model = None
            self.reranker_tokenizer = None
    
    def _tokenize(self, text: str) -> List[str]:
        """简单的tokenization（中文+英文）"""
        import re
        # 中文字符单独成词，英文按空格和标点分割
        tokens = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z0-9]+', text.lower())
        return tokens
    
    def _vector_search(self, query: str, top_k: int) -> List[Dict]:
        """向量搜索"""
        query_emb = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        
        scores, indices = self.index.search(query_emb, top_k)
        
        results = []
        for idx, score in zip(indices[0], scores[0]):
            chunk = self.metadata[idx].copy()  # 使用copy避免修改原始数据
            chunk["score"] = float(score)  # 直接使用score，和旧版本一致
            results.append(chunk)
        
        return results
    
    def _bm25_search(self, query: str, top_k: int) -> List[Dict]:
        """BM25关键词搜索"""
        if not self.bm25:
            return []
        
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        # 获取top_k结果（使用numpy的argpartition优化，比完整排序快）
        # 对于大量文档，只取top_k的索引，避免完整排序
        if len(scores) > top_k * 2:
            # 使用argpartition只部分排序，更快
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]
        else:
            # 文档少时，直接排序
            top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            chunk = self.metadata[idx].copy()
            chunk["bm25_score"] = float(scores[idx])
            results.append(chunk)
        
        return results
    
    def _normalize_scores(self, results: List[Dict], score_key: str) -> List[Dict]:
        """归一化分数到[0, 1]"""
        if not results:
            return results
        
        scores = [r.get(score_key, 0) for r in results]
        if not scores:
            return results
        
        min_score = min(scores)
        max_score = max(scores)
        
        if max_score == min_score:
            for r in results:
                r[f"{score_key}_normalized"] = 1.0
        else:
            for r in results:
                normalized = (r.get(score_key, 0) - min_score) / (max_score - min_score)
                r[f"{score_key}_normalized"] = normalized
        
        return results
    
    def _hybrid_search(self, query: str, top_k: int) -> List[Dict]:
        """混合检索：结合BM25和向量搜索"""
        # 向量搜索
        vector_results = self._vector_search(query, top_k * 2)
        vector_results = self._normalize_scores(vector_results, "vector_score")
        
        # BM25搜索
        bm25_results = self._bm25_search(query, top_k * 2)
        bm25_results = self._normalize_scores(bm25_results, "bm25_score")
        
        # 创建结果字典（按text索引）
        result_dict = {}
        
        # 添加向量搜索结果
        for r in vector_results:
            text = r["text"]
            if text not in result_dict:
                result_dict[text] = r.copy()
            else:
                result_dict[text]["vector_score"] = r["vector_score"]
                result_dict[text]["vector_score_normalized"] = r["vector_score_normalized"]
        
        # 添加BM25搜索结果
        for r in bm25_results:
            text = r["text"]
            if text not in result_dict:
                result_dict[text] = r.copy()
            else:
                result_dict[text]["bm25_score"] = r["bm25_score"]
                result_dict[text]["bm25_score_normalized"] = r["bm25_score_normalized"]
        
        # 计算混合分数
        results = []
        for r in result_dict.values():
            vector_score = r.get("vector_score_normalized", 0)
            bm25_score = r.get("bm25_score_normalized", 0)
            
            # 加权混合
            hybrid_score = (
                self.hybrid_alpha * vector_score + 
                (1 - self.hybrid_alpha) * bm25_score
            )
            r["hybrid_score"] = hybrid_score
            r["score"] = hybrid_score
            results.append(r)
        
        # 按混合分数排序
        results.sort(key=lambda x: x["hybrid_score"], reverse=True)
        return results[:top_k]
    
    def _rerank(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """使用Cross-Encoder重排序"""
        if not self.use_rerank or not self.reranker_model:
            return candidates[:self.rerank_top_k]
        
        if len(candidates) <= self.rerank_top_k:
            return candidates
        
        try:
            pairs = [[query, c["text"]] for c in candidates]
            
            # Tokenize
            inputs = self.reranker_tokenizer(
                pairs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512
            )
            
            # 移动到GPU（如果可用）
            if torch.cuda.is_available():
                inputs = {k: v.cuda() for k, v in inputs.items()}
            
            # 计算分数
            with torch.no_grad():
                scores = self.reranker_model(**inputs).logits.squeeze(-1)
            
            # 更新分数
            for i, score in enumerate(scores):
                candidates[i]["rerank_score"] = float(score)
            
            # 按rerank分数排序
            candidates.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
            
            return candidates[:self.rerank_top_k]
        
        except Exception as e:
            print(f"[Retrieval] Reranking error: {e}, returning original results")
            return candidates[:self.rerank_top_k]
    
    def search(self, query: str) -> List[Dict]:
        """
        执行检索（Hybrid Search + Reranking）
        
        Returns:
            List of chunks with scores
        """
        # 步骤1: 初始检索（默认只用向量搜索，和旧版本一致）
        if self.use_hybrid:
            results = self._hybrid_search(query, self.top_k)
        else:
            # 纯向量搜索（和旧版本retrieve.py完全一致）
            results = self._vector_search(query, self.top_k)
            # _vector_search已经设置了score，不需要额外处理
        
        # 步骤2: 重排序（如果启用）
        if self.use_rerank and len(results) > self.rerank_top_k:
            results = self._rerank(query, results)
        
        # 确保返回top_k个结果（和旧版本一致）
        return results[:self.top_k]

