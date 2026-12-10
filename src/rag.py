"""
src/rag.py —— RAG 流水线

职责：
    把「文档解析 → 分块 → 向量化 → 入库 → 检索 → 注入 LLM 上下文」
    四步串成一个对外单一接口的流水线。

为什么需要这一层：
    调用方（GUI / main）不应该关心 FAISS 怎么用、分块多大、
    System Prompt 怎么拼。它只需要 import_document() 和 answer()。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional, Union

from config import PATHS, RAG_CONFIG


class RAGPipeline:
    """
    检索增强生成（RAG）流水线。

    用法::

        rag = RAGPipeline(VectorStore(), TextLLM())
        rag.import_document("员工手册.pdf")
        answer = rag.answer("年假有几天？")
    """

    def __init__(self, vector_store, text_llm, memory=None) -> None:
        from .knowledge_base import DocumentParser

        self.vector_store = vector_store
        self.text_llm = text_llm
        self.memory = memory
        self.parser = DocumentParser()
        self.imported_files: list[str] = []

    # ------------------------------------------------------------
    def import_document(self, file_path: Union[str, Path]) -> int:
        """
        导入单个文档：解析 → 分块 → 嵌入 → 入库。

        Returns:
            int: 入库的文本块数量
        """
        file_path = Path(file_path)
        chunks = self.parser.parse(file_path)
        if not chunks:
            print(f"[RAG] 文档无有效内容：{file_path.name}")
            return 0

        n = self.vector_store.add_documents(chunks)
        self.imported_files.append(file_path.name)
        print(f"[RAG] 导入 {file_path.name}：{n} 块（累计 {self.vector_store.size} 块）")
        return n

    def import_directory(self, dir_path: Union[str, Path], pattern: str = "*.*") -> int:
        """批量导入目录下的所有支持格式文档（含子目录，递归）。"""
        total = 0
        for p in sorted(Path(dir_path).rglob(pattern)):
            if p.suffix.lower() in (".pdf", ".txt", ".md", ".markdown", ".docx"):
                total += self.import_document(p)
        return total

    # ------------------------------------------------------------
    def build_context(self, query: str, k: int = RAG_CONFIG["top_k"]) -> tuple[str, list[dict]]:
        """
        检索并拼接上下文。

        Returns:
            (context_str, hits)：
                context_str 已经格式化好，可直接注入 System Prompt
                hits 是原始检索结果（含 score，便于日志与调试）
        """
        hits = self.vector_store.search(query, k=k)
        if not hits:
            return "", []

        parts = []
        for i, h in enumerate(hits, 1):
            src = h.get("source", "unknown")
            page = h.get("page", 0)
            parts.append(f"[{i}] 来源：{src}（第 {page} 页，相关度 {h['score']}）\n{h['text']}")

        return "\n\n".join(parts), hits

    def answer(
        self,
        query: str,
        k: int = RAG_CONFIG["top_k"],
        stream: bool = False,
    ):
        """
        RAG 问答：检索知识库 + 检索个人记忆 → LLM 生成。

        Args:
            query:  用户问题
            k:      检索条数
            stream: True 时返回生成器，False 时返回完整字符串

        Returns:
            str 或 Iterator[str]
        """
        context, hits = self.build_context(query, k=k)

        # 个人记忆：直接注入最近最多 20 条事实，由 LLM 自行判断相关性。
        # 原因：语义检索对"爱好 ↔ 喜欢"这类关系不够稳；
        #       而用户记忆通常只有几十条，全部/最近若干条注入 token 开销可控，
        #       LLM 自身能更好关联"我的爱好是什么"和"我喜欢打篮球"。
        memory_context = ""
        if self.memory is not None:
            memories = self.memory.list_facts(n=20)
            if memories:
                memory_context = "\n".join(f"- {m}" for m in memories)
                print(f"[RAG] 注入个人记忆 {len(memories)} 条")

        if context:
            print(f"[RAG] 命中 {len(hits)} 条，注入上下文 {len(context)} 字符")
        else:
            print("[RAG] 知识库无相关内容")

        if stream:
            return self.text_llm.stream_generate(
                query,
                kb_context=context,
                memory_context=memory_context,
            )
        return self.text_llm.generate(
            query,
            kb_context=context,
            memory_context=memory_context,
        )

    # ------------------------------------------------------------
    def clear(self) -> None:
        """清空知识库。"""
        self.vector_store.clear()
        self.imported_files.clear()
        print("[RAG] 知识库已清空")

    def __repr__(self) -> str:
        return f"RAGPipeline(docs={self.vector_store.size}, files={len(self.imported_files)})"
