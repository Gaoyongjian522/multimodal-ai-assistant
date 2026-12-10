"""
src/knowledge_base.py —— 知识库：文档解析 + 向量嵌入 + FAISS 检索

包含两个类：
    DocumentParser  负责 PDF / TXT → 带元数据的文本块
    VectorStore     负责 文本块 → 384 维向量 → FAISS 索引 → top-k 检索

RAG 流程::

    用户查询 → 向量编码 → FAISS 检索 top-k → 拼接文档片段
             → 注入 LLM System Prompt → LLM 生成增强回答

为什么用 BAAI/bge-small-zh-v1.5：
    约 90 MB 的中文小模型，384 维向量，CPU 上单句编码约 10 ms；
    相比 all-MiniLM-L6-v2 更适配中文知识库，检索质量更好。

为什么用 IndexFlatL2：
    暴力精确检索。文档量小时（<10 万条）比 IVF 更快且无需训练，
    代价是数据量增大后线性变慢——届时再换 IndexIVFFlat。
"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np

from config import MODEL_IDS, MODEL_PATHS, RAG_CONFIG


# ============================================================
# 一、文档解析
# ============================================================
class DocumentParser:
    """
    PDF / TXT 文档解析器，输出带元数据的文本块。

    用法::

        parser = DocumentParser()
        chunks = parser.parse("手册.pdf")
        # chunks[0] = {"text": "...", "source": "手册.pdf", "page": 1, "chunk_index": 0}
    """

    CHUNK_SIZE = RAG_CONFIG["chunk_size"]        # 500 字符
    CHUNK_OVERLAP = RAG_CONFIG["chunk_overlap"]  # 50 字符重叠

    def parse(self, file_path: Union[str, Path]) -> list[dict]:
        """按扩展名自动选择解析方式。"""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"文档不存在：{file_path}")

        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            return self.parse_pdf(file_path)
        elif suffix in (".txt", ".md", ".markdown"):
            return self.parse_txt(file_path)
        elif suffix == ".docx":
            return self.parse_docx(file_path)
        else:
            raise ValueError(
                f"不支持的格式：{suffix}（目前支持 .pdf / .txt / .md / .docx）"
            )

    # ------------------------------------------------------------
    def parse_pdf(self, file_path: Path) -> list[dict]:
        """
        解析 PDF（用 PyMuPDF，中文不乱码）。

        为什么用 PyMuPDF 而不是 PyPDF2：
            PyPDF2 对中文 PDF 的编码处理很差，经常解出乱码。
        """
        import fitz  # PyMuPDF

        chunks: list[dict] = []
        with fitz.open(str(file_path)) as doc:
            for page_no in range(doc.page_count):
                text = doc.load_page(page_no).get_text()
                if not text.strip():
                    continue
                chunks.extend(
                    self.chunk_text(
                        text,
                        {"source": file_path.name, "page": page_no + 1, "type": "pdf"},
                    )
                )
        return chunks

    def parse_txt(self, file_path: Path) -> list[dict]:
        """解析 TXT / Markdown（自动处理编码）。"""
        text = self._read_text_auto_encoding(file_path)
        if not text.strip():
            return []
        return self.chunk_text(text, {"source": file_path.name, "page": 1, "type": "txt"})

    def parse_docx(self, file_path: Path) -> list[dict]:
        """
        解析 Word (.docx)：正文段落 + 表格文字，全部抽取。

        为什么表格也要抽：
            知识库类文档（如养老政策、培训安排表）大量信息在表格里，
            只读 paragraphs 会整块丢失。
        """
        try:
            import docx  # python-docx
        except ImportError as e:  # pragma: no cover
            raise ImportError(
                "未安装 python-docx，无法解析 .docx。请执行：pip install python-docx"
            ) from e

        document = docx.Document(str(file_path))

        parts: list[str] = []
        for para in document.paragraphs:
            t = para.text.strip()
            if t:
                parts.append(t)

        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip() for c in row.cells]
                line = " | ".join(c for c in cells if c)
                if line:
                    parts.append(line)

        text = "\n".join(parts)
        if not text.strip():
            return []
        return self.chunk_text(
            text, {"source": file_path.name, "page": 1, "type": "docx"}
        )

    @staticmethod
    def _read_text_auto_encoding(file_path: Path) -> str:
        """按 utf-8 → gbk → latin-1 顺序尝试解码，避免中文乱码。"""
        raw = file_path.read_bytes()
        for enc in ("utf-8", "gbk", "gb18030", "latin-1"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="ignore")

    # ------------------------------------------------------------
    def chunk_text(self, text: str, metadata: dict) -> list[dict]:
        """
        把长文本切成有重叠的块。

        为什么要重叠 50 字：
            按固定长度硬切会把一个完整的语义单元切到两个块里，
            检索时两个块都不完整。重叠能保证边界处的语义连续性。
        """
        text = text.replace("\r\n", "\n").strip()
        if not text:
            return []

        # 先按段落切，再对超长段落做二次切分（优先在自然边界断开）
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        pieces: list[str] = []
        for p in paragraphs:
            if len(p) <= self.CHUNK_SIZE:
                pieces.append(p)
            else:
                start = 0
                while start < len(p):
                    pieces.append(p[start:start + self.CHUNK_SIZE])
                    start += self.CHUNK_SIZE - self.CHUNK_OVERLAP

        # 合并过短的相邻片段，避免产生大量碎片块
        merged: list[str] = []
        for piece in pieces:
            if merged and len(merged[-1]) + len(piece) <= self.CHUNK_SIZE:
                merged[-1] = merged[-1] + "\n" + piece
            else:
                merged.append(piece)

        return [
            {
                "text": chunk,
                "source": metadata.get("source", "unknown"),
                "page": metadata.get("page", 0),
                "type": metadata.get("type", "txt"),
                "chunk_index": i,
            }
            for i, chunk in enumerate(merged)
        ]


# ============================================================
# 二、向量存储与检索
# ============================================================
class VectorStore:
    """
    基于 Sentence-Transformer + FAISS 的向量库。

    用法::

        store = VectorStore()
        store.add_documents(chunks)
        hits = store.search("年假有几天？", k=3)
        # hits[0] = {"text": ..., "source": ..., "page": ..., "score": 0.87}
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        model_name: Optional[str] = None,
    ) -> None:
        import faiss
        from sentence_transformers import SentenceTransformer

        self.model_path = Path(model_path or MODEL_PATHS["embedding"])
        self.model_name = model_name or MODEL_IDS["embedding"]

        # 本地有模型就用本地的（离线可用），否则回退到在线名称
        load_target = str(self.model_path) if self.model_path.exists() else self.model_name

        t0 = time.time()
        # 嵌入模型固定在 CPU 推理：
        # 8GB 显存上 ASR(SenseVoice) + LLM(Qwen3 GGUF, gpu_layers=35) 已经占大头，
        # 再把嵌入模型塞进显存容易触发 CUDA OOM，而 OOM 常常表现为无堆栈的进程崩溃。
        # bge-small 只有 ~100MB，CPU 上编码 60 个文本块不到 1 秒，性价比极高。
        self.embedding_model = SentenceTransformer(load_target, device="cpu")
        self.dim = self.embedding_model.get_sentence_embedding_dimension()  # 384
        print(f"[VectorStore] 嵌入模型加载完成（{self.dim} 维，{time.time() - t0:.1f}s）")

        self.index = faiss.IndexFlatL2(self.dim)
        self.documents: list[dict] = []
        self._lock = threading.Lock()   # 保护索引的并发读写

    # ------------------------------------------------------------
    def add_documents(self, documents: list[dict]) -> int:
        """
        把文档块编码为向量并加入索引。

        Returns:
            int: 实际加入的块数
        """
        if not documents:
            return 0

        texts = [d["text"] for d in documents]
        vectors = self.embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=False
        )
        vectors = np.asarray(vectors, dtype="float32")

        with self._lock:
            self.index.add(vectors)
            self.documents.extend(documents)

        return len(documents)

    def search(self, query: str, k: int = RAG_CONFIG["top_k"]) -> list[dict]:
        """
        检索与查询最相关的 top-k 文档块。

        Returns:
            list[dict]: 每项含 text / source / page / score
                        score 为相似度（0~1，越大越相关），由 L2 距离换算
        """
        if not self.documents:
            return []

        q_vec = self.embedding_model.encode([query], convert_to_numpy=True)
        q_vec = np.asarray(q_vec, dtype="float32")

        k = min(k, len(self.documents))
        with self._lock:
            distances, indices = self.index.search(q_vec, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(self.documents):
                continue
            # L2 距离 → 相似度：sim = 1/(1+d)，映射到 (0,1]
            score = 1.0 / (1.0 + float(dist))
            if score < RAG_CONFIG["score_threshold"]:
                continue
            item = dict(self.documents[idx])
            item["score"] = round(score, 4)
            results.append(item)

        return results

    # ------------------------------------------------------------
    def clear(self) -> None:
        """清空索引与文档列表。"""
        import faiss

        with self._lock:
            self.index = faiss.IndexFlatL2(self.dim)
            self.documents.clear()

    @property
    def size(self) -> int:
        return len(self.documents)

    def __repr__(self) -> str:
        return f"VectorStore(dim={self.dim}, docs={len(self.documents)})"


if __name__ == "__main__":
    # 自测：先建库再检索
    parser = DocumentParser()
    print("CHUNK_SIZE =", parser.CHUNK_SIZE, " OVERLAP =", parser.CHUNK_OVERLAP)

    sample = "人工智能是计算机科学的一个分支。" * 20
    chunks = parser.chunk_text(sample, {"source": "demo.txt"})
    print(f"分块数：{len(chunks)}，首块长度：{len(chunks[0]['text'])}")

    store = VectorStore()
    store.add_documents(chunks)
    print(f"入库：{store.size} 块")

    for hit in store.search("人工智能是什么？", k=2):
        print(f"  score={hit['score']}  {hit['text'][:40]}...")
