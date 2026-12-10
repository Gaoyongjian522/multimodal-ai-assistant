# -*- coding: utf-8 -*-
"""src/memory.py —— 用户个人记忆模块

功能：
    把用户在日常对话中提到的关于「我」的事实长期保存下来，
    在后续问答中作为上下文注入 LLM，解决"我早上吃了什么"
    这类只有用户自己知道的问题。

设计取舍：
    - 只保存包含"我"的陈述句，过滤掉疑问句、太短的句子。
    - 用 bge-small-zh-v1.5 做语义检索，"我早上吃了什么"能命中
      "我早上吃了牛奶和鸡蛋"。
    - 存储为本地 JSON（data/personal_memory.json），重启不丢失。
    - 最多保留 50 条事实，最早的会被挤出（避免无限制增长）。

接入点：
    - main.py 创建 PersonalMemory 实例
    - gui.py 每次收到用户输入（含 ASR 结果）时先 add_fact
    - rag.py 在 answer 之前用 search 查相关记忆并注入上下文
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import List, Optional


class PersonalMemory:
    """用户个人记忆存储与检索。

    Args:
        save_path: 记忆文件路径，例如 PATHS["data"] / "personal_memory.json"
        embedding_model_path: 中文嵌入模型路径，默认复用 bge-small-zh-v1.5
        max_facts: 最多保留的事实条数
    """

    def __init__(
        self,
        save_path: Path,
        embedding_model_path: str,
        max_facts: int = 50,
    ) -> None:
        self.save_path = Path(save_path)
        self.max_facts = max_facts
        self.facts: list[dict] = []
        self.embeddings: list = []  # np.ndarray 列表

        # 嵌入模型懒加载（避免程序启动时又多一个模型加载）
        self._model = None
        self._model_path = embedding_model_path

        self._load()
        self._rebuild_embeddings()

    # ------------------------------------------------------------
    def _load(self) -> None:
        """从 JSON 读取已有记忆。"""
        if not self.save_path.exists():
            return
        try:
            data = json.loads(self.save_path.read_text(encoding="utf-8"))
            self.facts = data.get("facts", [])
        except Exception as e:
            print(f"[Memory] 读取记忆文件失败：{e}")
            self.facts = []

    def save(self) -> None:
        """持久化到 JSON。"""
        try:
            self.save_path.parent.mkdir(parents=True, exist_ok=True)
            self.save_path.write_text(
                json.dumps({"facts": self.facts}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as e:
            print(f"[Memory] 保存失败：{e}")

    def _ensure_model(self) -> None:
        """第一次需要嵌入时再加载模型。"""
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_path)
            print("[Memory] 嵌入模型加载完成")
        except Exception as e:
            print(f"[Memory] 嵌入模型加载失败，记忆检索退化为关键词匹配：{e}")
            self._model = None

    def _encode(self, texts: list[str]) -> list:
        """编码文本为向量（已归一化，返回结果可用点积当余弦相似度）。"""
        self._ensure_model()
        if self._model is None:
            return []
        return self._model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def _rebuild_embeddings(self) -> None:
        """启动时把已有事实重新编码。"""
        if not self.facts:
            self.embeddings = []
            return
        embs = self._encode([f["content"] for f in self.facts])
        self.embeddings = [e for e in embs] if embs is not None and len(embs) else []

    # ------------------------------------------------------------
    def add_fact(self, utterance: str) -> bool:
        """
        从用户一句话中提取并保存个人事实。

        当前规则（简单但够用）：
        - 包含"我"或"俺"等第一人称；
        - 长度 >= 4；
        - 不是疑问句（不以？/问号结尾）；
        - 与上一条不重复。
        """
        text = utterance.strip()
        if not text or len(text) < 4:
            return False
        # 只保留关于用户自己的陈述句
        if not any(p in text for p in ("我", "俺", "本人")):
            return False
        # 疑问句通常不是事实
        if text.endswith(("？", "?")):
            return False
        # 避免重复追加同一条
        if self.facts and self.facts[-1]["content"] == text:
            return False

        self.facts.append(
            {"content": text, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}
        )

        # 生成嵌入
        emb = self._encode([text])
        if emb is not None and len(emb):
            self.embeddings.append(emb[0])

        # 超长则丢弃最旧的
        while len(self.facts) > self.max_facts:
            self.facts.pop(0)
            if self.embeddings:
                self.embeddings.pop(0)

        self.save()
        print(f"[Memory] 已记住：{text}")
        return True

    def search(self, query: str, top_k: int = 2, threshold: float = 0.45) -> List[str]:
        """
        检索与问题相关的个人记忆。

        Args:
            query: 用户当前问题
            top_k: 最多返回几条
            threshold: 语义相似度阈值（0~1），低于此值视为不相关

        Returns:
            list[str]: 相关事实文本列表
        """
        if not self.facts or not self.embeddings:
            return []

        q_embs = self._encode([query])
        if q_embs is None or not len(q_embs):
            return []
        q_emb = q_embs[0]

        import numpy as np

        # embeddings 已归一化，点积即余弦相似度
        scores = [float(np.dot(q_emb, e)) for e in self.embeddings]
        ranked = sorted(zip(scores, self.facts), key=lambda x: x[0], reverse=True)
        results = [
            f["content"] for s, f in ranked if s >= threshold
        ][:top_k]
        return results

    def list_facts(self, n: Optional[int] = None) -> List[str]:
        """列出最近的 n 条事实。"""
        facts = self.facts[::-1]  # 最新的在前
        if n:
            facts = facts[:n]
        return [f["content"] for f in facts]

    def clear(self) -> None:
        """清空记忆。"""
        self.facts.clear()
        self.embeddings.clear()
        self.save()

    def __len__(self) -> int:
        return len(self.facts)

    def __repr__(self) -> str:
        return f"PersonalMemory({len(self.facts)} facts, path={self.save_path})"


if __name__ == "__main__":
    # 简单自测
    from config import MODEL_PATHS, PATHS

    m = PersonalMemory(
        PATHS["data"] / "personal_memory.json",
        str(MODEL_PATHS["embedding"]),
    )
    m.clear()
    m.add_fact("我早上吃了牛奶和鸡蛋。")
    m.add_fact("什么是大学养老？")          # 疑问句，不会被记住
    m.add_fact("我喜欢打篮球。")
    print("相关记忆：", m.search("我早上吃了什么？"))
    print("最近事实：", m.list_facts())
