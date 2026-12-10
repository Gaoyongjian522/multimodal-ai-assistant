# -*- coding: utf-8 -*-
"""
src/vocab_corrector.py —— 基于知识库词表的同音字/近音字纠错

解决什么问题：
    通用 ASR（SenseVoiceSmall）不认识领域专有名词，常把
    「国脉」识别成「果脉 / 过卖」，导致 RAG 检索不到知识库内容。
    本模块在 ASR 输出之后、送进 RAG/LLM 之前做一次校正：
    用知识库里真实存在的词做词表，按拼音匹配把同音错字替换回来。

为什么用拼音而不是字面匹配：
    语音识别的错误几乎都是"听对了音、写错了字"，拼音层面是一致的，
    字面却完全不同。只比字面救不回来，只比拼音又容易误伤，
    所以这里对长度 ≥3 的词允许 1 个音节误差，2 字词要求拼音完全一致。

用法::

    corr = VocabularyCorrector.from_knowledge_base(kb_dir)
    corr.correct("介绍一下果脉养老的理念")   -> "介绍一下国脉养老的理念"
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

try:
    from pypinyin import lazy_pinyin
except ImportError as e:  # pragma: no cover
    raise ImportError("未安装 pypinyin，请执行：pip install pypinyin") from e


_CJK = re.compile(r"^[\u4e00-\u9fff]+$")
# 形如 "2024-013：为什么要做国脉大学养老" 里的前缀编号
_TITLE_PREFIX = re.compile(r"^\d{4}-\d{2,3}[:：]?\s*")

# 通用词黑名单：这些词同音替换会毁掉正常问句
# （"什么是"→"什么样"、"意思"→"样思" 就是这么来的）
GENERIC_BLACKLIST: frozenset[str] = frozenset({
    "什么", "为什么", "什么样", "怎么", "怎么样", "怎样", "如何", "哪里", "哪个",
    "是不是", "有没有", "可不可以", "能不能", "这个", "那个", "这些", "那些",
    "我们", "你们", "他们", "它们", "大家", "自己", "人家",
    "一下", "一直", "一定", "不能", "不会", "没有", "还是", "而且", "但是",
    "因为", "所以", "如果", "就是", "不是", "一个", "一种", "这样", "那样",
    "之后", "之前", "以后", "以前", "现在", "目前", "已经", "还是", "需要",
    "可以", "应该", "可能", "觉得", "知道", "意思", "问题", "时候", "地方",
})
# 允许进入词表的词性：名词/专有名词/习语/动名词
_CONTENT_FLAGS = ("n", "nr", "ns", "nt", "nz", "vn", "l", "i", "eng", "j")


class VocabularyCorrector:
    """
    领域词表纠错器。

    Attributes:
        terms:     参与纠错的词集合
        max_terms: 自动抽取的词数量上限（防止词表过大导致误伤）
    """

    # 领域核心词（高精度，允许 2 字词）
    CORE_TERMS: tuple[str, ...] = (
        "国脉", "国脉养老", "国脉大学养老", "大学养老", "老年大学",
        "身联网", "活力值", "活力值系统", "老有所为", "逆龄助手",
        "生态养生", "代际交流", "终生学习", "健康管理", "社区服务",
        "医疗健康", "活力生活", "养老理念", "云游长者", "智慧养老",
        "精准健康", "活力运动", "终生学习", "数据分析",
    )

    def __init__(
        self,
        terms: Optional[Iterable[str]] = None,
        max_terms: int = 300,
        auto_min_len: int = 3,
        auto_max_len: int = 6,
    ) -> None:
        self.max_terms = max_terms
        self.auto_min_len = auto_min_len
        self.auto_max_len = auto_max_len

        self._freq: Counter = Counter()
        self._py_cache: dict[str, list[str]] = {}

        for t in self.CORE_TERMS:
            self.add_term(t)
        if terms:
            for t in terms:
                self.add_term(t)

    # ------------------------------------------------------------
    # 词表构建
    # ------------------------------------------------------------
    def add_term(self, term: str) -> None:
        """加入一个词（纯中文、2~6 字、不在通用词黑名单里）。"""
        t = (term or "").strip()
        if not (2 <= len(t) <= 6) or not _CJK.match(t):
            return
        if t in GENERIC_BLACKLIST:
            return
        self._freq[t] += 1

    def add_text(self, text: str, weight: int = 1) -> None:
        """
        从一段文本中自动抽取候选词（需要 jieba）。

        三重过滤，宁可少收也不能误伤正常问句：
            1. 只取长度 3~6 的中文词（2 字词同音太普遍，只走 CORE_TERMS）
            2. 只保留名词/专有名词/习语（用 jieba 词性过滤）
            3. 剔除通用词黑名单
        """
        if not text:
            return
        try:
            import jieba.posseg as pseg
        except ImportError:
            return

        for w, flag in pseg.lcut(text):
            w = w.strip()
            if not (self.auto_min_len <= len(w) <= self.auto_max_len):
                continue
            if not _CJK.match(w) or w in GENERIC_BLACKLIST:
                continue
            if not flag.startswith(_CONTENT_FLAGS):
                continue
            self._freq[w] += weight

    @classmethod
    def from_knowledge_base(
        cls, kb_dir, parser=None, max_terms: int = 300
    ) -> "VocabularyCorrector":
        """
        扫描知识库目录构建词表。

        Args:
            kb_dir: 知识库根目录（递归）
            parser: DocumentParser 实例，用于把 docx/pdf 转成文本；None 时只处理 txt/md
        """
        kb_dir = Path(kb_dir)
        corr = cls(max_terms=max_terms)

        if parser is None:
            from .knowledge_base import DocumentParser

            parser = DocumentParser()

        files = [
            p
            for p in sorted(kb_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in (".txt", ".md", ".docx", ".pdf")
        ]

        for p in files:
            # 文档名本身就是强信号（如"养老黑科技之活力值系统"）
            stem = _TITLE_PREFIX.sub("", p.stem)
            for piece in re.split(r"[——\-_()（）\s]+", stem):
                corr.add_term(piece)
            try:
                chunks = parser.parse(p)
                corr.add_text("\n".join(c["text"] for c in chunks))
            except Exception:
                continue

        corr._finalize()
        return corr

    def _finalize(self) -> None:
        """按词频裁剪词表，并预计算拼音（长词优先匹配）。"""
        # 自动抽取的词要求出现 ≥3 次，人工 CORE_TERMS 无条件保留
        keep = [
            w
            for w, c in self._freq.most_common()
            if c >= 3 or w in self.CORE_TERMS
        ][: self.max_terms]

        self.terms: list[str] = sorted(set(keep), key=lambda w: (-len(w), w))
        self._term_py: dict[str, list[str]] = {w: self._pinyin(w) for w in self.terms}

    # ------------------------------------------------------------
    # 纠错
    # ------------------------------------------------------------
    def _pinyin(self, text: str) -> list[str]:
        """带缓存的拼音转换（无声调，容忍四声错误）。"""
        hit = self._py_cache.get(text)
        if hit is None:
            hit = lazy_pinyin(text)
            self._py_cache[text] = hit
        return hit

    @staticmethod
    def _syllable_diff(a: list[str], b: list[str]) -> int:
        """两个拼音串的音节差异数。"""
        if len(a) != len(b):
            return 99
        return sum(1 for x, y in zip(a, b) if x != y)

    def correct(self, text: str) -> str:
        """
        对识别文本做同音纠错。

        规则：
            · 2 字词：拼音必须完全一致才替换（避免"大学/大雪"乱替）
            · ≥3 字词：允许 1 个音节误差
            · 已经是正确写法的不动
        """
        if not text or not getattr(self, "terms", None):
            return text

        result = text
        for term in self.terms:
            n = len(term)
            if n > len(result):
                continue
            term_py = self._term_py[term]
            # 容错策略（三档，按误伤风险分级）：
            #   2 字词        —— 拼音必须完全一致（"国外"→"国脉" 这类放开必误伤）
            #   3~6 字核心词  —— 允许 1 个音节误差
            #                    （真实案例："国外养老"→"国脉养老" 就是差 mai/wai）
            #   3~4 字自动词  —— 完全一致（否则 "一下健康" 会被改成 "医疗健康"）
            #   5~6 字自动词  —— 允许 1 个音节误差
            if n == 2:
                max_edit = 0
            elif term in self.CORE_TERMS:
                max_edit = 1
            else:
                max_edit = 0 if n <= 4 else 1

            i = 0
            while i <= len(result) - n:
                window = result[i : i + n]
                if window == term or not _CJK.match(window):
                    i += 1
                    continue
                # 窗口本身也是词表里的词 → 不替换，避免两个合法词互相改
                if window in self._term_py:
                    i += 1
                    continue
                if self._syllable_diff(self._pinyin(window), term_py) <= max_edit:
                    # 模糊匹配兜底：窗口里若含通用词（一下/什么/这个…）就不改。
                    # 否则 "一下健康" 会被当成 "医疗健康" 的近似音而误改。
                    if max_edit and self._contains_generic(window):
                        i += 1
                        continue
                    result = result[:i] + term + result[i + n :]
                    i += n
                    continue
                i += 1
        return result

    @staticmethod
    def _contains_generic(window: str) -> bool:
        """窗口里是否含通用词（用于阻止模糊替换误伤正常语句）。"""
        return any(
            window[i : i + 2] in GENERIC_BLACKLIST for i in range(len(window) - 1)
        )

    # ------------------------------------------------------------
    @property
    def hotwords(self) -> str:
        """拼成 SenseVoice 的 hotword 提示串（取前 20 个核心词）。"""
        picked = [t for t in self.terms if t in self.CORE_TERMS][:20]
        if not picked:
            picked = self.terms[:20]
        return " ".join(picked)

    def __len__(self) -> int:
        return len(getattr(self, "terms", []))

    def __repr__(self) -> str:
        return f"VocabularyCorrector(terms={len(self)})"
