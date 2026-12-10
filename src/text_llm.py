"""
src/text_llm.py —— 本地文本大模型（Qwen3-4B GGUF）

职责：
    用 llama.cpp 加载 Qwen3-4B-Instruct-2507 的 GGUF int4 量化模型，
    提供一次性生成与流式生成两种接口。

为什么改用 GGUF + llama.cpp（阶段03 核心变化）：
    ┌──────────────┬──────────────────┬───────────────────────────┐
    │              │ Qwen2-1.5B(原)   │ Qwen3-4B GGUF(现)         │
    ├──────────────┼──────────────────┼───────────────────────────┤
    │ 参数量        │ 1.5B             │ 4B                        │
    │ 体积         │ ~3 GB (FP16)     │ 2.4 GB (int4 量化)        │
    │ 加载方式      │ transformers     │ llama_cpp.Llama           │
    │ CPU 速度      │ 较慢             │ 明显更快                  │
    │ 推理/指令跟随 │ 一般             │ 明显更强                  │
    └──────────────┴──────────────────┴───────────────────────────┘

    参数更大、体积更小、速度更快 —— 这就是量化的价值。
    GGUF 是 llama.cpp 定义的单文件格式，把权重、分词器、超参打包在一起，
    不再是「模型目录」。

最容易踩的坑：
    ✗ model_path 传模型目录 → FileNotFoundError
    ✗ 用 AutoModelForCausalLM 去读 .gguf → 格式错误
    ✗ 手动拼 prompt 而不用 create_chat_completion → 丢掉 Qwen3 chat template
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Iterator, Optional, Union

from config import LLM_CONFIG, MODEL_PATHS


class TextLLM:
    """
    Qwen3-4B-Instruct-2507 GGUF 文本大模型封装。

    用法::

        llm = TextLLM()                                  # 加载（约 5~15 秒）
        print(llm.generate("你好，介绍一下自己"))

        for chunk in llm.stream_generate("讲个笑话"):     # 流式
            print(chunk, end="", flush=True)

        # 知识库模式
        print(llm.generate("公司年假几天？", kb_context=doc_text, kb_mode=True))

    Attributes:
        model_path: .gguf 文件路径（必须指向文件，不是目录）
        n_ctx:      上下文窗口 token 数
    """

    # ---------------- System Prompt ----------------
    SYSTEM_PROMPT = (
        "你是「多模态AI助手」，一个运行在用户本地电脑上的智能助理。\n"
        "你的能力：语音对话、视觉理解（能看摄像头画面）、知识库问答、手势交互。\n"
        "回答风格：友好、专业、简洁。默认控制在 3~5 句话以内，"
        "除非用户明确要求详细解释。\n"
        "边界：不知道的事情如实说明，不要编造信息。"
    )

    SYSTEM_PROMPT_KB = (
        "你是「多模态AI助手」，一个运行在用户本地电脑上的智能助理。\n"
        "下面提供了两类参考信息，请你优先基于它们回答问题：\n"
        "1）【知识库参考资料】：用户项目文档/养老知识库中的内容；\n"
        "2）【用户个人记忆】：用户之前主动告诉过你的关于他/她自己的事。\n\n"
        "规则：\n"
        "1. 知识库资料中有答案时，依据资料回答，并在句末注明信息来源；\n"
        "2. 知识库资料没有，但个人记忆中有相关信息时，依据记忆回答，无需标注来源；\n"
        "3. 两者都没有相关内容时，先说明「知识库和个人记忆中都没有相关内容」，"
        "然后再用你自身的知识给出回答。绝对不要只会回答「未找到」；\n"
        "4. 回答保持简洁友好，控制在 3~5 句话。\n\n"
        "【知识库参考资料】\n{kb_context}\n\n"
        "【用户个人记忆】\n{memory_context}"
    )

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        n_ctx: Optional[int] = None,
        n_threads: Optional[int] = None,
        n_gpu_layers: Optional[int] = None,
        verbose: bool = False,
        lazy: bool = False,
    ) -> None:
        from llama_cpp import Llama

        self.model_path = Path(model_path or MODEL_PATHS["llm"])

        # 最经典的错误：把目录当成文件路径传进来
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"GGUF 模型不存在：{self.model_path}\n"
                f"提示：路径必须指向具体的 .gguf 文件，不是模型目录。\n"
                f"请先运行：python scripts/download_models.py"
            )
        if self.model_path.is_dir():
            raise ValueError(
                f"期望 .gguf 文件，但传入的是目录：{self.model_path}\n"
                f"请改为：{self.model_path / 'Qwen3-4B-Instruct-2507-Q4_K_M.gguf'}"
            )

        self.n_ctx = n_ctx or LLM_CONFIG["n_ctx"]
        self.n_threads = n_threads or max(1, (os.cpu_count() or 4))
        self.n_gpu_layers = LLM_CONFIG["n_gpu_layers"] if n_gpu_layers is None else n_gpu_layers

        # 惰性加载开关（见 _ensure_loaded 的说明）
        self._lazy = lazy
        self.verbose = verbose
        self.llm = None
        if not lazy:
            self._ensure_loaded()
        else:
            print(
                f"[LLM] 已跳过加载（lazy 模式），{self.model_path.name} "
                f"将在首次提问时于推理线程内载入"
            )

    # ------------------------------------------------------------
    # 惰性加载：让「加载」与「推理」发生在同一个线程
    # ------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        """
        真正加载 GGUF 模型。

        为什么需要 lazy：
            llama.cpp 一旦用 n_gpu_layers>0 加载，CUDA 上下文就绑定在
            **执行加载的那个线程**上。若在 Qt 主线程加载、却放到
            LLMWorker 子线程里 generate，CUDA 上下文被跨线程使用，
            表现为随机段错误（SIGSEGV / 退出码 139）——也就是"问完就闪退"。
            正确做法：谁推理，谁加载。因此由推理线程首次调用本方法。
        """
        if self.llm is not None:
            return

        import threading

        from llama_cpp import Llama

        t0 = time.time()
        print(
            f"[LLM] 加载 GGUF: {self.model_path.name} ... "
            f"（线程 {threading.current_thread().name}）"
        )
        self.llm = Llama(
            model_path=str(self.model_path),
            n_ctx=self.n_ctx,
            n_threads=self.n_threads,
            n_gpu_layers=self.n_gpu_layers,
            verbose=self.verbose,
        )
        print(
            f"[LLM] 加载完成，用时 {time.time() - t0:.1f} s"
            f"（n_ctx={self.n_ctx}, threads={self.n_threads}, gpu_layers={self.n_gpu_layers}）"
        )

    @property
    def is_loaded(self) -> bool:
        return self.llm is not None

    # ------------------------------------------------------------
    # 消息构造
    # ------------------------------------------------------------
    def _build_messages(
        self,
        user_text: str,
        kb_context: str = "",
        memory_context: str = "",
    ) -> list[dict]:
        """
        构造 system + user 消息对。

        注意：不需要手动 apply_chat_template，
        create_chat_completion 内部会套用 Qwen3 的 chat template。
        """
        if kb_context or memory_context:
            kb_text = kb_context if kb_context else "（暂无相关知识库资料）"
            mem_text = memory_context if memory_context else "（暂无用户个人记忆）"
            system = self.SYSTEM_PROMPT_KB.format(kb_context=kb_text, memory_context=mem_text)
        else:
            system = self.SYSTEM_PROMPT

        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_text},
        ]

    # ------------------------------------------------------------
    # 生成
    # ------------------------------------------------------------
    def generate(
        self,
        user_text: str,
        kb_context: str = "",
        memory_context: str = "",
        kb_mode: bool = False,      # 保留兼容旧接口，实际已忽略
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        """
        一次性生成完整回答。

        Returns:
            str: 模型回答文本
        """
        messages = self._build_messages(user_text, kb_context, memory_context)

        self._ensure_loaded()      # 惰性加载：确保加载发生在当前（推理）线程

        resp = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens or LLM_CONFIG["max_tokens"],
            temperature=LLM_CONFIG["temperature"] if temperature is None else temperature,
            top_p=LLM_CONFIG["top_p"],
            stream=False,
        )
        return resp["choices"][0]["message"]["content"].strip()

    def stream_generate(
        self,
        user_text: str,
        kb_context: str = "",
        memory_context: str = "",
        kb_mode: bool = False,      # 保留兼容旧接口，实际已忽略
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> Iterator[str]:
        """
        流式生成，逐段 yield 文本片段。

        注意：返回的是「片段」不是单字，一次可能来 2~3 个字，这是正常的。
        遍历生成器必须放在独立线程，否则会阻塞 UI。
        """
        messages = self._build_messages(user_text, kb_context, memory_context)

        self._ensure_loaded()      # 惰性加载：确保加载发生在当前（推理）线程

        stream = self.llm.create_chat_completion(
            messages=messages,
            max_tokens=max_new_tokens or LLM_CONFIG["max_tokens"],
            temperature=LLM_CONFIG["temperature"] if temperature is None else temperature,
            top_p=LLM_CONFIG["top_p"],
            stream=True,
        )

        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            piece = delta.get("content")
            if piece:
                yield piece

    # ------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------
    def warmup(self) -> None:
        """预热：跑一次极短生成，消除首次推理的编译/分配开销。"""
        try:
            self.generate("说一个字：好", max_new_tokens=4)
            print("[LLM] 预热完成")
        except Exception as e:
            print(f"[LLM] 预热跳过（{e}）")

    def __repr__(self) -> str:
        return f"TextLLM(model={self.model_path.name}, n_ctx={self.n_ctx})"


if __name__ == "__main__":
    llm = TextLLM()
    llm.warmup()

    print("\n=== 普通模式 ===")
    t0 = time.time()
    print(llm.generate("请用两句话介绍你自己。"))
    print(f"（耗时 {time.time() - t0:.1f}s）")

    print("\n=== 流式模式 ===")
    t0 = time.time()
    for piece in llm.stream_generate("用一句话说明什么是 RAG。"):
        print(piece, end="", flush=True)
    print(f"\n（耗时 {time.time() - t0:.1f}s）")
