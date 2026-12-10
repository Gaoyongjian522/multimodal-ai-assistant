"""
src/asr.py —— 语音识别（ASR）模块

职责：
    把一段语音（WAV 文件或 PCM 字节流）转写成文本，基于 FunASR + SenseVoiceSmall。

为什么用 SenseVoiceSmall：
    · 体积小（897 MB），CPU 上也能实时推理
    · 原生支持中/英/日/韩/粤五种语言
    · 自带情感与事件标签，输出形如 <|zh|><|NEUTRAL|><|WITHBG|>你好

两个关键参数（阶段02 讲授要点）：
    language = "zh"  —— 固定中文，而非 "auto"
        理由：本项目是中文语音助手。"auto" 在短句上会来回误判语种
        （"OK"、"好的" 被判成英文），固定 zh 对短句更稳定。
        代价：中英混合时英文词可能被音译，需要时改回 "auto"。

    use_itn = True   —— 逆文本正则化
        把口语数字转成书面形式："二零二六年" → "2026年"、
        "百分之三十" → "30%"。下游 LLM 更容易理解数字与单位。
"""
from __future__ import annotations

import io
import re
import time
import wave
from pathlib import Path
from typing import Optional, Union

import numpy as np

from config import ASR_CONFIG, MODEL_PATHS

# SenseVoice 输出中的标签，形如 <|zh|><|NEUTRAL|><|WITHBG|>
_TAG_PATTERN = re.compile(r"<\|[^>]*\|>")


class ASREngine:
    """
    SenseVoiceSmall 语音识别引擎。

    用法::

        asr = ASREngine()                     # 首次会加载模型（约 3~8 秒）
        asr.warmup()                          # 预热，消除首次调用的高延迟

        text = asr.transcribe("outputs/a.wav")        # 从文件
        text = asr.transcribe_bytes(pcm, 16000)       # 从 PCM 字节流

    Attributes:
        model_path: SenseVoiceSmall 模型目录
        device:     "cuda" / "cpu"
        language:   识别语言，默认 "zh"
        use_itn:    是否做逆文本正则化
    """

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        language: Optional[str] = None,
        use_itn: Optional[bool] = None,
        hotword: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path or MODEL_PATHS["asr"])
        self.device = device or ASR_CONFIG["device"]
        self.language = language or ASR_CONFIG["language"]
        self.use_itn = ASR_CONFIG["use_itn"] if use_itn is None else use_itn
        # 领域热词提示（空格分隔），告诉模型"这些词大概率会出现"，
        # 实测能明显减少「国脉」被写成「果脉」这类同音错字
        self.hotword = hotword

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"SenseVoiceSmall 模型不存在：{self.model_path}\n"
                f"请先运行：python scripts/download_models.py"
            )

        self.model = None
        self._load_model()

    # ------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------
    def _load_model(self) -> None:
        """加载 FunASR 模型（耗时操作，约 3~8 秒）。"""
        from funasr import AutoModel

        t0 = time.time()
        print(f"[ASR] 正在加载 SenseVoiceSmall ... ({self.model_path})")

        self.model = AutoModel(
            model=str(self.model_path),
            device=self.device,
            disable_update=True,      # 禁止联网检查更新，避免离线环境卡住
            hub="ms",                 # 使用 ModelScope 作为 hub
        )
        print(f"[ASR] 加载完成，用时 {time.time() - t0:.1f} s，设备 {self.device}")

    def warmup(self) -> None:
        """
        预热模型：用一段 0.1 秒静音跑一次推理。

        为什么需要：
            首次推理会触发算子编译/显存分配，耗时可达数秒。
            预热后真实交互的延迟才符合 <1s 的指标要求。
        """
        try:
            silence = np.zeros(1600, dtype=np.int16).tobytes()
            self.transcribe_bytes(silence, 16000)
            print("[ASR] 预热完成")
        except Exception as e:
            print(f"[ASR] 预热跳过（{e}）")

    # ------------------------------------------------------------
    # 识别
    # ------------------------------------------------------------
    def transcribe(self, audio_path: Union[str, Path]) -> str:
        """
        识别音频文件。

        Args:
            audio_path: WAV 文件路径（16kHz 单声道 16bit 最佳）

        Returns:
            str: 识别出的纯文本；失败返回空字符串
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"音频文件不存在：{audio_path}")
        return self._run(str(audio_path))

    def transcribe_bytes(self, pcm: bytes, sample_rate: int = 16000) -> str:
        """
        识别 PCM 字节流（先写临时 WAV 再识别）。

        Args:
            pcm:         原始 PCM 数据（int16）
            sample_rate: 采样率

        Returns:
            str: 识别文本
        """
        if not pcm:
            return ""

        tmp = Path(MODEL_PATHS["asr"]).parent.parent / "temp_files" / "_asr_tmp.wav"
        tmp.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm)

        return self._run(str(tmp))

    def _run(self, audio_input: str) -> str:
        """调用模型并返回清洗后的文本。"""
        t0 = time.time()
        try:
            kwargs = dict(
                input=audio_input,
                cache={},
                language=self.language,
                use_itn=self.use_itn,
                batch_size_s=ASR_CONFIG["batch_size_s"],
                merge_vad=True,
            )
            if self.hotword:
                kwargs["hotword"] = self.hotword
            res = self.model.generate(**kwargs)
            elapsed = time.time() - t0

            raw = self._extract_text(res)
            text = self._clean_result(raw)

            self.last_elapsed = elapsed
            if text:
                print(f"[ASR] {elapsed:.2f}s  {text}")
            return text
        except Exception as e:
            print(f"[ASR] 识别失败：{type(e).__name__}: {e}")
            return ""

    # ------------------------------------------------------------
    # 结果解析
    # ------------------------------------------------------------
    @staticmethod
    def _extract_text(res) -> str:
        """从 FunASR 返回结果中取出 text 字段。"""
        if not res:
            return ""
        if isinstance(res, list) and res:
            first = res[0]
            if isinstance(first, dict):
                return first.get("text", "")
            return str(first)
        if isinstance(res, dict):
            return res.get("text", "")
        return str(res)

    @staticmethod
    def _clean_result(raw_text: str) -> str:
        """
        清洗 SenseVoice 输出，去掉语言/情感/事件标签。

        原始:  <|zh|><|NEUTRAL|><|WITHBG|>你好，今天天气怎么样
        清洗后: 你好，今天天气怎么样
        """
        if not raw_text:
            return ""
        text = _TAG_PATTERN.sub("", raw_text)
        return text.strip()

    def __repr__(self) -> str:
        return f"ASREngine(model={self.model_path.name}, device={self.device}, lang={self.language})"


if __name__ == "__main__":
    # 自测：用一段静音验证链路能跑通（无声时返回空串属正常）
    import sys

    asr = ASREngine()
    asr.warmup()

    test_wav = Path(__file__).resolve().parent.parent / "outputs" / "test_audio.wav"
    if test_wav.exists():
        print(f"\n识别 {test_wav}:")
        print("  ->", asr.transcribe(test_wav))
    else:
        print(f"\n未找到 {test_wav}，请先运行 scripts/01_capture_audio.py")
