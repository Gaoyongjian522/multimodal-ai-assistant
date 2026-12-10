"""
src/tts.py —— 语音合成（TTS）模块

职责：
    把文本合成为语音（MP3），支持中文 / 英文自动选择音色。

为什么用 edge-tts：
    基于微软 Azure 的在线语音合成服务，免费、音质好、安装只是一个纯 Python 包，
    不需要像 pyttsx3 那样依赖系统语音引擎（Windows SAPI 的中文音色很差）。
    代价是需要联网——实际部署环境要准备离线预案（至少保证文字回答可用）。

语言检测为什么不用 langid：
    langid 需要编译且体积不小。本项目 TTS 输入绝大多数是中文回答，
    用「中文字符占比」做启发式判断足够准，且零依赖、无编译负担。
    规则：中文字符占比 > 20% 判为中文，否则英文。
"""
from __future__ import annotations

import asyncio
import re
import time
from pathlib import Path
from typing import Optional

from config import PATHS


class TTSEngine:
    """
    edge-tts 语音合成引擎。

    用法::

        tts = TTSEngine()
        path = tts.synthesize_sync("你好，我是多模态AI助手")
        tts.play(path)
    """

    # 中英文标点，用于分句
    # 前半段：中文/全角标点后直接切
    # 后半段：英文 . ! ? 后紧跟空白时切（避免把 "3.14"、"Mr." 切开）
    _SENT_SPLIT = re.compile(r"(?<=[。！？；…\n])|(?<=[.!?])(?=\s)")

    def __init__(
        self,
        output_dir: Optional[Path] = None,
        zh_voice: str = "zh-CN-XiaoxiaoNeural",
        en_voice: str = "en-US-JennyNeural",
    ) -> None:
        self.output_dir = Path(output_dir or PATHS["temp_files"])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.zh_voice = zh_voice
        self.en_voice = en_voice
        self._mixer_ready = False

    # ------------------------------------------------------------
    # 语言检测
    # ------------------------------------------------------------
    @staticmethod
    def detect_language(text: str) -> str:
        """
        检测文本主体语言。

        Returns:
            "zh" 或 "en"
        """
        if not text:
            return "zh"
        zh_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        ratio = zh_count / max(len(text), 1)
        return "zh" if ratio > 0.2 else "en"

    def get_voice(self, text: str) -> str:
        """按文本语言返回音色。"""
        return self.zh_voice if self.detect_language(text) == "zh" else self.en_voice

    # ------------------------------------------------------------
    # 合成
    # ------------------------------------------------------------
    async def synthesize(
        self,
        text: str,
        output_path: Optional[Path] = None,
        voice: Optional[str] = None,
    ) -> Path:
        """
        异步合成语音（edge-tts 是 async API）。

        Returns:
            Path: 生成的 MP3 路径
        """
        import edge_tts

        text = (text or "").strip()
        if not text:
            raise ValueError("合成文本为空")

        output_path = Path(output_path or self.output_dir / f"tts_{int(time.time() * 1000)}.mp3")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        voice = voice or self.get_voice(text)
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(str(output_path))
        return output_path

    def synthesize_sync(
        self,
        text: str,
        output_path: Optional[Path] = None,
        voice: Optional[str] = None,
    ) -> Optional[Path]:
        """
        同步封装：在独立事件循环中调用异步方法。

        为什么需要：
            业务代码（播放器线程）是同步的，而 edge-tts 是 async，
            这里做一层桥接，外部无需关心 asyncio。
        """
        try:
            return asyncio.run(self.synthesize(text, output_path, voice))
        except Exception as e:
            print(f"[TTS] 合成失败：{type(e).__name__}: {e}")
            return None

    # ------------------------------------------------------------
    # 分句
    # ------------------------------------------------------------
    def split_sentences(self, text: str) -> list[str]:
        """
        按标点把长文本切成句子（流式播放的基础）。

        为什么分句：
            等全部文本生成完再合成，首句延迟可达 10 秒以上。
            分句后每生成完一句就送进队列，1~2 秒内能出声。
        """
        text = (text or "").strip()
        if not text:
            return []
        parts = self._SENT_SPLIT.split(text)
        return [p.strip() for p in parts if p.strip()]

    # ------------------------------------------------------------
    # 播放
    # ------------------------------------------------------------
    def init_mixer(self) -> bool:
        """
        在主线程预初始化音频设备。

        为什么必须在主线程做：
            SDL/pygame 的音频子系统在非主线程首次初始化时，会和 Qt 争抢
            音频设备，Windows 上极易引发无堆栈的进程级崩溃（"闪退"）。
            正确做法：程序启动时在主线程初始化一次，
            之后播放线程只调用 play/stop，不再触发初始化。
        """
        return self._ensure_mixer()

    def _ensure_mixer(self) -> bool:
        """初始化 pygame mixer（只需一次）。"""
        if self._mixer_ready:
            return True
        try:
            import pygame

            pygame.mixer.init(frequency=24000)
            self._mixer_ready = True
            return True
        except Exception as e:
            print(f"[TTS] mixer 初始化失败：{e}")
            return False

    def play_async(self, audio_path) -> bool:
        """
        非阻塞播放：只 load + play，立即返回。

        为什么单独加这个方法：
            原来的 play(wait=True) 会在调用线程里用 pygame.time.Clock().tick() 忙等，
            而 Clock 会创建 SDL 定时器。在 Qt 主线程之外创建 SDL 定时器，
            Windows 上极易触发无堆栈崩溃——表现就是"说完话就闪退"。
            现在改成：播放由主线程执行，等待用 time.sleep 轮询。
        """
        import pygame

        if not self._ensure_mixer():
            return False
        try:
            pygame.mixer.music.load(str(audio_path))
            pygame.mixer.music.play()
            return True
        except Exception as e:
            print(f"[TTS] 播放失败：{e}")
            return False

    def play(self, audio_path: Path, wait: bool = True) -> bool:
        """播放 MP3 文件。"""
        import pygame

        if not self._ensure_mixer():
            return False
        try:
            pygame.mixer.music.load(str(audio_path))
            pygame.mixer.music.play()
            if wait:
                while pygame.mixer.music.get_busy():
                    pygame.time.Clock().tick(20)
            return True
        except Exception as e:
            print(f"[TTS] 播放失败：{e}")
            return False

    def speak(self, text: str) -> bool:
        """一步到位：合成 + 播放。"""
        path = self.synthesize_sync(text)
        return self.play(path) if path else False

    def stop(self) -> None:
        """停止播放。"""
        try:
            import pygame

            if self._mixer_ready:
                pygame.mixer.music.stop()
        except Exception:
            pass

    def quit(self) -> None:
        """释放 mixer 资源（程序退出时调用）。"""
        try:
            import pygame

            if self._mixer_ready:
                pygame.mixer.quit()
                self._mixer_ready = False
        except Exception:
            pass

    def __repr__(self) -> str:
        return f"TTSEngine(zh={self.zh_voice}, en={self.en_voice})"


if __name__ == "__main__":
    tts = TTSEngine()
    print(tts)

    demo = "你好，我是多模态AI助手，很高兴为你服务。今天天气不错。"
    print("分句结果：", tts.split_sentences(demo))
    print("检测语言：", tts.detect_language(demo))

    p = tts.synthesize_sync(demo, PATHS["outputs"] / "tts_test_zh.mp3")
    print("生成：", p)
    if p:
        tts.play(p)
    tts.quit()
