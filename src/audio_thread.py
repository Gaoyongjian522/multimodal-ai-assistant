"""
src/audio_thread.py —— 音频采集流水线线程

职责：
    把「麦克风采集 → VAD 断句 → ASR 识别 → 文本回调」串成一条流水线，
    运行在独立线程中，不阻塞 UI。

为什么必须是独立线程：
    AudioCapture.read_chunk() 是阻塞调用。若放在 UI 主线程里，
    界面会在等音频数据的过程中完全卡死。

线程安全设计：
    · 用 threading.Event 作为停止信号，而不是 while True + 全局变量
    · 识别结果通过回调函数返回，子线程绝不直接操作 UI 组件
    · 麦克风拔出 / ASR 异常时捕获后继续循环，不崩线程
"""
from __future__ import annotations

import threading
import time
import wave
from pathlib import Path
from typing import Callable, Optional

from config import AUDIO_CONFIG, PATHS


class AudioStreamThread(threading.Thread):
    """
    音频流水线线程。

    数据流::

        AudioCapture.read_chunk()  每次 1024 采样点（2048 字节）
            → 累积到 960 字节（=480 采样点 =30ms）凑成一帧
            → VADProcessor.process_frame()
            → 返回 True 时取出语音段 → 存 WAV → ASR → on_result(text)

    用法::

        thread = AudioStreamThread(mic, vad, asr, on_result=print)
        thread.start()
        ...
        thread.stop()      # 安全停止（join 最多等 3 秒）

    Attributes:
        on_result:   识别成功回调，签名 (text: str) -> None
        on_segment:  断句回调（可选），签名 (wav_path: Path, duration: float) -> None
        on_error:    异常回调（可选），签名 (exc: Exception) -> None
    """

    def __init__(
        self,
        audio_capture,
        vad_processor,
        asr_engine,
        on_result: Optional[Callable[[str], None]] = None,
        on_segment: Optional[Callable[[Path, float], None]] = None,
        on_error: Optional[Callable[[Exception], None]] = None,
        save_segments: bool = True,
        text_corrector: Optional[Callable[[str], str]] = None,
    ) -> None:
        super().__init__(daemon=True)
        self.capture = audio_capture
        self.vad = vad_processor
        self.asr = asr_engine
        self.on_result = on_result
        self.on_segment = on_segment
        self.on_error = on_error
        self.save_segments = save_segments
        # 后置纠错：把同音错字（果脉→国脉）改回知识库里的正确写法
        self.text_corrector = text_corrector

        self._stop_event = threading.Event()
        self._paused = threading.Event()   # 暂停时不识别（但仍在采集）

        # 30ms 一帧 = 480 采样点 = 960 字节
        self.frame_bytes = self.vad.frame_bytes
        self._pending = b""

        # 断句音频保存目录
        self.segment_dir = PATHS["outputs"] / "audio"
        self.segment_dir.mkdir(parents=True, exist_ok=True)
        self._seg_index = 0

        self.stats = {"segments": 0, "recognized": 0, "errors": 0}

    # ------------------------------------------------------------
    # 主循环
    # ------------------------------------------------------------
    def run(self) -> None:
        """线程主体：采集 → VAD → 断句 → ASR → 回调。"""
        print("[AudioThread] 启动")

        while not self._stop_event.is_set():
            try:
                data = self.capture.read_chunk()
            except Exception as e:
                self._handle_error(e)
                time.sleep(0.1)
                continue

            if not data:
                continue

            # 把 1024 采样点（2048 字节）切成 960 字节的 VAD 帧
            self._pending += data
            while len(self._pending) >= self.frame_bytes:
                frame = self._pending[: self.frame_bytes]
                self._pending = self._pending[self.frame_bytes:]

                if self._paused.is_set():
                    continue

                if self.vad.process_frame(frame):
                    self._on_sentence_end()

        print("[AudioThread] 已停止")

    def _on_sentence_end(self) -> None:
        """一句话结束：取段 → 过滤 → 存盘 → 识别 → 回调。"""
        segment = self.vad.get_segment()
        if not segment:
            return    # 太短，被最短语音过滤丢弃

        duration = self.vad.get_duration(segment)
        self.stats["segments"] += 1

        wav_path = None
        if self.save_segments:
            wav_path = self._save_wav(segment)
            if self.on_segment:
                try:
                    self.on_segment(wav_path, duration)
                except Exception:
                    pass

        try:
            t0 = time.time()
            raw = self.asr.transcribe_bytes(segment, AUDIO_CONFIG["rate"])
            text = self._correct(raw)
            elapsed = time.time() - t0

            if self._is_meaningful(text):
                self.stats["recognized"] += 1
                print(f"[AudioThread] 识别完成 {elapsed:.2f}s，音频时长 {duration:.2f}s")
                if self.on_result:
                    self.on_result(text)
        except Exception as e:
            self._handle_error(e)

    def _correct(self, text: str) -> str:
        """用领域词表纠正同音错字；未配置纠错器或出错时原样返回。"""
        if not text or self.text_corrector is None:
            return text
        try:
            fixed = self.text_corrector(text)
        except Exception as e:  # noqa: BLE001
            self.stats["errors"] += 1
            print(f"[AudioThread] 纠错失败：{type(e).__name__}: {e}")
            return text
        if fixed != text:
            print(f"[AudioThread] 纠错：{text!r} -> {fixed!r}")
        return fixed

    @staticmethod
    def _is_meaningful(text: str) -> bool:
        """过滤纯标点/空白结果——环境噪声常被 ASR 识别成单个句号。"""
        return any(ch.isalnum() or "\u4e00" <= ch <= "\u9fff" for ch in text)

    def _save_wav(self, pcm: bytes) -> Path:
        """把语音段存成 WAV（便于复盘和测试留档）。"""
        self._seg_index += 1
        path = self.segment_dir / f"test_asr_{self._seg_index:03d}.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(AUDIO_CONFIG["channels"])
            wf.setsampwidth(2)
            wf.setframerate(AUDIO_CONFIG["rate"])
            wf.writeframes(pcm)
        return path

    def _handle_error(self, exc: Exception) -> None:
        """异常处理：计数 + 回调，不让线程死掉。"""
        self.stats["errors"] += 1
        print(f"[AudioThread] 错误：{type(exc).__name__}: {exc}")
        if self.on_error:
            try:
                self.on_error(exc)
            except Exception:
                pass

    # ------------------------------------------------------------
    # 控制
    # ------------------------------------------------------------
    def stop(self, timeout: float = 3.0) -> None:
        """安全停止线程并等待结束。"""
        self._stop_event.set()
        self.join(timeout=timeout)

    def pause(self) -> None:
        """暂停识别（仍在采集，只是不送 VAD）。用于 TTS 播放时避免自拾音。"""
        self._paused.set()
        self.vad.reset()

    def resume(self) -> None:
        """恢复识别。"""
        self._paused.clear()
        self.vad.reset()

    @property
    def is_paused(self) -> bool:
        return self._paused.is_set()

    def get_stats(self) -> dict:
        return {**self.stats, **self.vad.get_stats()}

    def __repr__(self) -> str:
        return (
            f"AudioStreamThread(running={self.is_alive()}, "
            f"paused={self.is_paused}, segments={self.stats['segments']})"
        )
