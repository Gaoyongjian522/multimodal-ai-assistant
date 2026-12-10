"""
src/audio_capture.py —— 麦克风实时音频采集模块

职责：
    作为整个语音交互链路的第一环，持续从麦克风读取 PCM 音频流，
    为阶段02 的 VAD（语音活动检测）与 ASR（语音识别）提供原始数据。

设计要点：
    1. 参数不硬编码，默认从 config.AUDIO_CONFIG 读取；
    2. 支持上下文管理器（with 语句），杜绝忘记释放声卡资源；
    3. 提供 list_input_devices() 静态方法，方便在多路麦克风中选设备；
    4. 读失败时抛出清晰的中文异常，而不是让程序静默崩溃。
"""
from __future__ import annotations

import time
import wave
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from config import AUDIO_CONFIG

# pyaudio 在部分环境导入失败，这里做一次友好提示
try:
    import pyaudio
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "未找到 pyaudio。请先安装：\n"
        "  Windows: pip install pipwin && pipwin install pyaudio\n"
        "        或 pip install pyaudio（需先装 Visual C++ Build Tools）\n"
        "  Linux  : sudo apt install portaudio19-dev && pip install pyaudio\n"
        "  macOS  : brew install portaudio && pip install pyaudio"
    ) from e


class AudioCapture:
    """
    麦克风音频采集器。

    典型用法（推荐，自动释放资源）::

        with AudioCapture() as mic:
            mic.start()
            chunk = mic.read_chunk()      # bytes，长度 = chunk * 2 字节

    手动用法::

        mic = AudioCapture()
        mic.start()
        try:
            data = mic.read_chunk()
        finally:
            mic.stop()

    Attributes:
        rate (int):     采样率，默认 16000 Hz（SenseVoice 要求）
        chunk (int):    每次读取的采样点数，默认 1024（约 64 ms）
        channels (int): 声道数，默认 1（单声道）
        format:         pyaudio 采样格式，固定 16 位有符号整型
    """

    def __init__(
        self,
        rate: int = AUDIO_CONFIG["rate"],
        chunk: int = AUDIO_CONFIG["chunk"],
        channels: int = AUDIO_CONFIG["channels"],
        input_device_index: Optional[int] = AUDIO_CONFIG["input_device_index"],
    ) -> None:
        self.rate = rate
        self.chunk = chunk
        self.channels = channels
        self.input_device_index = input_device_index

        # 16 bit 量化
        self.format = pyaudio.paInt16
        self.sample_width = pyaudio.get_sample_size(self.format)  # 固定为 2 字节

        self.pa: pyaudio.PyAudio = pyaudio.PyAudio()
        self.stream: Optional["pyaudio.Stream"] = None
        self._is_open = False

    # ------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------
    def start(self) -> "AudioCapture":
        """
        打开音频输入流。

        Raises:
            RuntimeError: 音频流已打开，或麦克风不可用/被占用。
        """
        if self._is_open:
            return self

        if self.input_device_index is None:
            # 未指定设备时，自动选择系统默认输入设备；找不到则报错但不崩
            default_idx = self.get_default_input_device_index()
            if default_idx is None:
                raise RuntimeError(
                    "未检测到可用的麦克风输入设备。\n"
                    "  · Windows: 设置 → 隐私和安全性 → 麦克风 → 允许应用访问麦克风\n"
                    "  · 若使用外接麦克风，请确认已插好\n"
                    "  · 可用 AudioCapture.list_input_devices() 查看全部设备"
                )
            self.input_device_index = default_idx

        try:
            self.stream = self.pa.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                input_device_index=self.input_device_index,
                frames_per_buffer=self.chunk,
            )
        except OSError as e:
            raise RuntimeError(
                f"打开麦克风失败（设备索引 {self.input_device_index}）：{e}\n"
                f"可用 AudioCapture.list_input_devices() 查看设备列表，"
                f"并在 config/settings.py 中设置 AUDIO_CONFIG['input_device_index']。"
            ) from e

        self._is_open = True
        return self

    def stop(self) -> None:
        """关闭音频流并释放 PyAudio 资源（幂等，可重复调用）。"""
        if self.stream is not None:
            try:
                if self.stream.is_active():
                    self.stream.stop_stream()
                self.stream.close()
            except Exception:
                pass  # 已关闭时忽略
            finally:
                self.stream = None

        if self.pa is not None:
            try:
                self.pa.terminate()
            except Exception:
                pass
            finally:
                self.pa = None

        self._is_open = False

    # ------------------------------------------------------------
    # 数据读取
    # ------------------------------------------------------------
    def read_chunk(self) -> bytes:
        """
        读取一块 PCM 音频数据（阻塞式）。

        Returns:
            bytes: 长度为 chunk * channels * 2 字节的原始 PCM 数据。

        Raises:
            RuntimeError: 未调用 start() 就读取。
        """
        if self.stream is None or not self._is_open:
            raise RuntimeError("音频流未打开，请先调用 start()")

        # exception_on_overflow=False：CPU 繁忙丢帧时不抛异常，保证采集不中断
        return self.stream.read(self.chunk, exception_on_overflow=False)

    def read_chunk_np(self) -> np.ndarray:
        """
        读取一块音频并转为 float32 numpy 数组，范围 [-1.0, 1.0]。

        供 VAD / 特征提取直接使用，省去每个模块重复转换。
        """
        raw = self.read_chunk()
        pcm = np.frombuffer(raw, dtype=np.int16)
        return pcm.astype(np.float32) / 32768.0

    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterator[bytes]:
        """
        生成器：持续产出音频块。

        Args:
            max_chunks: 最多产出多少块；None 表示直到外部 break。

        Yields:
            bytes: 每个音频块。
        """
        count = 0
        while max_chunks is None or count < max_chunks:
            yield self.read_chunk()
            count += 1

    def record_seconds(self, seconds: float, verbose: bool = False) -> bytes:
        """
        录制指定时长的音频，返回完整 PCM 数据。

        Args:
            seconds: 录音时长（秒）
            verbose: 是否打印进度

        Returns:
            bytes: 拼接后的 PCM 数据
        """
        total_chunks = int(self.rate / self.chunk * seconds)
        frames: list[bytes] = []
        t0 = time.time()

        for i in range(total_chunks):
            frames.append(self.read_chunk())
            if verbose and (i + 1) % (self.rate // self.chunk) == 0:
                print(f"    ...已录制 {i + 1} / {total_chunks} 块")

        if verbose:
            print(f"    录制结束，实际耗时 {time.time() - t0:.2f} s")
        return b"".join(frames)

    def save_wav(self, pcm_data: bytes, save_path: "str | Path") -> Path:
        """
        把 PCM 数据写成标准 WAV 文件（16 kHz / 单声道 / 16 bit）。

        Args:
            pcm_data: 原始 PCM 字节流
            save_path: 输出路径

        Returns:
            Path: 实际写入的文件路径
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with wave.open(str(save_path), "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.rate)
            wf.writeframes(pcm_data)

        return save_path

    # ------------------------------------------------------------
    # 设备工具
    # ------------------------------------------------------------
    @staticmethod
    def list_input_devices() -> list[dict]:
        """
        列出系统中所有可用的音频输入设备。

        Returns:
            list[dict]: 每项含 index / name / channels / sample_rate
        """
        devices: list[dict] = []
        pa = pyaudio.PyAudio()
        try:
            for i in range(pa.get_device_count()):
                info = pa.get_device_info_by_index(i)
                # maxInputChannels > 0 说明是输入设备
                if int(info.get("maxInputChannels", 0)) > 0:
                    devices.append(
                        {
                            "index": i,
                            "name": info.get("name", "unknown"),
                            "channels": int(info.get("maxInputChannels", 0)),
                            "sample_rate": int(info.get("defaultSampleRate", 0)),
                        }
                    )
        finally:
            pa.terminate()
        return devices

    @classmethod
    def get_default_input_device_index(cls) -> Optional[int]:
        """获取系统默认输入设备索引；没有则返回 None。"""
        devices = cls.list_input_devices()
        if not devices:
            return None
        pa = pyaudio.PyAudio()
        try:
            try:
                info = pa.get_default_input_device_info()
                return int(info["index"])
            except OSError:
                return devices[0]["index"]
        finally:
            pa.terminate()

    # ------------------------------------------------------------
    # 上下文管理器
    # ------------------------------------------------------------
    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def __del__(self) -> None:  # pragma: no cover
        # 兜底释放，避免异常退出时占用声卡
        try:
            if getattr(self, "stream", None) is not None:
                self.stop()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"AudioCapture(rate={self.rate}, chunk={self.chunk}, "
            f"channels={self.channels}, device={self.input_device_index}, "
            f"open={self._is_open})"
        )


if __name__ == "__main__":
    # 模块自测：列设备 + 录 3 秒并统计波形特征
    print("=" * 60)
    print("音频输入设备列表：")
    print("=" * 60)
    for d in AudioCapture.list_input_devices():
        print(f"  [{d['index']}] {d['name']}  (声道 {d['channels']}, {d['sample_rate']} Hz)")

    print()
    print("开始采集 3 秒音频，请对着麦克风说话……")
    with AudioCapture() as mic:
        pcm = mic.record_seconds(3.0, verbose=True)

    arr = np.frombuffer(pcm, dtype=np.int16)
    print()
    print(f"采样点数 : {len(arr)}")
    print(f"时长     : {len(arr) / 16000:.2f} s")
    print(f"最大值   : {arr.max()}")
    print(f"最小值   : {arr.min()}")
    print(f"RMS 能量 : {np.sqrt((arr.astype(np.float64) ** 2).mean()):.1f}")
    print("提示：RMS 若接近 0，说明麦克风被静音或选错了设备。")
