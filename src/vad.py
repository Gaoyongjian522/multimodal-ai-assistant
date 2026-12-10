"""
src/vad.py —— 语音活动检测（VAD）模块

职责：
    判断「什么时候开始说话」和「什么时候说完了」，把连续的麦克风音频流
    切成一句一句的语音段，交给 ASR 识别。

为什么需要它：
    不用 VAD 就只能按固定时长（如每 3 秒）切片——用户话没说完就被切断，
    或者录进一大段静音，体验极差。

三个关键机制（缺一不可）：
    1. 前置缓冲 PRE_ROLL_MS=240
       webrtcvad 判定「开始说话」有 1~2 帧延迟（30~60ms），
       若从判定点才开始录音，开头的字会被吃掉（"你好" → "好"）。
       做法：始终滚动保留最近 8 帧，检测到语音时先把这 8 帧补进语音段。

    2. 尾部保留 TAIL_PADDING_MS=120
       判定句尾后立即截断会切掉尾音（"谢谢" → "谢"）。
       做法：连续静音超阈值后，再收 4 帧才真正断句。

    3. 最短语音过滤 min_speech_duration_ms=500
       键盘声、咳嗽、桌椅响动都会让 VAD 判为语音。
       做法：语音段不足 17 帧（500ms）直接丢弃，不送 ASR。

参数取舍：
    aggressiveness = 2（不是 3）——模式 3 过于保守，
    说话过程中的自然停顿会被误判为句尾，导致频繁断句。
"""
from __future__ import annotations

import time
from collections import deque
from typing import Optional

import numpy as np

try:
    import webrtcvad
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "未找到 webrtcvad。安装方式：\n"
        "  pip install webrtcvad        （需 C++ 编译环境）\n"
        "  pip install webrtcvad-wheels （无编译环境时用这个，本项目采用）"
    ) from e


class VADProcessor:
    """
    基于 WebRTC VAD 的实时语音段检测器。

    典型用法::

        vad = VADProcessor()
        while True:
            frame = get_30ms_frame()          # 必须是 480 字节
            if vad.process_frame(frame):      # 返回 True = 一句话说完了
                segment = vad.get_segment()   # 取出完整语音段 PCM
                text = asr.transcribe(segment)

    Attributes:
        sample_rate:     采样率，必须 16000（webrtcvad 只支持 8k/16k/32k/48k）
        frame_size:      每帧采样点数，16000 × 30ms = 480
        silence_threshold: 连续静音多少帧判定为句尾，600ms / 30ms = 20 帧
        min_speech_frames: 最短语音帧数，500ms / 30ms ≈ 17 帧
    """

    FRAME_MS = 30           # VAD 帧时长（毫秒），webrtcvad 支持 10/20/30
    PRE_ROLL_MS = 240       # 前置缓冲：弥补 VAD 判定延迟，防止开头丢字
    TAIL_PADDING_MS = 120   # 尾部保留：避免尾音被切掉

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_duration_ms: int = 600,
        min_speech_duration_ms: int = 500,
        aggressiveness: int = 2,
        energy_gate_rms: Optional[float] = None,
        max_segment_ms: int = 15000,
    ) -> None:
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError(
                f"webrtcvad 只支持 8000/16000/32000/48000 Hz，收到 {sample_rate}"
            )

        self.sample_rate = sample_rate
        self.frame_size = int(sample_rate * self.FRAME_MS / 1000)   # 480
        self.frame_bytes = self.frame_size * 2                      # 960 字节

        self.silence_threshold = silence_duration_ms // self.FRAME_MS      # 20
        self.min_speech_frames = min_speech_duration_ms // self.FRAME_MS   # 17
        self.pre_roll_frames = self.PRE_ROLL_MS // self.FRAME_MS          # 8
        self.tail_frames = self.TAIL_PADDING_MS // self.FRAME_MS          # 4

        self.vad = webrtcvad.Vad(aggressiveness)

        # —— 能量门限：解决「噪声底太高 → VAD 全程判为语音 → 永不断句」——
        # energy_gate_rms=None 时自适应：噪声底用「最小值跟踪」估计——
        # 遇到更小的 RMS 立即下探，否则以极小步长向上漂移，
        # 这样连续说话时门限不会被语音抬高。门限 = max(噪声底 × 3, 300)。
        self.energy_gate_rms = energy_gate_rms
        self._floor_est: Optional[float] = None
        self._calib_left = 33    # 前 ~1s 仅做噪声底校准，不启用能量门限

        # —— 单句超长保护：一直检测不到静音时强制断句（兜底，保证系统必有响应）——
        self.max_segment_ms = max_segment_ms
        self.speech_ms = 0                             # 当前语音段已累计时长

        self.audio_buffer: list[bytes] = []          # 当前语音段
        self.rolling_buffer: deque = deque(maxlen=self.pre_roll_frames)  # 最近 8 帧
        self.silence_count = 0
        self.speech_frame_count = 0
        self.in_speech = False
        self.tail_remaining = 0

        # 统计信息
        self.stats = {"total_frames": 0, "speech_frames": 0, "segments": 0, "dropped": 0}

    # ------------------------------------------------------------
    # 核心：逐帧处理
    # ------------------------------------------------------------
    def process_frame(self, frame: bytes) -> bool:
        """
        处理一帧 30ms 音频。

        Args:
            frame: PCM 数据，长度必须等于 frame_bytes（16kHz 时为 960 字节）

        Returns:
            bool: True 表示一句话结束，可以调用 get_segment() 取走音频

        Raises:
            ValueError: 帧长度不对（webrtcvad 会直接抛错，这里提前拦截并给出提示）
        """
        if len(frame) != self.frame_bytes:
            raise ValueError(
                f"帧长度错误：期望 {self.frame_bytes} 字节"
                f"（{self.sample_rate}Hz × {self.FRAME_MS}ms × 2bytes），"
                f"实际 {len(frame)} 字节"
            )

        self.stats["total_frames"] += 1

        # 1) 无论是否语音，都滚入 rolling_buffer（前置缓冲的数据源）
        self.rolling_buffer.append(frame)

        # 2) 能量门限：先算本帧 RMS，再用自适应噪声底过滤纯噪声帧
        arr = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt((arr**2).mean()))

        # 噪声底估计：向下立即跟随，向上缓慢漂移（说话时不会被明显抬高）
        if self._floor_est is None:
            self._floor_est = rms
        elif rms < self._floor_est:
            self._floor_est = rms
        elif self._calib_left <= 0:
            self._floor_est += (rms - self._floor_est) * 0.0002

        # 校准期（前 ~1s）不启用能量门限，让 webrtcvad 自行判定
        if self._calib_left > 0:
            self._calib_left -= 1
            gate = None
        else:
            gate = max(self._floor_est * 3.0, 300.0)

        try:
            is_speech = self.vad.is_speech(frame, self.sample_rate)
        except Exception:
            is_speech = False

        if gate is not None and rms < gate:
            is_speech = False   # 能量不足，按静音处理（覆盖 webrtcvad 的判定）

        if is_speech:
            self.stats["speech_frames"] += 1

            # 3) 刚开始说话：先把 rolling_buffer 里的历史帧补进来
            if not self.in_speech:
                self.in_speech = True
                self.audio_buffer.extend(self.rolling_buffer)

            self.audio_buffer.append(frame)
            self.speech_frame_count += 1
            self.silence_count = 0
            self.tail_remaining = 0
            self.speech_ms += self.FRAME_MS

            # 单句超长强制断句：保证系统必有响应
            if self.speech_ms >= self.max_segment_ms:
                return True
            return False

        # 3) 静音帧
        if not self.in_speech:
            return False

        # 已在语音段中，还在收尾部保留帧
        if self.tail_remaining > 0:
            self.audio_buffer.append(frame)
            self.tail_remaining -= 1
            if self.tail_remaining == 0:
                return True          # 尾部收完 → 断句
            return False

        self.audio_buffer.append(frame)
        self.silence_count += 1

        # 4) 连续静音超阈值 → 进入尾部保留阶段
        if self.silence_count >= self.silence_threshold:
            self.tail_remaining = self.tail_frames
            self.silence_count = 0

        return False

    # ------------------------------------------------------------
    # 取段与重置
    # ------------------------------------------------------------
    def get_segment(self) -> bytes:
        """
        取出当前语音段并重置状态。

        Returns:
            bytes: 语音段 PCM；若时长不足最短语音阈值，返回 b""（表示丢弃）
        """
        segment = b"".join(self.audio_buffer)
        enough = self.speech_frame_count >= self.min_speech_frames

        if segment and enough:
            self.stats["segments"] += 1
        elif segment:
            self.stats["dropped"] += 1

        self.reset()
        return segment if enough else b""

    def reset(self) -> None:
        """清空所有缓冲与计数，回到初始状态（噪声底估计保留）。"""
        self.audio_buffer.clear()
        self.rolling_buffer.clear()
        self.silence_count = 0
        self.speech_frame_count = 0
        self.in_speech = False
        self.tail_remaining = 0
        self.speech_ms = 0

    # ------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------
    def get_duration(self, segment: bytes) -> float:
        """计算语音段时长（秒）。"""
        return len(segment) / 2 / self.sample_rate

    def get_stats(self) -> dict:
        """返回统计信息（用于测试报告）。"""
        total = max(self.stats["total_frames"], 1)
        floor = self._floor_est
        return {
            **self.stats,
            "speech_ratio": round(self.stats["speech_frames"] / total, 3),
            "noise_floor_rms": round(floor, 1) if floor is not None else None,
            "energy_gate_rms": round(max(floor * 3.0, 300.0), 1)
            if floor is not None
            else None,
        }

    def __repr__(self) -> str:
        return (
            f"VADProcessor(rate={self.sample_rate}, frame={self.frame_size}, "
            f"silence={self.silence_threshold}帧, min_speech={self.min_speech_frames}帧, "
            f"pre_roll={self.pre_roll_frames}帧, tail={self.tail_frames}帧)"
        )


if __name__ == "__main__":
    # 自测：用静音 + 白噪声模拟，验证断句与最短语音过滤
    import numpy as np

    vad = VADProcessor()
    print(vad)
    print(f"帧大小: {vad.frame_size} 采样点 = {vad.frame_bytes} 字节\n")

    def make_frame(kind: str) -> bytes:
        n = vad.frame_size
        if kind == "silence":
            data = np.zeros(n, dtype=np.int16)
        else:
            data = (np.random.randn(n) * 8000).astype(np.int16)
        return data.tobytes()

    print("场景1：10 帧静音（不应产生语音段）")
    for _ in range(10):
        vad.process_frame(make_frame("silence"))
    seg = vad.get_segment()
    print(f"  结果: {len(seg)} 字节 -> {'正确丢弃' if not seg else '错误：误触发'}\n")

    print("场景2：30 帧噪声（约 0.9s，应保留）+ 25 帧静音（应断句）")
    for _ in range(30):
        vad.process_frame(make_frame("noise"))
    ended = False
    for _ in range(25):
        if vad.process_frame(make_frame("silence")):
            ended = True
            break
    seg = vad.get_segment()
    print(f"  断句触发: {ended}")
    print(f"  语音段: {len(seg)} 字节，时长 {vad.get_duration(seg):.2f} s")
    print(f"  统计: {vad.get_stats()}")
