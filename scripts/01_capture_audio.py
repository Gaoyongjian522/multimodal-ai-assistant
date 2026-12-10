"""
scripts/01_capture_audio.py —— 麦克风音频采集测试（阶段01 验收项 1.4）

做什么：
    从麦克风采集 5 秒音频，保存为 outputs/test_audio.wav，并打印波形特征。

为什么：
    验证「麦克风 → PyAudio → PCM → WAV」这条链路通畅，
    这是后续 VAD（阶段02）与 ASR 的数据来源。

用法::

    python scripts/01_capture_audio.py                # 默认录 5 秒
    python scripts/01_capture_audio.py --seconds 10   # 录 10 秒
    python scripts/01_capture_audio.py --list-devices # 只列出音频输入设备
    python scripts/01_capture_audio.py --device 2     # 指定设备索引

产物：
    outputs/test_audio.wav
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from config import AUDIO_CONFIG, PATHS  # noqa: E402
from src.audio_capture import AudioCapture  # noqa: E402


def analyze_waveform(pcm: np.ndarray, rate: int) -> dict:
    """
    分析音频波形特征。

    Args:
        pcm:  int16 采样点数组
        rate: 采样率

    Returns:
        dict: 包含时长、峰值、RMS、静音占比等特征
    """
    duration = len(pcm) / rate
    peak = int(np.abs(pcm).max())
    rms = float(np.sqrt((pcm.astype(np.float64) ** 2).mean()))

    # 分帧能量，用于估算「有声帧」占比
    frame_len = int(rate * 0.02)  # 20 ms 一帧
    if len(pcm) >= frame_len:
        n_frames = len(pcm) // frame_len
        frames = pcm[: n_frames * frame_len].reshape(n_frames, frame_len)
        frame_rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
        # 以最大帧能量的 5% 作为有声阈值
        threshold = max(frame_rms.max() * 0.05, 50.0)
        voiced_ratio = float((frame_rms > threshold).mean())
    else:
        voiced_ratio = 0.0

    return {
        "duration": duration,
        "samples": len(pcm),
        "peak": peak,
        "rms": rms,
        "voiced_ratio": voiced_ratio,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="麦克风音频采集测试")
    parser.add_argument(
        "--seconds",
        type=float,
        default=AUDIO_CONFIG["record_seconds"],
        help=f"录音时长（秒），默认 {AUDIO_CONFIG['record_seconds']}",
    )
    parser.add_argument("--device", type=int, default=None, help="音频输入设备索引")
    parser.add_argument(
        "--output",
        type=str,
        default=str(PATHS["outputs"] / "test_audio.wav"),
        help="输出 WAV 路径",
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="只列出可用音频输入设备并退出"
    )
    args = parser.parse_args()

    # ---------- 只列设备 ----------
    if args.list_devices:
        devices = AudioCapture.list_input_devices()
        print("\n可用音频输入设备：")
        if not devices:
            print("  （无）")
            return 1
        for d in devices:
            print(
                f"  [{d['index']}] {d['name']}  "
                f"(声道 {d['channels']}, {d['sample_rate']} Hz)"
            )
        print()
        return 0

    print("=" * 70)
    print("阶段01 · 音频采集测试")
    print("=" * 70)
    print(f"  采样率   : {AUDIO_CONFIG['rate']} Hz")
    print(f"  块大小   : {AUDIO_CONFIG['chunk']} 采样点")
    print(f"  声道数   : {AUDIO_CONFIG['channels']}")
    print(f"  位深     : {AUDIO_CONFIG['format_width'] * 8} bit")
    print(f"  录音时长 : {args.seconds} s")
    print(f"  输出文件 : {args.output}")
    print("=" * 70)

    # ---------- 采集 ----------
    mic = AudioCapture(
        rate=AUDIO_CONFIG["rate"],
        chunk=AUDIO_CONFIG["chunk"],
        channels=AUDIO_CONFIG["channels"],
        input_device_index=args.device,
    )

    try:
        mic.start()
        device_idx = mic.input_device_index
        print(f"\n已打开麦克风（设备索引 {device_idx}）")

        print(f"\n请在 {args.seconds} 秒内对着麦克风说话……")
        for i in range(3, 0, -1):
            print(f"  {i}...")
            time.sleep(0.6)
        print("  >>> 开始录音 <<<\n")

        pcm_bytes = mic.record_seconds(args.seconds, verbose=True)
        mic.stop()
    except KeyboardInterrupt:
        print("\n\n用户中断。")
        mic.stop()
        return 1
    except Exception as e:
        mic.stop()
        print(f"\n[错误] 音频采集失败：{e}")
        print("排查建议：")
        print("  1. 运行 python scripts/01_capture_audio.py --list-devices 查看设备")
        print("  2. Windows: 设置 → 隐私和安全性 → 麦克风 → 开启「允许应用访问麦克风」")
        print("  3. 用 --device N 指定正确的设备索引")
        return 1

    # ---------- 保存 ----------
    out_path = mic.save_wav(pcm_bytes, args.output)

    # ---------- 分析并打印 ----------
    pcm = np.frombuffer(pcm_bytes, dtype=np.int16)
    info = analyze_waveform(pcm, AUDIO_CONFIG["rate"])

    print("\n" + "-" * 70)
    print("采集结果")
    print("-" * 70)
    print(f"  文件         : {out_path}")
    print(f"  文件大小     : {out_path.stat().st_size / 1024:.1f} KB")
    print(f"  采样点数     : {info['samples']}")
    print(f"  实际时长     : {info['duration']:.2f} s")
    print(f"  峰值振幅     : {info['peak']}  (16bit 满量程 32767)")
    print(f"  RMS 能量     : {info['rms']:.1f}")
    print(f"  有声帧占比   : {info['voiced_ratio'] * 100:.1f} %")
    print("-" * 70)

    # ---------- 质量提示 ----------
    if info["rms"] < 30:
        print("\n[警告] RMS 能量过低，可能原因：")
        print("  · 麦克风被静音或音量太小")
        print("  · 选错了设备（用 --device 指定）")
        print("  · 环境过于安静")
        print("请用播放器打开 WAV 文件确认是否录到了声音。")
    elif info["peak"] >= 32000:
        print("\n[警告] 峰值接近满量程，存在削波失真，请离麦克风远一点或降低系统音量。")
    else:
        print("\n[通过] 音频采集正常，WAV 文件已保存。")
        print("      请用系统播放器打开该 WAV 验证声音内容。")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
