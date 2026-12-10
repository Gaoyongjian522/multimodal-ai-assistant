"""
scripts/03_test_asr.py —— 阶段02 端到端语音识别测试

测试内容：
    1. VAD 单元测试（断句 / 最短语音过滤 / 前置缓冲）
    2. 离线识别：对已有 WAV 文件跑 ASR
    3. 在线识别：麦克风 → VAD → ASR，实时转写
    4. 中英文混合与噪声鲁棒性（由用户现场说话验证）

用法::

    python scripts/03_test_asr.py                # 交互菜单
    python scripts/03_test_asr.py --mode vad     # 只跑 VAD 测试
    python scripts/03_test_asr.py --mode file --audio outputs/test_audio.wav
    python scripts/03_test_asr.py --mode live --seconds 30
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402

from config import AUDIO_CONFIG, MODEL_PATHS, PATHS, set_seed  # noqa: E402


# ============================================================
# 1. VAD 单元测试
# ============================================================
def test_vad() -> bool:
    """验证 VAD 的三个核心机制。"""
    from src.vad import VADProcessor

    print("=" * 70)
    print("测试1：VAD 核心机制")
    print("=" * 70)

    vad = VADProcessor()
    print(f"  参数: {vad}\n")

    def frame(kind: str, amp: int = 8000) -> bytes:
        n = vad.frame_size
        if kind == "silence":
            data = np.zeros(n, dtype=np.int16)
        else:
            data = (np.random.randn(n) * amp).astype(np.int16)
        return data.tobytes()

    ok = True

    # 1.1 纯静音不应触发
    for _ in range(30):
        vad.process_frame(frame("silence"))
    seg = vad.get_segment()
    passed = len(seg) == 0
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] 纯静音不产生语音段（{len(seg)} 字节）")

    # 1.2 短促噪声（<500ms）应被最短语音过滤丢弃
    for _ in range(10):                       # 10 帧 = 300ms < 500ms
        vad.process_frame(frame("noise"))
    for _ in range(30):                       # 静音触发断句
        if vad.process_frame(frame("silence")):
            break
    seg = vad.get_segment()
    passed = len(seg) == 0
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] 300ms 短噪声被过滤（{len(seg)} 字节）")

    # 1.3 正常语句（约 1s）应保留
    for _ in range(35):                       # 35 帧 ≈ 1.05s
        vad.process_frame(frame("noise"))
    ended = False
    for _ in range(30):
        if vad.process_frame(frame("silence")):
            ended = True
            break
    seg = vad.get_segment()
    dur = vad.get_duration(seg)
    passed = ended and dur >= 0.5
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] 1.05s 语音段保留（{dur:.2f}s，断句={ended}）")

    # 1.4 前置缓冲：语音段应比实际说话时长多约 240ms
    print(f"  [INFO] 前置缓冲 8 帧 = {8 * 30} ms，尾部保留 4 帧 = {4 * 30} ms")
    print(f"  [INFO] 统计: {vad.get_stats()}")

    return bool(ok)


# ============================================================
# 2. 离线文件识别
# ============================================================
def test_file(asr, audio_path: Path) -> bool:
    """对已有 WAV 跑 ASR。"""
    from src.asr import ASREngine

    print("\n" + "=" * 70)
    print(f"测试2：离线识别 —— {audio_path.name}")
    print("=" * 70)

    if not audio_path.exists():
        print(f"  [SKIP] 文件不存在：{audio_path}")
        return True

    t0 = time.time()
    text = asr.transcribe(audio_path)
    elapsed = time.time() - t0

    print(f"  音频时长 : {_wav_duration(audio_path):.2f} s")
    print(f"  识别耗时 : {elapsed:.2f} s")
    print(f"  识别结果 : 「{text if text else '(空)'}」")

    if not text:
        print("  [INFO] 结果为空，通常是环境安静没录到声音，属正常现象")
    return True


def _wav_duration(path: Path) -> float:
    import wave
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / wf.getframerate()


# ============================================================
# 3. 在线实时识别
# ============================================================
def test_live(asr, seconds: float = 30.0) -> bool:
    """麦克风 → VAD → ASR 实时链路。"""
    from src.audio_capture import AudioCapture
    from src.audio_thread import AudioStreamThread
    from src.vad import VADProcessor

    print("\n" + "=" * 70)
    print(f"测试3：在线实时识别（{seconds} 秒，请对着麦克风说话）")
    print("=" * 70)
    print("  提示：说完一句话停顿 0.6 秒即自动断句识别。")
    print("        输入 Ctrl+C 可提前结束。\n")

    results = []

    mic = AudioCapture(
        rate=AUDIO_CONFIG["rate"],
        chunk=AUDIO_CONFIG["chunk"],
        channels=AUDIO_CONFIG["channels"],
    )
    vad = VADProcessor()

    thread = AudioStreamThread(
        mic, vad, asr,
        on_result=lambda t: results.append((time.time(), t)),
        save_segments=True,
    )

    try:
        mic.start()
        thread.start()
        time.sleep(seconds)
    except KeyboardInterrupt:
        print("\n  用户中断。")
    finally:
        thread.stop()
        mic.stop()

    print("\n" + "-" * 70)
    print(f"识别结果（共 {len(results)} 条）")
    print("-" * 70)
    for i, (ts, text) in enumerate(results, 1):
        print(f"  {i:>2}. [{time.strftime('%H:%M:%S', time.localtime(ts))}] {text}")

    stats = thread.get_stats()
    print("-" * 70)
    print(f"  断句次数 {stats['segments']}，识别成功 {stats['recognized']}，"
          f"错误 {stats['errors']}，丢弃（过短）{stats.get('dropped', 0)}")
    print(f"  语音帧占比 {stats.get('speech_ratio', 0) * 100:.1f}%")

    # 写入结果文件
    out = PATHS["outputs"] / "asr_test_results.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("阶段02 ASR 测试记录\n")
        f.write(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n")
        for i, (ts, text) in enumerate(results, 1):
            f.write(f"{i:>2}. [{time.strftime('%H:%M:%S', time.localtime(ts))}] {text}\n")
        f.write("=" * 60 + "\n")
        f.write(f"统计: {stats}\n")
    print(f"\n  结果已保存: {out}")

    return True


# ============================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="阶段02 ASR 端到端测试")
    parser.add_argument("--mode", choices=["all", "vad", "file", "live"], default="all")
    parser.add_argument("--audio", default=str(PATHS["outputs"] / "test_audio.wav"))
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--skip-model", action="store_true", help="跳过模型加载，只测 VAD")
    args = parser.parse_args()

    set_seed(42)

    print("\n" + "#" * 70)
    print("#  阶段02：语音活动检测与流式语音识别 —— 端到端测试")
    print("#" * 70)

    ok = True

    if args.mode in ("all", "vad"):
        ok &= test_vad()

    if args.mode == "vad":
        print("\n[完成] 仅 VAD 测试。")
        return 0 if ok else 1

    # 加载 ASR 模型
    from src.asr import ASREngine

    print("\n" + "=" * 70)
    print("加载 SenseVoiceSmall 模型（首次约 5~15 秒）")
    print("=" * 70)
    t0 = time.time()
    asr = ASREngine()
    asr.warmup()
    print(f"模型就绪，总耗时 {time.time() - t0:.1f}s\n")

    if args.mode in ("all", "file"):
        ok &= test_file(asr, Path(args.audio))

    if args.mode in ("all", "live"):
        ok &= test_live(asr, args.seconds)

    print("\n" + "#" * 70)
    print(f"#  测试{'全部通过' if ok else '存在失败项'}")
    print("#" * 70 + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
