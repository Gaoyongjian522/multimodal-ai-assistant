"""
scripts/07_test_tts.py —— 阶段04 语音合成测试

测试内容：
    1. 语言检测（中文 / 英文）
    2. 分句（流式播放的基础）
    3. 中文合成 + 英文合成
    4. 流式播放：分句入队，逐句播放
    5. 临时文件清理验证

注意：
    edge-tts 依赖微软在线服务，需要联网。
    断网时脚本会报错——这是阶段06 要求准备离线预案的原因。

用法::

    python scripts/07_test_tts.py
    python scripts/07_test_tts.py --no-play     # 只合成不播放
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import PATHS, set_seed  # noqa: E402

ZH_TEXT = "你好，我是多模态AI助手，很高兴为你服务。我可以陪你聊天，也可以帮你解答问题。"
EN_TEXT = "Hello, I am a multimodal AI assistant. Nice to meet you."
MIX_TEXT = "你好，我是多模态AI助手。I can speak English too. 今天天气不错，适合出门走走。"


def main() -> int:
    ap = argparse.ArgumentParser(description="阶段04 TTS 测试")
    ap.add_argument("--no-play", action="store_true", help="只合成不播放")
    args = ap.parse_args()

    set_seed(42)

    print("\n" + "#" * 70)
    print("#  阶段04：语音合成（edge-tts）测试")
    print("#" * 70)

    from src.tts import TTSEngine
    from src.tts_player import StreamingTTSPlayer

    tts = TTSEngine(output_dir=PATHS["temp_files"])
    print(f"\n  {tts}")

    # ---------------- 1. 语言检测 ----------------
    print("\n" + "=" * 70)
    print("测试1：语言检测")
    print("=" * 70)
    ok = True
    for text, expect in [(ZH_TEXT, "zh"), (EN_TEXT, "en"), (MIX_TEXT, "zh")]:
        got = tts.detect_language(text)
        passed = got == expect
        ok &= passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {text[:24]:<26} -> {got}（期望 {expect}）"
              f"  音色 {tts.get_voice(text)}")

    # ---------------- 2. 分句 ----------------
    print("\n" + "=" * 70)
    print("测试2：分句（流式播放的基础）")
    print("=" * 70)
    sents = tts.split_sentences(MIX_TEXT)
    print(f"  原文 {len(MIX_TEXT)} 字 → 切成 {len(sents)} 句：")
    for i, s in enumerate(sents, 1):
        print(f"    {i}. {s.strip()}")
    passed = len(sents) >= 3
    ok &= passed
    print(f"  [{'PASS' if passed else 'FAIL'}] 分句数量 >= 3")

    # ---------------- 3. 中英文合成 ----------------
    print("\n" + "=" * 70)
    print("测试3：中英文合成")
    print("=" * 70)

    out_zh = PATHS["outputs"] / "tts_test_zh.mp3"
    out_en = PATHS["outputs"] / "tts_test_en.mp3"

    for name, text, path, voice in [
        ("中文", ZH_TEXT, out_zh, tts.zh_voice),
        ("英文", EN_TEXT, out_en, tts.en_voice),
    ]:
        t0 = time.time()
        p = tts.synthesize_sync(text, path, voice=voice)
        dt = time.time() - t0
        if p and p.exists():
            size = p.stat().st_size / 1024
            print(f"  [PASS] {name}合成成功：{p.name}，{size:.1f} KB，耗时 {dt:.1f}s")
        else:
            print(f"  [FAIL] {name}合成失败（可能未联网）")
            ok = False

    # ---------------- 4. 流式播放 ----------------
    if not args.no_play and out_zh.exists():
        print("\n" + "=" * 70)
        print("测试4：流式播放（分句入队，逐句播放）")
        print("=" * 70)

        player = StreamingTTSPlayer(tts)
        player.start()

        long_text = (
            "欢迎使用多模态AI助手。我支持语音对话、视觉理解和手势交互。"
            "你可以问我任何问题。也可以让我看看摄像头画面。现在开始体验吧。"
        )
        print(f"  文本：{long_text}")

        t0 = time.time()
        # 模拟 LLM 流式输出：每 0.1 秒喂一小段
        for i in range(0, len(long_text), 6):
            player.feed(long_text[i:i + 6])
            time.sleep(0.1)
        player.finish()

        first_delay = time.time() - t0
        print(f"  入队完成，用时 {first_delay:.1f}s")

        player.wait_until_done(timeout=90)
        player.stop()

        print(f"  播放统计：{player.get_stats()}")

    # ---------------- 5. 清理 ----------------
    print("\n" + "=" * 70)
    print("测试5：临时文件清理")
    print("=" * 70)
    tmp_mp3 = list(PATHS["temp_files"].glob("tts_*.mp3"))
    print(f"  临时目录残留 MP3：{len(tmp_mp3)} 个")
    for p in tmp_mp3:
        try:
            p.unlink()
        except OSError:
            pass
    print(f"  清理后：{len(list(PATHS['temp_files'].glob('tts_*.mp3')))} 个")

    tts.quit()

    print("\n" + "#" * 70)
    print(f"#  测试{'全部通过' if ok else '存在失败项'}（若网络不可用，合成项会失败，属预期）")
    print("#" * 70 + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
