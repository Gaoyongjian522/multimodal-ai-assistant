"""
scripts/08_test_detection.py —— 阶段05 人体检测与手势识别测试

测试内容：
    1. MediaPipe 三模型加载（Pose / Hands / Face）
    2. 实时画面 + 关键点绘制
    3. 6 种手势的识别（现场展示）
    4. 手势冷却机制验证
    5. 全身入镜与姿态稳定性判定

操作说明：
    运行后摄像头画面会实时显示，按 q 退出。
    依次做出 6 种手势，画面左上角会显示当前识别结果。

用法::

    python scripts/08_test_detection.py
    python scripts/08_test_detection.py --seconds 60
    python scripts/08_test_detection.py --no-gui      # 无界面，只统计
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from config import PATHS, VIDEO_CONFIG, set_seed  # noqa: E402


def draw_hud(frame, gesture: str, full_body: bool, stable: bool, fps: float) -> None:
    """在画面左上角绘制状态信息。"""
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    cv2.putText(frame, f"Gesture: {gesture or '-'}", (10, 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, f"FullBody: {full_body}  Stable: {stable}", (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)


def main() -> int:
    ap = argparse.ArgumentParser(description="阶段05 人体检测与手势测试")
    ap.add_argument("--seconds", type=float, default=0, help="0 = 直到按 q")
    ap.add_argument("--no-gui", action="store_true", help="不显示窗口")
    args = ap.parse_args()

    set_seed(42)

    print("\n" + "#" * 70)
    print("#  阶段05：人体姿态与手势识别测试")
    print("#" * 70)

    from src.gesture import GestureRecognizer
    from src.gesture_actions import GestureActionMapper
    from src.human_detector import HumanDetector
    from src.video_capture import VideoCapture

    # ---------------- 1. 初始化 ----------------
    print("\n" + "=" * 70)
    print("步骤1：初始化 MediaPipe 三模型")
    print("=" * 70)

    t0 = time.time()
    detector = HumanDetector(model_complexity=1, max_num_hands=2)
    recognizer = GestureRecognizer(cooldown_seconds=2.0)
    mapper = GestureActionMapper()
    print(f"  [PASS] 三模型初始化完成，耗时 {time.time() - t0:.1f}s")
    print(f"  {detector}")
    print(f"  {recognizer}")

    print("\n  支持的手势：")
    for g in GestureRecognizer.GESTURES:
        print(f"    {mapper.GESTURE_NAMES.get(g, g):<12} -> {mapper.ACTION_NAMES[mapper.map(g)]}")

    # ---------------- 2. 实时检测 ----------------
    print("\n" + "=" * 70)
    print("步骤2：实时检测（按 q 退出）")
    print("=" * 70)

    gesture_counter = Counter()
    last_gesture = ""
    last_change = time.time()

    cam = VideoCapture(
        camera_id=VIDEO_CONFIG["camera_id"],
        width=VIDEO_CONFIG["width"],
        height=VIDEO_CONFIG["height"],
    )
    cam.start()

    t0 = time.time()
    frame_count = 0
    saved_shot = False

    try:
        while True:
            frame = cam.read_frame()
            frame_count += 1

            results = detector.process_frame(frame)
            if results.get("pose") or results.get("hands"):
                detector.draw_landmarks(frame, results)

            # 只处理第一只手
            for hand in results.get("hands", [])[:1]:
                g = recognizer.recognize(hand)
                if g:
                    last_gesture = g
                    last_change = time.time()
                    gesture_counter[g] += 1
                    mapper.handle_gesture(g, frame=frame)
                    # 首次识别到胜利手势时存一张截图
                    if g == "victory" and not saved_shot:
                        p = PATHS["outputs"] / "gesture_test_victory.jpg"
                        cv2.imwrite(str(p), frame)
                        print(f"  [截图] 已保存 {p.name}")
                        saved_shot = True

            elapsed = time.time() - t0
            fps = frame_count / max(elapsed, 1e-6)
            draw_hud(frame, last_gesture, results.get("full_body", False),
                     results.get("stable", False), fps)

            if not args.no_gui:
                cv2.imshow("Gesture Test", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if args.seconds and elapsed > args.seconds:
                break

    except KeyboardInterrupt:
        print("\n  用户中断")
    finally:
        cam.stop()
        detector.close()
        if not args.no_gui:
            cv2.destroyAllWindows()

    # ---------------- 3. 冷却机制验证 ----------------
    print("\n" + "=" * 70)
    print("步骤3：手势冷却机制验证（2 秒内不重复触发）")
    print("=" * 70)

    import numpy as np
    from src.gesture import _FakeLM, _P, FOUR_FINGERS, THUMB_TIP, THUMB_IP

    def mk_palm():
        pts = {i: _P(0.5, 0.5) for i in range(21)}
        pts[THUMB_TIP] = _P(0.5, 0.3)
        pts[THUMB_IP] = _P(0.5, 0.5)
        for tip, pip in FOUR_FINGERS:
            pts[tip] = _P(0.5, 0.3)
        return _FakeLM(pts)

    rec = GestureRecognizer(cooldown_seconds=2.0)
    r1 = rec.recognize(mk_palm())
    r2 = rec.recognize(mk_palm())
    print(f"  第一次: {r1}")
    print(f"  第二次: {r2}  （应为 None）")
    time.sleep(2.1)
    r3 = rec.recognize(mk_palm())
    print(f"  等待 2.1s 后: {r3}  （应恢复为 open_palm）")

    cooldown_ok = (r1 == "open_palm") and (r2 is None) and (r3 == "open_palm")
    print(f"  [{'PASS' if cooldown_ok else 'FAIL'}] 冷却机制正常")

    # ---------------- 4. 汇总 ----------------
    print("\n" + "=" * 70)
    print("测试汇总")
    print("=" * 70)
    print(f"  采集帧数：{frame_count}，总耗时 {time.time() - t0:.1f}s")
    print(f"  识别到的手势统计：")
    if gesture_counter:
        for g, c in gesture_counter.most_common():
            print(f"    {mapper.GESTURE_NAMES.get(g, g):<12} {c} 次")
    else:
        print("    （未识别到手势，可能没人在镜头前）")

    # 保存日志
    out = PATHS["outputs"] / "gesture_test_log.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("阶段05 手势识别测试记录\n")
        f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"采集帧数: {frame_count}\n")
        f.write("手势统计:\n")
        for g, c in gesture_counter.most_common():
            f.write(f"  {g}: {c}\n")
        f.write(f"\n冷却机制: {'PASS' if cooldown_ok else 'FAIL'}\n")
    print(f"\n日志已保存: {out}")

    print("\n" + "#" * 70)
    print("#  测试完成")
    print("#" * 70 + "\n")
    return 0 if cooldown_ok else 1


if __name__ == "__main__":
    sys.exit(main())
