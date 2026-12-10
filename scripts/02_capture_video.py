"""
scripts/02_capture_video.py —— 摄像头视频采集测试（阶段01 验收项 1.5）

做什么：
    从摄像头采集 100 帧，保存首帧为 outputs/test_frame.jpg，并打印视频参数。

为什么：
    验证「摄像头 → OpenCV → BGR numpy 帧 → 图片文件」这条链路通畅，
    这是后续视觉理解（阶段05）的数据来源。

用法::

    python scripts/02_capture_video.py                  # 采 100 帧，保存首帧
    python scripts/02_capture_video.py --preview        # 采集时实时预览画面
    python scripts/02_capture_video.py --frames 300     # 采集 300 帧
    python scripts/02_capture_video.py --camera 1       # 指定摄像头索引
    python scripts/02_capture_video.py --list-cameras   # 只扫描可用摄像头

产物：
    outputs/test_frame.jpg
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from config import PATHS, VIDEO_CONFIG  # noqa: E402
from src.video_capture import VideoCapture  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="摄像头视频采集测试")
    parser.add_argument(
        "--frames",
        type=int,
        default=VIDEO_CONFIG["capture_frames"],
        help=f"采集帧数，默认 {VIDEO_CONFIG['capture_frames']}",
    )
    parser.add_argument(
        "--camera", type=int, default=VIDEO_CONFIG["camera_id"], help="摄像头索引"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(PATHS["outputs"] / "test_frame.jpg"),
        help="首帧保存路径",
    )
    parser.add_argument("--preview", action="store_true", help="采集时实时预览画面")
    parser.add_argument(
        "--list-cameras", action="store_true", help="只扫描可用摄像头并退出"
    )
    args = parser.parse_args()

    # ---------- 只扫描摄像头 ----------
    if args.list_cameras:
        cams = VideoCapture.list_cameras()
        print("\n可用摄像头索引：")
        if not cams:
            print("  （无）")
            return 1
        for c in cams:
            print(f"  [{c}]")
        print()
        return 0

    print("=" * 70)
    print("阶段01 · 视频采集测试")
    print("=" * 70)
    print(f"  摄像头索引 : {args.camera}")
    print(f"  目标分辨率 : {VIDEO_CONFIG['width']} x {VIDEO_CONFIG['height']}")
    print(f"  目标帧率   : {VIDEO_CONFIG['fps']} FPS")
    print(f"  采集帧数   : {args.frames}")
    print(f"  输出文件   : {args.output}")
    print("=" * 70)

    cam = VideoCapture(
        camera_id=args.camera,
        width=VIDEO_CONFIG["width"],
        height=VIDEO_CONFIG["height"],
        fps=VIDEO_CONFIG["fps"],
    )

    try:
        cam.start()
        if args.preview:
            print(f"\n实时预览中，按下 q 可提前结束……")
        else:
            print(f"\n正在采集 {args.frames} 帧……")

        first_frame: "np.ndarray | None" = None
        frames: list[np.ndarray] = []
        t0 = time.time()
        idx = 0

        while idx < args.frames:
            frame = cam.read_frame()
            if first_frame is None:
                first_frame = frame.copy()
            frames.append(frame)
            idx += 1

            if args.preview:
                disp = frame.copy()
                cv2.putText(
                    disp,
                    f"{cam.actual_width}x{cam.actual_height}  {idx}/{args.frames}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow(VIDEO_CONFIG["window_name"], disp)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        elapsed = time.time() - t0
        cam.stop()
        if args.preview:
            cv2.destroyAllWindows()

    except KeyboardInterrupt:
        print("\n\n用户中断。")
        cam.stop()
        cv2.destroyAllWindows()
        return 1
    except Exception as e:
        cam.stop()
        cv2.destroyAllWindows()
        print(f"\n[错误] 视频采集失败：{e}")
        print("\n排查建议：")
        print("  1. 关闭可能占用摄像头的程序（腾讯会议 / 系统相机 / OBS / 浏览器）")
        print("  2. 运行 python scripts/02_capture_video.py --list-cameras 扫描设备")
        print("  3. Windows: 设置 → 隐私和安全性 → 相机 → 开启访问权限")
        print("  4. 用 --camera N 换一个摄像头索引试试")
        return 1

    if first_frame is None:
        print("[错误] 未采集到任何帧。")
        return 1

    # ---------- 保存首帧 ----------
    out_path = cam.save_frame(first_frame, args.output)

    # ---------- 统计 ----------
    h, w, c = first_frame.shape
    last = frames[-1]
    gray = cv2.cvtColor(last, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    # 帧间差异：判断画面是否在变化（防止拿到静止黑屏）
    if len(frames) >= 2:
        diff = cv2.absdiff(frames[0], last)
        mean_diff = float(diff.mean())
    else:
        mean_diff = 0.0

    print("\n" + "-" * 70)
    print("采集结果")
    print("-" * 70)
    print(f"  文件         : {out_path}")
    print(f"  文件大小     : {out_path.stat().st_size / 1024:.1f} KB")
    print(f"  帧尺寸       : {w} x {h}  通道数 {c} (BGR)")
    print(f"  数据类型     : {first_frame.dtype}")
    print(f"  实际帧率     : {cam.actual_fps:.1f} FPS (摄像头上报)")
    print(f"  实测帧率     : {len(frames) / max(elapsed, 1e-6):.1f} FPS (含读帧耗时)")
    print(f"  采集帧数     : {len(frames)}  总耗时 {elapsed:.2f} s")
    print(f"  画面亮度     : {brightness:.1f} / 255")
    print(f"  画面对比度   : {contrast:.1f}")
    print(f"  首尾帧平均差 : {mean_diff:.2f}")
    print("-" * 70)

    # ---------- 质量提示 ----------
    if brightness < 10:
        print("\n[警告] 画面几乎全黑，可能原因：")
        print("  · 镜头盖未打开 / 摄像头被遮挡")
        print("  · 摄像头被其他程序占用，返回了空帧")
        print("  · 驱动异常，尝试重启电脑")
    elif contrast < 5:
        print("\n[警告] 画面对比度极低，可能是纯色画面或镜头被遮挡。")
    else:
        print("\n[通过] 视频采集正常，首帧已保存。")
        print("      请打开 JPG 文件确认画面内容。")

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
