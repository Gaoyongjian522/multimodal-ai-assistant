"""
src/video_capture.py —— 摄像头实时视频采集模块

职责：
    持续从摄像头读取视频帧，为阶段05 的视觉理解（VL 模型）与
    人体检测提供 BGR 格式的 numpy 图像数据。

设计要点：
    1. 参数默认从 config.VIDEO_CONFIG 读取；
    2. 摄像头未连接 / 被占用时抛出中文友好异常，而不是崩溃或返回 None；
    3. 支持设置分辨率与 OpenCV 后端（Windows 下 DSHOW 通常更快）；
    4. 支持上下文管理器与生成器式取帧。
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from config import VIDEO_CONFIG

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise ImportError("未找到 opencv-python，请执行： pip install opencv-python") from e


class VideoCapture:
    """
    摄像头视频采集器。

    典型用法::

        with VideoCapture() as cam:
            cam.start()
            frame = cam.read_frame()      # np.ndarray, shape=(H, W, 3), BGR
            cv2.imshow("preview", frame)

    Attributes:
        camera_id (int): 摄像头索引，0 = 默认摄像头
        width (int):     采集分辨率宽
        height (int):    采集分辨率高
        fps (int):       目标帧率
        backend:         OpenCV 后端，None 表示自动
    """

    def __init__(
        self,
        camera_id: int = VIDEO_CONFIG["camera_id"],
        width: int = VIDEO_CONFIG["width"],
        height: int = VIDEO_CONFIG["height"],
        fps: int = VIDEO_CONFIG["fps"],
        backend: Optional[int] = VIDEO_CONFIG["backend"],
    ) -> None:
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.fps = fps
        self.backend = backend

        self.cap: Optional["cv2.VideoCapture"] = None
        self._is_open = False

        # 实际生效的参数（打开后回填，可能与请求值不同）
        self.actual_width: int = 0
        self.actual_height: int = 0
        self.actual_fps: float = 0.0

    # ------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------
    def start(self, use_dshow_on_windows: bool = True) -> "VideoCapture":
        """
        打开摄像头并应用分辨率/帧率设置。

        Args:
            use_dshow_on_windows: 在 Windows 上优先尝试 DirectShow 后端，
                可显著减少 cv2.VideoCapture 的首次打开耗时。

        Raises:
            RuntimeError: 摄像头不存在、被占用或无法读取画面。
        """
        if self._is_open:
            return self

        cap = self._try_open(use_dshow_on_windows=use_dshow_on_windows)
        if cap is None or not cap.isOpened():
            raise RuntimeError(
                f"无法打开摄像头（索引 {self.camera_id}）。常见原因：\n"
                f"  · 摄像头被其他程序占用（腾讯会议 / 相机应用 / OBS / 浏览器）\n"
                f"  · 设备索引不对：可用 VideoCapture.list_cameras() 扫描可用摄像头\n"
                f"  · 驱动异常或系统未授权相机权限\n"
                f"  · Windows: 设置 → 隐私和安全性 → 相机 → 允许应用访问相机"
            )

        # 应用分辨率与帧率（部分摄像头不支持，会被硬件自动调整）
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)

        # 读一帧验证摄像头真的能出画面（黑屏/被占用时这里会失败）
        ok, _ = cap.read()
        if not ok:
            cap.release()
            raise RuntimeError(
                f"摄像头（索引 {self.camera_id}）已打开但读不到画面，"
                f"通常是被其他程序占用，请关闭后重试。"
            )

        self.cap = cap
        self._is_open = True

        # 回填真实参数
        self.actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = float(cap.get(cv2.CAP_PROP_FPS)) or float(self.fps)
        return self

    def _try_open(self, use_dshow_on_windows: bool) -> Optional["cv2.VideoCapture"]:
        """按 backend 优先级尝试打开摄像头。"""
        if self.backend is not None:
            return cv2.VideoCapture(self.camera_id, self.backend)

        candidates: list = []
        if use_dshow_on_windows:
            # Windows 下 DSHOW 打开更快；其他平台该常量可能不存在
            if hasattr(cv2, "CAP_DSHOW"):
                candidates.append(cv2.CAP_DSHOW)
        candidates.append(cv2.CAP_ANY)

        for backend in candidates:
            try:
                cap = cv2.VideoCapture(self.camera_id, backend)
                if cap.isOpened():
                    return cap
                cap.release()
            except Exception:
                continue
        return None

    def stop(self) -> None:
        """释放摄像头资源（幂等）。"""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            finally:
                self.cap = None
        self._is_open = False

    # ------------------------------------------------------------
    # 数据读取
    # ------------------------------------------------------------
    def read_frame(self) -> np.ndarray:
        """
        读取一帧画面。

        Returns:
            np.ndarray: BGR 格式图像，shape = (H, W, 3)，dtype = uint8。

        Raises:
            RuntimeError: 未 start()，或读取失败。
        """
        if self.cap is None or not self._is_open:
            raise RuntimeError("摄像头未打开，请先调用 start()")

        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError(
                "读取视频帧失败，摄像头可能已断开连接或被其他程序抢占。"
            )
        return frame

    def stream_frames(self, max_frames: Optional[int] = None) -> Iterator[np.ndarray]:
        """
        生成器：持续产出视频帧。

        Args:
            max_frames: 最多产出多少帧；None 表示直到外部 break。

        Yields:
            np.ndarray: BGR 帧
        """
        count = 0
        while max_frames is None or count < max_frames:
            yield self.read_frame()
            count += 1

    # ------------------------------------------------------------
    # 工具方法
    # ------------------------------------------------------------
    def save_frame(
        self,
        frame: np.ndarray,
        save_path: "str | Path",
        jpeg_quality: int = VIDEO_CONFIG["jpeg_quality"],
    ) -> Path:
        """
        保存单帧为图片文件。

        Args:
            frame: BGR 图像
            save_path: 输出路径（.jpg / .png 均可）
            jpeg_quality: JPEG 质量 0~100

        Returns:
            Path: 实际写入路径
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        suffix = save_path.suffix.lower()
        if suffix in (".jpg", ".jpeg"):
            params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        elif suffix == ".png":
            params = [int(cv2.IMWRITE_PNG_COMPRESSION), 3]
        else:
            params = []

        ok = cv2.imwrite(str(save_path), frame, params)
        if not ok:
            raise RuntimeError(f"保存图片失败：{save_path}")
        return save_path

    def get_info(self) -> dict:
        """返回摄像头当前实际参数。"""
        return {
            "camera_id": self.camera_id,
            "width": self.actual_width or self.width,
            "height": self.actual_height or self.height,
            "fps": round(self.actual_fps or self.fps, 2),
            "is_open": self._is_open,
        }

    @staticmethod
    def list_cameras(max_index: int = 10) -> list[int]:
        """
        扫描可用的摄像头索引。

        Args:
            max_index: 最多扫描到哪个索引

        Returns:
            list[int]: 可用摄像头索引列表
        """
        available: list[int] = []
        for i in range(max_index):
            cap = None
            try:
                if hasattr(cv2, "CAP_DSHOW"):
                    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                else:
                    cap = cv2.VideoCapture(i)
                if cap.isOpened():
                    available.append(i)
            except Exception:
                continue
            finally:
                if cap is not None:
                    cap.release()
        return available

    # ------------------------------------------------------------
    # 上下文管理器
    # ------------------------------------------------------------
    def __enter__(self) -> "VideoCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def __del__(self) -> None:  # pragma: no cover
        try:
            if getattr(self, "cap", None) is not None:
                self.stop()
        except Exception:
            pass

    def __repr__(self) -> str:
        return (
            f"VideoCapture(camera_id={self.camera_id}, "
            f"{self.actual_width}x{self.actual_height}@{self.actual_fps:.1f}fps, "
            f"open={self._is_open})"
        )


if __name__ == "__main__":
    # 模块自测：扫描摄像头 + 实时预览（按 q 退出）
    print("=" * 60)
    print("扫描可用摄像头……")
    cams = VideoCapture.list_cameras()
    print(f"可用摄像头索引: {cams if cams else '无'}")

    if not cams:
        raise SystemExit("未发现可用摄像头，请检查连接或权限。")

    print()
    print("打开默认摄像头，实时预览中（按 q 退出）……")
    with VideoCapture() as cam:
        print(f"实际参数: {cam.get_info()}")
        last = time.time()
        frames = 0
        while True:
            frame = cam.read_frame()
            frames += 1

            cv2.putText(
                frame,
                f"{cam.actual_width}x{cam.actual_height}  frame={frames}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )
            cv2.imshow(VIDEO_CONFIG["window_name"], frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        elapsed = time.time() - last
        print(f"\n共采集 {frames} 帧，耗时 {elapsed:.2f} s，平均 {frames / max(elapsed, 1e-6):.1f} FPS")
        cv2.destroyAllWindows()
