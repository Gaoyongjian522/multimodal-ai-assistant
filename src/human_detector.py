"""
src/human_detector.py —— MediaPipe 人体检测（姿态 + 手部 + 人脸）

职责：
    封装 MediaPipe 三个模型的初始化、推理与结果解析，
    向 UI 层返回统一的结果字典，并提供关键点绘制。

关键点编号速查：

    Pose（33 点）
        0: 鼻子   1-4: 左眼区   5-8: 右眼区   9-10: 嘴
        11-12: 肩  13-14: 肘     15-16: 腕
        17-18: 小指 19-20: 食指  21-22: 拇指
        23-24: 髋  25-26: 膝     27-28: 踝  29-30: 脚跟  31-32: 脚尖

    Hands（21 点）
        0: 腕  1-4: 拇指  5-8: 食指  9-12: 中指
        13-16: 无名指  17-20: 小指

性能提示（阶段05 常见问题）：
    · 三个模型逐帧跑会把 CPU 打满 → 调用方应每 100ms 触发一次，不必逐帧
    · MediaPipe 首次初始化会下载模型，之后走本地缓存
"""
from __future__ import annotations

from typing import Optional

import numpy as np


class HumanDetector:
    """
    三合一人体检测器。

    用法::

        det = HumanDetector()
        results = det.process_frame(bgr_frame)
        # {"pose": ..., "hands": [...], "face": ..., "full_body": bool, "stable": bool}

        annotated = det.draw_landmarks(frame, results)
    """

    # 判断全身入镜要检查的 6 个关键点：肩、髋、膝
    _BODY_KEY_POINTS = [11, 12, 23, 24, 25, 26]

    def __init__(
        self,
        model_complexity: int = 1,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp

        self.mp = mp
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_pose = mp.solutions.pose
        self.mp_hands = mp.solutions.hands
        self.mp_face = mp.solutions.face_detection

        self.pose = self.mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.hands = self.mp_hands.Hands(
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.face = self.mp_face.FaceDetection(
            min_detection_confidence=min_detection_confidence
        )

        self.history: list = []
        self.MAX_HISTORY = 10
        self.STABLE_THRESHOLD = 0.15     # 与历史平均的差异阈值（放宽到 0.15）

    # ------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------
    def process_frame(self, bgr_image: np.ndarray) -> dict:
        """
        处理一帧 BGR 图像。

        Returns:
            dict: {"pose", "hands", "face", "full_body", "stable"}
        """
        import cv2

        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False      # 传只读引用，MediaPipe 会少做一次拷贝

        pose_res = self.pose.process(rgb)
        hands_res = self.hands.process(rgb)
        face_res = self.face.process(rgb)

        rgb.flags.writeable = True

        pose_lm = pose_res.pose_landmarks.landmark if pose_res.pose_landmarks else None
        hand_lms = (
            [h.landmark for h in hands_res.multi_hand_landmarks]
            if hands_res.multi_hand_landmarks else []
        )

        full_body = self.is_full_body_visible(pose_lm)
        stable = self.is_pose_stable(pose_lm)

        return {
            "pose": pose_lm,
            "hands": hand_lms,
            "face": face_res.detections if face_res.detections else [],
            "full_body": full_body,
            "stable": stable,
        }

    # ------------------------------------------------------------
    # 判定
    # ------------------------------------------------------------
    def is_full_body_visible(self, pose_landmarks) -> bool:
        """
        判断是否全身入镜：肩、髋、膝共 6 个关键点 visibility ≥ 0.5。
        """
        if not pose_landmarks or len(pose_landmarks) < 33:
            return False

        visible = 0
        for idx in self._BODY_KEY_POINTS:
            lm = pose_landmarks[idx]
            vis = getattr(lm, "visibility", 1.0) or 0.0
            if vis >= 0.5:
                visible += 1
        return visible == len(self._BODY_KEY_POINTS)

    def is_pose_stable(self, pose_landmarks) -> bool:
        """
        判断姿态是否稳定：当前帧关键点与最近若干帧平均位置的差异 < 阈值。

        为什么需要：
            拍照、手势触发这类操作，应该在用户摆好姿势后才执行，
            而不是在移动过程中就触发。
        """
        if not pose_landmarks or len(pose_landmarks) < 33:
            self.history.clear()
            return False

        current = np.array([[lm.x, lm.y] for lm in pose_landmarks], dtype=np.float32)
        self.history.append(current)
        if len(self.history) > self.MAX_HISTORY:
            self.history.pop(0)

        if len(self.history) < 3:
            return False      # 历史太短，无法判断

        mean_pose = np.mean(np.stack(self.history[:-1], axis=0), axis=0)
        diff = float(np.mean(np.abs(current - mean_pose)))
        return diff < self.STABLE_THRESHOLD

    # ------------------------------------------------------------
    # 绘制
    # ------------------------------------------------------------
    def draw_landmarks(self, image: np.ndarray, results: dict) -> np.ndarray:
        """
        在图像上绘制骨架与手部关键点（会原地修改 image）。
        """
        mp_draw = self.mp_drawing
        pose_conns = self.mp_pose.POSE_CONNECTIONS
        hand_conns = self.mp_hands.HAND_CONNECTIONS

        # 姿态：绿点 + 白线
        if results.get("pose"):
            # 由于我们只保留了 landmark 列表，这里用轻量绘制
            h, w = image.shape[:2]
            for a, b in pose_conns:
                la, lb = results["pose"][a], results["pose"][b]
                x1, y1 = int(la.x * w), int(la.y * h)
                x2, y2 = int(lb.x * w), int(lb.y * h)
                cv2_line(image, (x1, y1), (x2, y2), (255, 255, 255), 2)
            for lm in results["pose"]:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2_circle(image, (cx, cy), 3, (0, 255, 0), -1)

        # 手部：青色连线 + 红点
        for hand in results.get("hands", []):
            h, w = image.shape[:2]
            for a, b in hand_conns:
                la, lb = hand[a], hand[b]
                x1, y1 = int(la.x * w), int(la.y * h)
                x2, y2 = int(lb.x * w), int(lb.y * h)
                cv2_line(image, (x1, y1), (x2, y2), (255, 255, 0), 2)
            for lm in hand:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2_circle(image, (cx, cy), 3, (0, 0, 255), -1)

        return image

    # ------------------------------------------------------------
    def close(self) -> None:
        """释放三个模型。"""
        for m in (self.pose, self.hands, self.face):
            try:
                m.close()
            except Exception:
                pass

    def __repr__(self) -> str:
        return f"HumanDetector(history={len(self.history)}/{self.MAX_HISTORY})"


# 轻量绘制封装（避免在方法内反复 import cv2）
def cv2_line(img, p1, p2, color, thickness):
    import cv2
    cv2.line(img, p1, p2, color, thickness)


def cv2_circle(img, center, radius, color, thickness):
    import cv2
    cv2.circle(img, center, radius, color, thickness)
