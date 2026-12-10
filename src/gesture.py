"""
src/gesture.py —— 手势识别（基于 MediaPipe 手部关键点的几何判断）

职责：
    输入 21 个手部关键点，输出手势名称（6 种之一）或 None。

为什么用几何判断而不是训练分类器：
    不需要采集数据、不需要训练、可解释性强、零推理开销。
    代价是对极端角度敏感——所以必须配合冷却机制和光照要求。

手部 21 个关键点编号::

        8   12  16  20      ← 食指/中指/无名指/小指 指尖(tip)
        |   |   |   |
        7   11  15  19      ← 远节(distal)
        6   10  14  18      ← 中节
        5   9   13  17      ← 近节(pip)
        4-----------        ← 拇指 指尖(tip)
        3                   ← 拇指 指间(ip)
        2                   ← 拇指 掌指(mcp)
        1
        0                   ← 手腕(wrist)

关键几何逻辑（注意 y 轴向下，y 越小越靠上）:
    手指伸直：tip.y < pip.y
    拇指向上：thumb_tip.y < thumb_ip.y（且明显偏上）
    手指弯曲：tip.y > pip.y
"""
from __future__ import annotations

import time
from typing import Optional

# 关键点索引常量
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

# 四指（不含拇指）的 (tip, pip) 配对
FOUR_FINGERS = [
    (INDEX_TIP, INDEX_PIP),
    (MIDDLE_TIP, MIDDLE_PIP),
    (RING_TIP, RING_PIP),
    (PINKY_TIP, PINKY_PIP),
]


class GestureRecognizer:
    """
    手部关键点 → 手势名称。

    支持的 6 种手势：

        thumbs_up    点赞 👍   拇指向上 + 其余四指弯曲
        thumbs_down  倒赞 👎   拇指向下 + 其余四指弯曲
        open_palm    手掌 ✋   五指全部伸直
        index_up     食指上 ☝️  食指伸直 + 其余四指弯曲
        index_down   食指向下 👇 食指向下 + 其余四指弯曲
        victory      胜利 ✌️   食指 + 中指伸直，其余弯曲

    用法::

        rec = GestureRecognizer(cooldown_seconds=2.0)
        name = rec.recognize(hand_landmarks)   # 冷却期内返回 None
    """

    GESTURES = [
        "thumbs_up", "thumbs_down", "open_palm",
        "index_up", "index_down", "victory",
    ]

    def __init__(self, cooldown_seconds: float = 2.0) -> None:
        self.cooldown = cooldown_seconds
        self.last_gesture: Optional[str] = None
        self.last_trigger_time: float = 0.0
        self.stats = {"detected": 0, "suppressed": 0}

    # ------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------
    def recognize(self, hand_landmarks) -> Optional[str]:
        """
        识别手势。

        Args:
            hand_landmarks: MediaPipe 的 NormalizedLandmarkList
                            （或任何支持 [i].x / .y 索引的对象）

        Returns:
            手势名称；当前处于冷却期或无法判定时返回 None
        """
        if hand_landmarks is None:
            return None

        lm = hand_landmarks
        try:
            _ = lm[0].x, lm[0].y      # 基本可用性检查
        except Exception:
            return None

        gesture = self._classify(lm)
        if gesture is None:
            return None

        self.stats["detected"] += 1

        # 冷却机制：防止同一手势连续多帧反复触发
        now = time.time()
        if gesture == self.last_gesture and self._is_within_cooldown(now):
            self.stats["suppressed"] += 1
            return None

        self.last_gesture = gesture
        self.last_trigger_time = now
        return gesture

    def _is_within_cooldown(self, now: Optional[float] = None) -> bool:
        """检查距上次触发是否仍在冷却时间内。"""
        now = time.time() if now is None else now
        return (now - self.last_trigger_time) < self.cooldown

    # ------------------------------------------------------------
    # 分类
    # ------------------------------------------------------------
    def _classify(self, lm) -> Optional[str]:
        """按优先级依次判定各手势。"""
        # (判定函数, 手势名称) —— 名称必须与 GESTURES 常量一致
        checks = [
            (self._is_open_palm, "open_palm"),
            (self._is_victory, "victory"),
            (self._is_thumb_up, "thumbs_up"),
            (self._is_thumb_down, "thumbs_down"),
            (self._is_index_up, "index_up"),
            (self._is_index_down, "index_down"),
        ]
        for fn, name in checks:
            if fn(lm):
                return name
        return None

    # ---------------- 基础判定 ----------------
    @staticmethod
    def _is_finger_extended(lm, tip_idx: int, pip_idx: int) -> bool:
        """单指是否伸直（y 轴向下，指尖比指根更靠上即伸直）。"""
        return lm[tip_idx].y < lm[pip_idx].y

    @staticmethod
    def _four_fingers_extended(lm) -> list[bool]:
        """四指（食/中/无名/小）各自的伸直状态。"""
        return [lm[tip].y < lm[pip].y for tip, pip in FOUR_FINGERS]

    # ---------------- 六种手势 ----------------
    def _is_thumb_up(self, lm) -> bool:
        """点赞：拇指向上 + 其余四指弯曲。"""
        thumb_up = lm[THUMB_TIP].y < lm[THUMB_IP].y - 0.02
        others_folded = not any(self._four_fingers_extended(lm))
        return thumb_up and others_folded

    def _is_thumb_down(self, lm) -> bool:
        """倒赞：拇指向下 + 其余四指弯曲。"""
        thumb_down = lm[THUMB_TIP].y > lm[THUMB_IP].y + 0.02
        others_folded = not any(self._four_fingers_extended(lm))
        return thumb_down and others_folded

    def _is_open_palm(self, lm) -> bool:
        """手掌：五指全部伸直（拇指用 ip 比较，因为拇指只有两节）。"""
        four = all(self._four_fingers_extended(lm))
        thumb = lm[THUMB_TIP].y < lm[THUMB_IP].y
        return four and thumb

    def _is_index_up(self, lm) -> bool:
        """食指上：食指伸直 + 中/无名/小指弯曲。"""
        index_up = lm[INDEX_TIP].y < lm[INDEX_PIP].y
        others = [
            lm[tip].y < lm[pip].y
            for tip, pip in [(MIDDLE_TIP, MIDDLE_PIP),
                             (RING_TIP, RING_PIP),
                             (PINKY_TIP, PINKY_PIP)]
        ]
        return index_up and not any(others)

    def _is_index_down(self, lm) -> bool:
        """食指向下：指尖明显低于指根 + 其余三指弯曲。"""
        index_down = lm[INDEX_TIP].y > lm[INDEX_PIP].y + 0.02
        others = [
            lm[tip].y < lm[pip].y
            for tip, pip in [(MIDDLE_TIP, MIDDLE_PIP),
                             (RING_TIP, RING_PIP),
                             (PINKY_TIP, PINKY_PIP)]
        ]
        return index_down and not any(others)

    def _is_victory(self, lm) -> bool:
        """胜利：食指 + 中指伸直，无名指 + 小指弯曲。"""
        index_up = lm[INDEX_TIP].y < lm[INDEX_PIP].y
        middle_up = lm[MIDDLE_TIP].y < lm[MIDDLE_PIP].y
        ring_folded = lm[RING_TIP].y > lm[RING_PIP].y
        pinky_folded = lm[PINKY_TIP].y > lm[PINKY_PIP].y
        return index_up and middle_up and ring_folded and pinky_folded

    # ------------------------------------------------------------
    def reset(self) -> None:
        """重置冷却状态。"""
        self.last_gesture = None
        self.last_trigger_time = 0.0

    def get_stats(self) -> dict:
        return {**self.stats}

    def __repr__(self) -> str:
        return f"GestureRecognizer(cooldown={self.cooldown}s, last={self.last_gesture})"


class _FakeLM:
    """测试用：模拟 MediaPipe landmark，坐标直接给。"""

    def __init__(self, pts: dict):
        self._pts = pts

    def __getitem__(self, i):
        return self._pts[i]


class _P:
    def __init__(self, x, y):
        self.x, self.y = x, y


if __name__ == "__main__":
    # 自测：构造 6 种手势的关键点，验证判定与冷却
    def mk(thumb_tip_y, thumb_ip_y, four_extended: list[bool], index_tip_y=0.3, index_pip_y=0.5):
        pts = {i: _P(0.5, 0.5) for i in range(21)}
        pts[THUMB_TIP] = _P(0.5, thumb_tip_y)
        pts[THUMB_IP] = _P(0.5, thumb_ip_y)
        pts[INDEX_TIP] = _P(0.5, index_tip_y)
        pts[INDEX_PIP] = _P(0.5, index_pip_y)
        for (tip, pip), ext in zip(FOUR_FINGERS, four_extended):
            pts[tip] = _P(0.5, 0.3 if ext else 0.7)
            pts[pip] = _P(0.5, 0.5)
        return _FakeLM(pts)

    cases = {
        "手掌": mk(0.3, 0.5, [True, True, True, True]),
        "点赞": mk(0.3, 0.5, [False, False, False, False]),
        "倒赞": mk(0.7, 0.5, [False, False, False, False]),
        "胜利": mk(0.7, 0.5, [True, True, False, False]),
    }

    rec = GestureRecognizer(cooldown_seconds=0.0)   # 测试时关掉冷却
    for name, lm in cases.items():
        print(f"  {name:<6} -> {rec.recognize(lm)}")

    print("\n冷却测试（cooldown=2s，连续两次相同手势）：")
    rec2 = GestureRecognizer(cooldown_seconds=2.0)
    lm = mk(0.3, 0.5, [True, True, True, True])
    print("  第一次:", rec2.recognize(lm))
    print("  第二次:", rec2.recognize(lm), "（应为 None）")
