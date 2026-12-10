"""
src/gesture_actions.py —— 手势 → 系统动作 映射与执行

职责：
    把手势符号翻译成具体的系统操作。

为什么单独一层：
    手势识别（gesture.py）只负责"这是什么手势"，
    至于这个手势该干什么，属于业务策略，应当可配置、可替换。
    分开后，改映射表不用动识别逻辑。

默认映射表::

    👍 thumbs_up    → volume_up        增大音量
    👎 thumbs_down  → volume_down      减小音量
    ✋ open_palm    → stop             停止当前播放/生成
    ☝️ index_up     → start_listening  开始录音/提问
    👇 index_down   → mute             暂停/静音
    ✌️ victory      → take_snapshot    拍照保存当前画面
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable, Optional

# 允许 `python src/gesture_actions.py` 直接运行
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PATHS  # noqa: E402


class GestureActionMapper:
    """
    手势动作映射器。

    用法::

        mapper = GestureActionMapper()
        action = mapper.map("thumbs_up")        # -> "volume_up"
        mapper.execute("volume_up")             # 执行

        # 也可以注册自定义处理器
        mapper.register("take_snapshot", lambda **kw: print("拍照"))
    """

    DEFAULT_MAP = {
        "thumbs_up": "volume_up",
        "thumbs_down": "volume_down",
        "open_palm": "stop",
        "index_up": "start_listening",
        "index_down": "mute",
        "victory": "take_snapshot",
    }

    # 手势 → 中文名（UI 显示用）
    GESTURE_NAMES = {
        "thumbs_up": "点赞 👍",
        "thumbs_down": "倒赞 👎",
        "open_palm": "手掌 ✋",
        "index_up": "食指上 ☝️",
        "index_down": "食指向下 👇",
        "victory": "胜利 ✌️",
    }

    ACTION_NAMES = {
        "volume_up": "增大音量",
        "volume_down": "减小音量",
        "stop": "停止",
        "start_listening": "开始聆听",
        "mute": "静音",
        "take_snapshot": "拍照保存",
        "unknown": "未知动作",
    }

    def __init__(self, snapshot_dir: Optional[Path] = None) -> None:
        self.action_map = dict(self.DEFAULT_MAP)
        self.snapshot_dir = Path(snapshot_dir or PATHS["outputs"] / "images")
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)

        self._handlers: dict[str, Callable] = {}
        self._register_defaults()

        self.last_frame: Optional["object"] = None   # 由 UI 每帧更新，供拍照使用
        self.on_log: Optional[Callable[[str], None]] = None
        self.stats = {"executed": 0, "failed": 0}

    # ------------------------------------------------------------
    def map(self, gesture: str) -> str:
        """手势名 → 动作名。"""
        return self.action_map.get(gesture, "unknown")

    def register(self, action: str, handler: Callable) -> None:
        """注册/覆盖某个动作的处理器。"""
        self._handlers[action] = handler

    def execute(self, action: str, **kwargs) -> bool:
        """
        执行动作。

        Returns:
            bool: 是否执行成功
        """
        handler = self._handlers.get(action)
        if handler is None:
            self._log(f"动作 {action} 没有对应处理器")
            return False
        try:
            handler(**kwargs)
            self.stats["executed"] += 1
            return True
        except Exception as e:
            self.stats["failed"] += 1
            self._log(f"执行 {action} 失败：{type(e).__name__}: {e}")
            return False

    def handle_gesture(self, gesture: str, **kwargs) -> bool:
        """一步到位：手势 → 动作 → 执行。"""
        action = self.map(gesture)
        if action == "unknown":
            return False
        name = self.GESTURE_NAMES.get(gesture, gesture)
        self._log(f"{name} → {self.ACTION_NAMES.get(action, action)}")
        return self.execute(action, **kwargs)

    # ------------------------------------------------------------
    # 默认处理器
    # ------------------------------------------------------------
    def _register_defaults(self) -> None:
        self._handlers = {
            "volume_up": self._volume_up,
            "volume_down": self._volume_down,
            "stop": self._stop,
            "start_listening": self._start_listening,
            "mute": self._mute,
            "take_snapshot": self._take_snapshot,
        }

    def _volume_up(self, step: float = 0.1, **kwargs) -> None:
        ok = self._set_volume(step)
        self._log(f"音量 +{int(step * 100)}%" if ok else "音量调节不可用（需 pycaw）")

    def _volume_down(self, step: float = 0.1, **kwargs) -> None:
        ok = self._set_volume(-step)
        self._log(f"音量 -{int(step * 100)}%" if ok else "音量调节不可用（需 pycaw）")

    @staticmethod
    def _set_volume(delta: float) -> bool:
        """
        调节系统音量（模拟键盘音量键，不碰 COM）。

        ⚠️ 为什么不再用 pycaw / comtypes：
            pycaw 通过 comtypes 创建 COM 对象（IAudioEndpointVolume）。
            这些对象没有显式释放，生命周期全交给 Python GC ——
            而 GC 可能在任意时刻触发（实测就发生在 MediaPipe 处理摄像头
            帧的过程中）：__del__ → IUnknown.Release() → 进程段错误，
            退出码 139，表现为"用着用着突然闪退"。真实崩溃栈：

                Current thread ... (most recent call first):
                  Garbage-collecting
                  comtypes/_post_coinit/unknwn.py:420 in Release
                  comtypes/_post_coinit/unknwn.py:288 in __del__
                  mediapipe/python/solution_base.py:345 in process
                  src/human_detector.py:97 in process_frame

            改成按键模拟后不再有任何 COM 对象，稳定性优先。
            代价：只能按系统步进调节（Windows 每次约 ±2%）。
        """
        try:
            import ctypes

            VK_VOLUME_UP = 0xAF
            VK_VOLUME_DOWN = 0xAE
            KEYEVENTF_KEYUP = 0x0002

            vk = VK_VOLUME_UP if delta > 0 else VK_VOLUME_DOWN
            # Windows 每按一次约 2%，据此换算按压次数（上限 10 次防抖动手势）
            times = min(10, max(1, int(round(abs(delta) / 0.02))))
            for _ in range(times):
                ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
                ctypes.windll.user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
            return True
        except Exception:
            pass

        # 最后退化：pyautogui 模拟音量键
        try:
            import pyautogui

            key = "volumeup" if delta > 0 else "volumedown"
            for _ in range(max(1, int(abs(delta) * 10))):
                pyautogui.press(key)
            return True
        except Exception:
            return False

    def _stop(self, **kwargs) -> None:
        """停止播放/生成：回调 on_stop（由 UI 注入）。"""
        cb = kwargs.get("on_stop")
        if cb:
            cb()
        self._log("已停止当前播放")

    def _start_listening(self, **kwargs) -> None:
        cb = kwargs.get("on_start_listening")
        if cb:
            cb()
        self._log("开始聆听")

    def _mute(self, **kwargs) -> None:
        cb = kwargs.get("on_mute")
        if cb:
            cb()
        self._log("已静音")

    def _take_snapshot(self, **kwargs) -> None:
        """保存当前画面到 outputs/images/。"""
        # 注意：frame 是 numpy 数组，不能用 `or`（会对数组做真值判断而报
        # ValueError: ambiguous truth value），必须用显式的 None 判断
        frame = kwargs.get("frame")
        if frame is None:
            frame = self.last_frame
        if frame is None:
            self._log("没有可用画面，拍照取消")
            return

        import cv2

        ts = time.strftime("%Y%m%d_%H%M%S")
        path = self.snapshot_dir / f"gesture_test_{ts}.jpg"
        cv2.imwrite(str(path), frame)
        self._log(f"已拍照保存：{path.name}")

    # ------------------------------------------------------------
    def _log(self, msg: str) -> None:
        if self.on_log:
            try:
                self.on_log(msg)
            except Exception:
                pass
        else:
            print(f"[GestureAction] {msg}")

    def __repr__(self) -> str:
        return f"GestureActionMapper(actions={len(self.action_map)})"


if __name__ == "__main__":
    m = GestureActionMapper()
    for g in m.GESTURE_NAMES:
        print(f"  {m.GESTURE_NAMES[g]:<10} -> {m.map(g):<18} ({m.ACTION_NAMES[m.map(g)]})")
