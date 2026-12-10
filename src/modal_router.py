"""
src/modal_router.py —— 模态路由器

职责：
    判断用户的一句话该走「纯文本对话」还是「视觉理解」。

为什么需要：
    系统调用 VL 模型的代价远高于文本 LLM（7.2 GB 模型 + 数秒推理）。
    如果所有问题都过一遍视觉，响应速度会慢得无法接受。
    路由器用关键词做轻量判断，只有真正问到画面时才走 VL。
"""
from __future__ import annotations

import re
from typing import Optional


class ModalRouter:
    """
    文本 / 视觉模态路由器。

    规则优先级：
        1. 强制指令 /text、/vision  —— 最高优先级，直接切换
        2. 视觉关键词命中            —— 自动切 vision
        3. 其余                      —— 保持 text

    用法::

        router = ModalRouter()
        router.route("你好")            -> "text"
        router.route("看看我在做什么")   -> "vision"
        router.route("/text")          -> "text"（强制，并锁定为手动模式）
    """

    VISION_KEYWORDS = [
        "看", "画面", "摄像头", "屏幕", "拍", "镜头",
        "图像", "照片", "前面", "这里有什么",
        "look", "see", "camera", "view", "photo", "picture",
    ]

    def __init__(self, default_mode: str = "text") -> None:
        self.current_mode = default_mode
        self.auto_mode = True          # False 表示被 /text、/vision 锁定
        self.history: list[dict] = []  # 切换历史，便于调试与报告

    # ------------------------------------------------------------
    def route(self, user_input: str) -> str:
        """
        根据用户输入判断使用哪种模式。

        Returns:
            "text" 或 "vision"
        """
        text = (user_input or "").strip()

        # 1) 强制切换指令
        if text.startswith("/"):
            cmd = text.split()[0].lower()
            if cmd == "/vision":
                self.set_mode("vision", manual=True)
                return "vision"
            if cmd == "/text":
                self.set_mode("text", manual=True)
                return "text"
            if cmd == "/auto":
                self.auto_mode = True
                return self.current_mode

        # 2) 自动模式：关键词匹配
        if self.auto_mode:
            lowered = text.lower()
            hit = next((kw for kw in self.VISION_KEYWORDS if kw in lowered), None)
            mode = "vision" if hit else "text"
            if mode != self.current_mode:
                self._switch(mode, reason=f"关键词「{hit}」" if hit else "无视觉关键词")
            return mode

        return self.current_mode

    # ------------------------------------------------------------
    def set_mode(self, mode: str, manual: bool = True) -> None:
        """手动切换模式（manual=True 时关闭自动路由）。"""
        if mode not in ("text", "vision"):
            raise ValueError(f"模式只能是 text / vision，收到 {mode}")
        if manual:
            self.auto_mode = False
        if mode != self.current_mode:
            self._switch(mode, reason="手动切换")
        else:
            self.current_mode = mode

    def reset_auto(self) -> None:
        """恢复自动路由。"""
        self.auto_mode = True

    def _switch(self, mode: str, reason: str) -> None:
        """记录一次模式切换。"""
        self.history.append(
            {"from": self.current_mode, "to": mode, "reason": reason}
        )
        self.current_mode = mode
        print(f"[Router] {self.history[-1]['from']} → {mode}（{reason}）")

    # ------------------------------------------------------------
    def is_vision_query(self, user_input: str) -> bool:
        """只判断不切换，用于需要纯查询的场景。"""
        lowered = (user_input or "").lower()
        return any(kw in lowered for kw in self.VISION_KEYWORDS)

    def __repr__(self) -> str:
        return f"ModalRouter(mode={self.current_mode}, auto={self.auto_mode})"


if __name__ == "__main__":
    r = ModalRouter()
    for q in ["你好", "看看我在做什么", "今天天气怎么样",
              "/vision", "讲个笑话", "/text", "摄像头里有几个人"]:
        print(f"  {q:<20} -> {r.route(q)}")
    print(r)
    print("切换历史：", r.history)
