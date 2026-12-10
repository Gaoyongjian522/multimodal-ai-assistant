"""
src/bridge.py —— PyQt 信号桥接

职责：
    定义跨线程通信用的信号，把子线程的数据安全送到 UI 主线程。

为什么必须这样：
    Qt 规定所有 UI 操作只能在主线程执行。子线程直接改 QLabel / QTextEdit
    会随机崩溃（未必每次都崩，但一定会崩）。
    正确做法：子线程 emit 信号 → Qt 事件循环把信号投递到主线程 → 槽函数更新 UI。

用法::

    bridge = Bridge()
    bridge.log.connect(window.append_log)      # 主线程连接
    bridge.log.emit("识别完成")                 # 子线程发射（线程安全）
"""
from __future__ import annotations

from PyQt5.QtCore import QObject, pyqtSignal


class Bridge(QObject):
    """全局信号桥接对象。"""

    # 日志/对话文本
    log = pyqtSignal(str)

    # ASR 识别结果
    asr_result = pyqtSignal(str)

    # LLM 流式输出的文本片段
    llm_chunk = pyqtSignal(str)

    # LLM 完整回答
    llm_finished = pyqtSignal(str)

    # 手势识别结果（手势名）
    gesture_detected = pyqtSignal(str)

    # 手势动作执行结果（动作描述文本）
    action_executed = pyqtSignal(str)

    # 状态栏文本
    status = pyqtSignal(str)

    # 视频帧（转好的 QImage 由接收方自行构造，这里传 numpy 数组）
    frame_ready = pyqtSignal(object)

    # 模型加载状态：(模型名, 是否加载中)
    model_loading = pyqtSignal(str, bool)

    # TTS 播放状态
    tts_status = pyqtSignal(str)

    # 错误
    error = pyqtSignal(str)

    def __repr__(self) -> str:
        return "Bridge()"


class VideoThreadSignals(QObject):
    """视频线程专用信号。"""
    frame = pyqtSignal(object)      # numpy BGR 帧
    error = pyqtSignal(str)
