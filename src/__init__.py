"""
src/__init__.py

源码包入口。

注意：这里只导出「无重依赖」的基础模块。
text_llm / knowledge_base / vl_model 等需要加载大模型的模块，
请在用到的地方单独 import（例如 `from src.text_llm import TextLLM`），
避免 import src 时把 7 GB 的视觉模型一起拉起来。
"""
from .audio_capture import AudioCapture
from .gesture import GestureRecognizer
from .gesture_actions import GestureActionMapper
from .modal_router import ModalRouter
from .vad import VADProcessor
from .video_capture import VideoCapture

__version__ = "0.6.0"

__all__ = [
    "AudioCapture",
    "VideoCapture",
    "VADProcessor",
    "GestureRecognizer",
    "GestureActionMapper",
    "ModalRouter",
]
