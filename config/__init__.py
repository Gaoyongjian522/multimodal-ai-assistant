"""
config/__init__.py

配置包入口：集中导出项目全局配置，其他模块统一从 `config` 导入，
避免在各模块中硬编码路径与超参。
"""
from .settings import (  # noqa: F401
    PROJECT_ROOT,
    DEVICE,
    SEED,
    PATHS,
    MODEL_PATHS,
    MODEL_IDS,
    LLM_GGUF_FILENAME,
    AUDIO_CONFIG,
    VIDEO_CONFIG,
    LLM_CONFIG,
    ASR_CONFIG,
    VISION_CONFIG,
    RAG_CONFIG,
    set_seed,
    ensure_dirs,
    get_model_path,
)

__all__ = [
    "PROJECT_ROOT",
    "DEVICE",
    "SEED",
    "PATHS",
    "MODEL_PATHS",
    "MODEL_IDS",
    "LLM_GGUF_FILENAME",
    "AUDIO_CONFIG",
    "VIDEO_CONFIG",
    "LLM_CONFIG",
    "ASR_CONFIG",
    "VISION_CONFIG",
    "RAG_CONFIG",
    "set_seed",
    "ensure_dirs",
    "get_model_path",
]
