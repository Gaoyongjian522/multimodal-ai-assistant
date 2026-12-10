"""
config/settings.py —— 项目全局配置

设计原则：
1. 所有路径基于 PROJECT_ROOT 推导，不使用绝对路径硬编码；
2. 所有超参集中在此，模块只读取不定义；
3. 导入本模块即自动创建所需目录；
4. 设备（CUDA / CPU）自动探测，可用环境变量强制覆盖。

如需把项目整个搬到别的机器/别的盘，只要 models/ 目录跟随移动即可，
无需修改任何代码。
"""
from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import numpy as np

# ============================================================
# 一、路径配置
# ============================================================

# 项目根目录：config/settings.py -> config/ -> 项目根
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# 各功能目录
PATHS: dict[str, Path] = {
    "root": PROJECT_ROOT,
    "config": PROJECT_ROOT / "config",
    "src": PROJECT_ROOT / "src",
    "scripts": PROJECT_ROOT / "scripts",
    "models": PROJECT_ROOT / "models",
    "data": PROJECT_ROOT / "data",
    "outputs": PROJECT_ROOT / "outputs",
    "temp_files": PROJECT_ROOT / "temp_files",
    "docs": PROJECT_ROOT / "docs",
}

# 需要自动创建的目录（data 下的子目录供后续阶段使用）
_SUBDIRS_TO_CREATE: list[Path] = [
    PATHS["models"],
    PATHS["data"],
    PATHS["data"] / "knowledge_base",   # 阶段06：知识库原始文档
    PATHS["data"] / "vector_store",     # 阶段06：向量库持久化
    PATHS["data"] / "history",          # 对话历史
    PATHS["outputs"],
    PATHS["outputs"] / "audio",         # 音频产物
    PATHS["outputs"] / "images",        # 图像/视频帧产物
    PATHS["outputs"] / "logs",          # 日志
    PATHS["temp_files"],
]


def ensure_dirs() -> None:
    """创建项目运行所需的全部目录（幂等，重复调用无副作用）。"""
    for d in _SUBDIRS_TO_CREATE:
        d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 二、设备与随机种子
# ============================================================

def _detect_device() -> str:
    """
    自动探测推理设备。

    优先级：环境变量 MULTIMODAL_DEVICE > CUDA > MPS(Apple Silicon) > CPU
    """
    forced = os.getenv("MULTIMODAL_DEVICE", "").strip().lower()
    if forced in ("cuda", "cpu", "mps"):
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


DEVICE: str = _detect_device()

# CPU 推理时线程数（避免满载卡顿，阶段01 只做采集，用不到太多线程）
CPU_THREADS: int = int(os.getenv("CPU_THREADS", "4"))

# 固定随机种子，保证实验可复现
SEED: int = 42


def set_seed(seed: int = SEED) -> None:
    """固定所有随机数发生器，确保结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # 下面两行会牺牲少量性能换取确定性，工程实践中建议保留
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        # torch 未安装时（如仅做采集测试）静默跳过
        pass


# ============================================================
# 三、模型配置
# ============================================================
# 说明：MODEL_PATHS 的 value 统一为 Path。
#   - asr / vision / embedding 三个是「目录」
#   - llm 是「单个 .gguf 文件」（Qwen3-4B-Instruct-2507 的 Q4_K_M 量化版）
#     必须用 llama-cpp-python 加载，不能用 transformers。
# 模型子目录名与 temp_files/download_models.py 中的下载目标保持一致。

MODEL_PATHS: dict[str, Path] = {
    # 语音识别：FunASR 框架加载（阶段02）
    "asr": PATHS["models"] / "SenseVoiceSmall",
    # 文本对话：llama.cpp 加载的 GGUF 量化模型（阶段03）
    "llm": PATHS["models"] / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    # 视觉理解：transformers 加载（阶段05）
    "vision": PATHS["models"] / "Qwen2.5-VL-3B-Instruct",
    # 文本嵌入：sentence-transformers 加载（阶段06）
    # 2026-09-15 由 all-MiniLM-L6-v2（英文为主）换成 bge-small-zh-v1.5：
    # 中文语义检索质量显著更好，导入的中文文档才能被问答命中
    "embedding": PATHS["models"] / "bge-small-zh-v1.5",
}

# ModelScope 上的模型 ID（供 download_models.py 使用）
MODEL_IDS: dict[str, str] = {
    "asr": "iic/SenseVoiceSmall",
    # 注意：ModelScope 上官方 Qwen 组织未提供该 GGUF 仓库，
    # 实际可用的是社区镜像 bullerwins/Qwen3-4B-Instruct-2507-GGUF
    "llm": "bullerwins/Qwen3-4B-Instruct-2507-GGUF",
    "vision": "Qwen/Qwen2.5-VL-3B-Instruct",
    "embedding": "BAAI/bge-small-zh-v1.5",
}

# LLM 的 GGUF 文件名（在 ModelScope 仓库中的具体文件名）
LLM_GGUF_FILENAME: str = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"


def get_model_path(key: str) -> Path:
    """按 key 取模型路径，key 非法时抛出清晰错误。"""
    if key not in MODEL_PATHS:
        raise KeyError(
            f"未知模型 key: {key!r}，可选值: {sorted(MODEL_PATHS.keys())}"
        )
    return MODEL_PATHS[key]


# ============================================================
# 四、音频配置（阶段01 / 02）
# ============================================================
AUDIO_CONFIG: dict = {
    "rate": 16000,          # 采样率 16kHz：SenseVoice 要求，也是主流 ASR 标准
    "chunk": 1024,          # 每次读取 1024 个采样点 ≈ 64 ms
    "channels": 1,          # 单声道
    "format_width": 2,      # 16 bit 量化 = 2 字节
    "input_device_index": None,   # None = 系统默认输入设备；多路麦克风时可指定索引
    "record_seconds": 5,    # 阶段01 测试录音时长
    # VAD（阶段02 使用）
    "vad_mode": 3,          # webrtcvad 激进程度 0~3
    "vad_frame_ms": 30,     # VAD 判定帧长（10/20/30 ms）
    "silence_threshold": 0.6,     # 静音持续 0.6 s 判定为一句话结束
    "max_record_seconds": 15,     # 单句最长录音保护
}

# ============================================================
# 五、视频配置（阶段01 / 05）
# ============================================================
VIDEO_CONFIG: dict = {
    "camera_id": 0,         # OpenCV 摄像头索引，0 = 默认摄像头
    "width": 640,           # 采集分辨率宽
    "height": 480,          # 采集分辨率高
    "fps": 30,              # 目标帧率
    "backend": None,        # None = 自动；Windows 可指定 cv2.CAP_DSHOW 提升打开速度
    "jpeg_quality": 95,     # 保存帧时的 JPEG 质量
    "capture_frames": 100,  # 阶段01 测试采集帧数
    "window_name": "Video Capture Test",
}

# ============================================================
# 六、LLM 推理配置（阶段03）
# ============================================================
LLM_CONFIG: dict = {
    "n_ctx": 4096,          # 上下文长度
    "n_threads": CPU_THREADS,
    "n_gpu_layers": 0 if DEVICE == "cpu" else 35,  # 4090/4070 8GB 可全部 offload
    "temperature": 0.7,
    "top_p": 0.8,
    "max_tokens": 512,
    "verbose": False,
}

# ============================================================
# 七、ASR 配置（阶段02）
# ============================================================
ASR_CONFIG: dict = {
    "language": "zh",       # SenseVoice 支持 zh/en/ja/ko/yue/auto
    "use_itn": True,        # 逆文本正则化：口语数字转书面数字
    "batch_size_s": 60,     # 动态批处理时长（秒）
    # 强制 CPU：模型在主线程加载、却在 AudioStreamThread 里推理，
    # 一旦用 cuda 就是跨线程使用 CUDA 上下文，会随机段错误（闪退）。
    # SenseVoiceSmall 仅 300M 参数且为非自回归结构，CPU 单句约 0.3~0.8s，
    # 速度与 GPU 差别很小，同时还能省下约 1 GB 显存给 LLM。
    "device": "cpu",
}

# ============================================================
# 八、视觉模型配置（阶段05）
# ============================================================
VISION_CONFIG: dict = {
    "max_new_tokens": 256,
    "temperature": 0.3,
    "torch_dtype": "auto",  # GPU 用 auto（bf16），CPU 用 float32
    # 2026-09-15 调整：默认走 **GPU + 4bit(NF4) 量化**（约 2.3GB 显存）。
    # 原默认 CPU bfloat16 需要约 7GB 空闲系统内存，笔记本上常常不满足，
    # 结果 GUI 的守卫直接拒绝加载、视觉模式用不了；且 CPU 单帧推理约 157 秒。
    # CUDA 不可用或 bitsandbytes 缺失时，VLModel 会自动回退 CPU bfloat16。
    "device": "cuda",
    "max_pixels": 256 * 28 * 28,   # 每帧像素上限，控制视觉 token 数
    "num_frames": 2,               # 送进 VL 的帧数（实测 2 帧性价比最高）
}

# ============================================================
# 九、RAG 配置（阶段06）
# ============================================================
RAG_CONFIG: dict = {
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k": 3,
    "score_threshold": 0.35,
}

# ============================================================
# 十、初始化副作用
# ============================================================
# 导入本模块时自动建目录，省得每个脚本重复写
ensure_dirs()


if __name__ == "__main__":
    # 直接运行 `python config/settings.py` 可打印当前配置，便于排错
    print(f"PROJECT_ROOT : {PROJECT_ROOT}")
    print(f"DEVICE       : {DEVICE}")
    print(f"SEED         : {SEED}")
    print("-" * 60)
    print("PATHS:")
    for k, v in PATHS.items():
        print(f"  {k:<12} -> {v}")
    print("-" * 60)
    print("MODEL_PATHS:")
    for k, v in MODEL_PATHS.items():
        exists = "OK " if v.exists() else "MISSING"
        print(f"  [{exists}] {k:<10} -> {v}")
    print("-" * 60)
    print(f"AUDIO_CONFIG : {AUDIO_CONFIG}")
    print(f"VIDEO_CONFIG : {VIDEO_CONFIG}")
    print(f"Python       : {sys.version.split()[0]}")
