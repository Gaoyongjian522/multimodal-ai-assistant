"""
scripts/00_check_env.py —— 环境自检脚本

一次跑完全部环境检查，输出清晰的可视化报告，作为阶段01 的验收依据。

检查项：
    1. Python 版本（要求 3.10 系列）
    2. 核心依赖是否可导入（含 llama_cpp —— 阶段03 最容易漏装的一个）
    3. 四个模型文件/目录是否存在（LLM 是 .gguf 文件，不是目录）
    4. 麦克风是否可用
    5. 摄像头是否可用
    6. 磁盘剩余空间

用法::

    python scripts/00_check_env.py            # 完整检查
    python scripts/00_check_env.py --skip-devices   # 跳过硬件检测（无摄像头时用）

退出码：
    0 = 全部通过；1 = 存在失败项。
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    AUDIO_CONFIG,
    DEVICE,
    MODEL_PATHS,
    PATHS,
    VIDEO_CONFIG,
)

# ------------------------------------------------------------
# 终端颜色（Windows 10+ 支持 ANSI）
# ------------------------------------------------------------
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


class CheckResult:
    """单条检查结果。"""

    def __init__(self, name: str, passed: bool, detail: str = "", level: str = "fail"):
        self.name = name
        self.passed = passed
        self.detail = detail
        # level: fail（失败）/ warn（警告，不影响验收）
        self.level = "pass" if passed else level

    def __str__(self) -> str:
        if self.level == "pass":
            icon = f"{GREEN}[PASS]{RESET}"
        elif self.level == "warn":
            icon = f"{YELLOW}[WARN]{RESET}"
        else:
            icon = f"{RED}[FAIL]{RESET}"
        detail = f"  {self.detail}" if self.detail else ""
        return f"  {icon} {self.name:<28}{detail}"


# ------------------------------------------------------------
# 各项检查
# ------------------------------------------------------------
def check_python_version() -> CheckResult:
    """检查 Python 版本是否为 3.10 系列。"""
    v = sys.version_info
    ver_str = f"{v.major}.{v.minor}.{v.micro}"
    ok = (v.major, v.minor) == (3, 10)
    return CheckResult(
        "Python 版本",
        ok,
        f"{ver_str}" + ("" if ok else "（要求 3.10.x，请重建 conda 环境）"),
    )


def check_dependencies() -> list[CheckResult]:
    """检查核心依赖是否可导入。"""
    # (pip 包名, import 名, 是否必须, 用途说明)
    required = [
        ("torch", "torch", True, "深度学习框架"),
        ("torchvision", "torchvision", False, "视觉工具库"),
        ("torchaudio", "torchaudio", False, "音频处理"),
        ("numpy", "numpy", True, "数值计算"),
        ("cv2", "cv2", True, "OpenCV 视频采集"),
        ("pyaudio", "pyaudio", True, "麦克风音频采集"),
        ("llama_cpp", "llama_cpp", True, "GGUF 模型推理（阶段03）"),
        ("transformers", "transformers", True, "VL 模型加载（阶段05）"),
        ("funasr", "funasr", False, "语音识别（阶段02）"),
        ("modelscope", "modelscope", False, "模型下载"),
        ("sentence_transformers", "sentence_transformers", False, "文本嵌入（阶段06）"),
        ("librosa", "librosa", False, "音频特征提取"),
        ("webrtcvad", "webrtcvad", False, "语音活动检测（阶段02）"),
        ("PIL", "PIL", False, "图像处理"),
        ("tqdm", "tqdm", False, "进度条"),
    ]

    results = []
    for pip_name, import_name, mandatory, desc in required:
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "?")
            results.append(
                CheckResult(
                    f"依赖 {pip_name}",
                    True,
                    f"v{version}  {desc}",
                )
            )
        except ImportError:
            results.append(
                CheckResult(
                    f"依赖 {pip_name}",
                    False,
                    f"未安装 —— pip install {pip_name}   ({desc})",
                    level="fail" if mandatory else "warn",
                )
            )
    return results


def check_torch_cuda() -> CheckResult:
    """检查 torch 是否为 CUDA 可用版本。"""
    try:
        import torch
    except ImportError:
        return CheckResult("torch CUDA", False, "torch 未安装", level="fail")

    ver = torch.__version__
    cuda_available = torch.cuda.is_available()
    if cuda_available:
        gpu_name = torch.cuda.get_device_name(0)
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        detail = f"torch {ver} | CUDA 可用 | {gpu_name} | 显存 {vram:.1f} GB"
        return CheckResult("torch CUDA", True, detail)
    else:
        # CPU 版不算失败，只是警告
        detail = f"torch {ver} | CUDA 不可用，将使用 CPU 推理"
        return CheckResult("torch CUDA", False, detail, level="warn")


def check_models() -> list[CheckResult]:
    """检查四个模型路径是否存在。"""
    results = []
    for key, path in MODEL_PATHS.items():
        is_file_model = key == "llm"
        if is_file_model:
            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            kind = "文件"
        else:
            exists = path.is_dir() and any(path.rglob("*"))
            size = sum(
                f.stat().st_size for f in path.rglob("*") if f.is_file()
            ) if path.is_dir() else 0
            kind = "目录"

        size_str = f"{size / 1024**3:.2f} GB" if size >= 1024**3 else f"{size / 1024**2:.1f} MB"
        rel = path.relative_to(PROJECT_ROOT)

        if exists:
            results.append(CheckResult(f"模型 {key}", True, f"{size_str}  ({rel})"))
        else:
            results.append(
                CheckResult(
                    f"模型 {key}",
                    False,
                    f"缺失（应为{kind}）: {rel}",
                    level="fail",
                )
            )
    return results


def check_microphone() -> CheckResult:
    """检查麦克风是否可用。"""
    try:
        from src.audio_capture import AudioCapture

        devices = AudioCapture.list_input_devices()
        if not devices:
            return CheckResult("麦克风", False, "未检测到任何音频输入设备", level="fail")

        # 真正打开一次，确认能采到数据
        try:
            with AudioCapture() as mic:
                data = mic.read_chunk()
            ok = len(data) > 0
            first = devices[0]["name"][:40]
            detail = f"可用设备 {len(devices)} 个，默认「{first}」，实采 {len(data)} 字节"
            return CheckResult("麦克风", ok, detail, level="fail")
        except Exception as e:
            return CheckResult(
                "麦克风", False, f"设备存在但打不开：{e}", level="fail"
            )
    except Exception as e:
        return CheckResult("麦克风", False, f"检查失败：{e}", level="fail")


def check_camera() -> CheckResult:
    """检查摄像头是否可用。"""
    try:
        from src.video_capture import VideoCapture

        cams = VideoCapture.list_cameras()
        if not cams:
            return CheckResult(
                "摄像头",
                False,
                "未检测到可用摄像头（可能被占用或未连接）",
                level="warn",  # 无摄像头不阻塞后续 ASR/LLM 阶段
            )

        try:
            with VideoCapture() as cam:
                frame = cam.read_frame()
            h, w = frame.shape[:2]
            detail = (
                f"索引 {cams[0]}，分辨率 {w}x{h}，"
                f"@ {cam.actual_fps:.0f} FPS，帧 shape={frame.shape}"
            )
            return CheckResult("摄像头", True, detail)
        except Exception as e:
            return CheckResult("摄像头", False, f"设备存在但读不到画面：{e}", level="warn")
    except Exception as e:
        return CheckResult("摄像头", False, f"检查失败：{e}", level="warn")


def check_disk_space() -> CheckResult:
    """检查磁盘剩余空间。"""
    try:
        free = shutil.disk_usage(str(PROJECT_ROOT)).free
        free_gb = free / 1024**3
        ok = free_gb >= 10
        return CheckResult(
            "磁盘剩余空间",
            ok,
            f"{free_gb:.1f} GB" + ("" if ok else "（建议 >= 15 GB）"),
            level="warn",
        )
    except Exception as e:
        return CheckResult("磁盘剩余空间", False, str(e), level="warn")


# ------------------------------------------------------------
# 主流程
# ------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="多模态 AI 助手 - 环境自检")
    parser.add_argument(
        "--skip-devices", action="store_true", help="跳过麦克风/摄像头硬件检测"
    )
    args = parser.parse_args()

    print()
    print(f"{BOLD}{'=' * 74}{RESET}")
    print(f"{BOLD}  多模态 AI 助手 —— 阶段01 环境自检报告{RESET}")
    print(f"{BOLD}{'=' * 74}{RESET}")
    print(f"  项目根目录 : {PROJECT_ROOT}")
    print(f"  推理设备   : {DEVICE}")
    print(f"  Python     : {sys.version.split()[0]}  ({sys.executable})")
    print(f"{'-' * 74}")

    results: list[CheckResult] = []

    # --- 1. Python 版本 ---
    print(f"\n{CYAN}[1/6] Python 版本{RESET}")
    results.append(check_python_version())
    print(results[-1])

    # --- 2. 依赖导入 ---
    print(f"\n{CYAN}[2/6] 依赖包{RESET}")
    dep_results = check_dependencies()
    results.extend(dep_results)
    for r in dep_results:
        print(r)

    # --- 3. torch / CUDA ---
    print(f"\n{CYAN}[3/6] torch 与 CUDA{RESET}")
    cuda_res = check_torch_cuda()
    results.append(cuda_res)
    print(cuda_res)

    # --- 4. 模型文件 ---
    print(f"\n{CYAN}[4/6] 模型文件{RESET}")
    model_results = check_models()
    results.extend(model_results)
    for r in model_results:
        print(r)

    # --- 5. 硬件设备 ---
    print(f"\n{CYAN}[5/6] 硬件设备{RESET}")
    if args.skip_devices:
        print(f"  {YELLOW}[SKIP]{RESET} 已按 --skip-devices 跳过硬件检测")
    else:
        mic_res = check_microphone()
        results.append(mic_res)
        print(mic_res)
        cam_res = check_camera()
        results.append(cam_res)
        print(cam_res)

    # --- 6. 磁盘空间 ---
    print(f"\n{CYAN}[6/6] 存储空间{RESET}")
    disk_res = check_disk_space()
    results.append(disk_res)
    print(disk_res)

    # --- 汇总 ---
    total = len(results)
    passed = sum(1 for r in results if r.level == "pass")
    warned = sum(1 for r in results if r.level == "warn")
    failed = sum(1 for r in results if r.level == "fail")

    print(f"\n{BOLD}{'=' * 74}{RESET}")
    print(f"{BOLD}  汇总：共 {total} 项 | "
          f"{GREEN}通过 {passed}{RESET} | "
          f"{YELLOW}警告 {warned}{RESET} | "
          f"{RED}失败 {failed}{RESET}")
    print(f"{BOLD}{'=' * 74}{RESET}")

    if failed:
        print(f"\n{RED}以下项目未通过，请按提示修复后重跑：{RESET}")
        for r in results:
            if r.level == "fail":
                print(f"  · {r.name}: {r.detail}")
        print()
        return 1

    if warned:
        print(f"\n{YELLOW}存在 {warned} 项警告，不阻塞当前阶段，但后续阶段可能受影响。{RESET}")
    print(f"\n{GREEN}环境自检通过！可以进入阶段01 的采集测试。{RESET}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
