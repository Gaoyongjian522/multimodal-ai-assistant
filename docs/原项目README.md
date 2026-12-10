# 多模态 AI 助手 —— 阶段01~06 完整实现

本地全离线运行的多模态 AI 助手工程实践项目。语音识别、文本对话、视觉理解、知识库检索、手势交互全部使用**本地模型**，不调用任何在线 API。

---

## 目录

- [项目简介](#项目简介)
- [环境要求](#环境要求)
- [快速开始（四步）](#快速开始四步)
- [项目结构](#项目结构)
- [配置文件说明](#配置文件说明)
- [模型清单](#模型清单)
- [阶段01 使用指南](#阶段01-使用指南)
- [常见问题](#常见问题)
- [阶段规划](#阶段规划)

---

## 项目简介

项目覆盖**全部六个阶段**（01~06），均已实测通过：

| 阶段 | 主题 | 核心模块 | 状态 |
|------|------|----------|------|
| 01 | 环境搭建与音视频采集 | `audio_capture.py` `video_capture.py` | ✅ 自检 24/24 |
| 02 | VAD 与流式语音识别 | `vad.py` `asr.py` `audio_thread.py` | ✅ 通过 |
| 03 | 文本 LLM 与知识库 RAG | `text_llm.py` `knowledge_base.py` `rag.py` | ✅ 通过 |
| 04 | 视觉理解与语音合成 | `vl_model.py` `tts.py` `modal_router.py` `tts_player.py` | ✅ 通过 |
| 05 | 人体姿态与手势识别 | `human_detector.py` `gesture.py` `gui.py` | ✅ 通过 |
| 06 | 系统联调与端到端测试 | `main.py` `scripts/09_e2e_test.py` | ✅ 4 自动 PASS |

> 完整的**详细步骤 + 每步预期结果 + 作用解释 + 实测数据**见
> [`docs/六阶段实施指南与验收报告.md`](六阶段实施指南与验收报告.md)

数据采集是后续所有阶段的数据入口：

```
阶段02 VAD/ASR  ←── AudioCapture
阶段04 VL 视觉  ←── VideoCapture
阶段03 LLM      ←── 本地 GGUF 模型（llama.cpp）
阶段03 RAG      ←── 本地嵌入模型 + FAISS
阶段05 手势     ←── VideoCapture + MediaPipe
```

---

## 环境要求

| 项目 | 要求 | 本机实测配置 |
|------|------|-------------|
| 操作系统 | Windows 10/11、Linux、macOS | Windows 11 |
| Python | **3.10.x**（conda 环境） | 3.10.21 |
| 显卡 | NVIDIA（CUDA）可选 | RTX 4070 Laptop 8GB |
| 磁盘 | ≥ 15 GB 可用空间，**必须 NTFS** | D 盘 288 GB |
| 内存 | ≥ 8 GB（建议 16 GB） | 15.7 GB |
| 外设 | 麦克风 + 摄像头 | USB webcam + 多路麦克风 |

> ⚠️ **磁盘必须是 NTFS**：Qwen2.5-VL 单个模型分片接近 3.8 GB，FAT32 单文件上限 4 GB 会导致写入失败。

---

## 快速开始（四步）

### 第 1 步：创建 conda 环境

```bash
conda create -n multimodal_ai python=3.10 -y
conda activate multimodal_ai
pip install -r requirements.txt
```

**本机实际安装路径**（若 Miniconda 装在 D 盘）：

```bash
D:\Miniconda3\Scripts\conda.exe create -n multimodal_ai python=3.10 -y
conda activate multimodal_ai
pip install -r requirements.txt
```

> **torch 注意事项**：`requirements.txt` 中 torch 带 `+cu126` 标记，需要 `--extra-index-url`
> 指向 PyTorch 官方源（文件里已配置）。若你不需要 GPU，把三行 torch 的 `+cu126` 去掉即可，
> 可省约 2.5 GB 下载量。

### 第 2 步：下载模型（约 10.5 GB）

```bash
python scripts/download_models.py
```

支持按需下载：

```bash
python scripts/download_models.py --only asr             # 只下语音识别模型
python scripts/download_models.py --skip vision          # 跳过体积最大的 VL 模型
python scripts/download_models.py --dry-run              # 只看计划不下载
```

**必须额外安装的 GGUF 推理依赖**（`requirements.txt` 已包含，若单独补装用下面命令）：

```bash
pip install llama-cpp-python==0.3.35

# 无 C++ 编译环境时，改用预编译 wheel：
pip install llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

### 第 3 步：环境自检

```bash
python scripts/00_check_env.py
```

全部项目显示 `[PASS]` 即通过。若某项 `[FAIL]`，按脚本输出的提示修复后重跑。

### 第 4 步：采集测试

```bash
python scripts/01_capture_audio.py       # 录 5 秒 → outputs/test_audio.wav
python scripts/02_capture_video.py       # 采 100 帧 → outputs/test_frame.jpg
```

---

## 项目结构

```
multimodal_ai_project/
├── config/
│   ├── __init__.py              # 配置导出入口
│   └── settings.py              # ★ 全局配置：路径/设备/模型/超参
├── src/
│   ├── __init__.py
│   ├── audio_capture.py         # ★ 麦克风采集（AudioCapture）
│   └── video_capture.py         # ★ 摄像头采集（VideoCapture）
├── scripts/
│   ├── 00_check_env.py          # ★ 环境自检
│   ├── 01_capture_audio.py      # ★ 音频采集测试
│   └── 02_capture_video.py      # ★ 视频采集测试
├── temp_files/
│   └── download_models.py       # ★ 模型下载脚本
├── data/                        # 运行时数据（自动创建）
│   ├── knowledge_base/          #   知识库原始文档（阶段06）
│   ├── vector_store/            #   向量库持久化（阶段06）
│   └── history/                 #   对话历史
├── models/                      # 模型文件（约 10.5 GB，不入库）
├── outputs/                     # 运行产物
│   ├── test_audio.wav           #   ★ 音频测试产物
│   └── test_frame.jpg           #   ★ 视频测试产物
├── requirements.txt             # ★ 依赖清单
└── README.md                    # 本文件
```

> `models/`、`outputs/`、`data/` 中的内容不纳入版本控制，已在 `.gitignore` 中排除。

---

## 配置文件说明

所有配置集中在 `config/settings.py`，模块只读取不定义。直接运行可查看当前配置：

```bash
python config/settings.py
```

| 配置项 | 含义 | 默认值 |
|--------|------|--------|
| `PROJECT_ROOT` | 项目根目录，由 `__file__` 推导，非硬编码 | 自动 |
| `DEVICE` | 推理设备，自动探测 CUDA → MPS → CPU | `cuda` |
| `SEED` | 随机种子 | `42` |
| `MODEL_PATHS['asr']` | SenseVoiceSmall **目录** | `models/SenseVoiceSmall` |
| `MODEL_PATHS['llm']` | Qwen3-4B GGUF **文件** | `models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| `MODEL_PATHS['vision']` | Qwen2.5-VL-3B **目录** | `models/Qwen2.5-VL-3B-Instruct` |
| `MODEL_PATHS['embedding']` | bge-small-zh-v1.5 **目录** | `models/bge-small-zh-v1.5` |
| `AUDIO_CONFIG` | 采样率 16000 / 块 1024 / 单声道 / 16bit | — |
| `VIDEO_CONFIG` | 摄像头 0 / 640×480 / 30 FPS | — |
| `LLM_CONFIG` | llama.cpp 参数（n_ctx、n_gpu_layers 等） | — |

三个设计约定：

1. **路径不用绝对路径硬编码** —— 全部由 `PROJECT_ROOT` 推导，项目整体搬家不需要改代码；
2. **导入即初始化** —— `import config` 会自动创建 `data/`、`models/`、`outputs/` 等目录；
3. **设备可强制覆盖** —— 设置环境变量 `MULTIMODAL_DEVICE=cpu` 可跳过 CUDA 探测。

---

## 模型清单

| 用途 | 模型 | 体积 | 加载方式 |
|------|------|------|----------|
| 语音识别 | `iic/SenseVoiceSmall` | 897 MB | FunASR |
| 文本对话 | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2.5 GB | **llama-cpp-python** |
| 视觉理解 | `Qwen/Qwen2.5-VL-3B-Instruct` | 7.2 GB | transformers |
| 文本嵌入 | `BAAI/bge-small-zh-v1.5` | 约 90 MB | sentence-transformers |

> ⚠️ **文本对话模型是单个 `.gguf` 文件，不是目录**，必须用 `llama-cpp-python` 加载
> （`from llama_cpp import Llama`），transformers 无法读取。
> 这是阶段01 最容易踩的坑 —— 装了模型却没装 `llama-cpp-python`，到阶段03 才发现加载不了。
>
> 嵌入模型整包下载约 932 MB，下载脚本会自动清理 `onnx/`、`openvino/`、`*.ot`、`*.h5`
> 等冗余格式，精简到约 90 MB。

---

## 阶段01 使用指南

### 音频采集

```bash
python scripts/01_capture_audio.py --list-devices   # 查看音频输入设备
python scripts/01_capture_audio.py                  # 录 5 秒
python scripts/01_capture_audio.py --seconds 10     # 录 10 秒
python scripts/01_capture_audio.py --device 2       # 指定设备索引
```

代码调用：

```python
from src import AudioCapture
import numpy as np

with AudioCapture() as mic:                 # 自动 start / stop
    pcm = mic.record_seconds(5.0)           # 录 5 秒，返回 bytes
    mic.save_wav(pcm, "outputs/out.wav")    # 保存 WAV

    chunk = mic.read_chunk()                # 读一块：1024 采样点 = 2048 字节
    arr   = mic.read_chunk_np()             # 或直接拿 float32 ndarray，范围 [-1, 1]
```

### 视频采集

```bash
python scripts/02_capture_video.py --list-cameras   # 扫描摄像头
python scripts/02_capture_video.py                  # 采 100 帧
python scripts/02_capture_video.py --preview        # 实时预览（按 q 退出）
python scripts/02_capture_video.py --camera 1       # 指定摄像头
```

代码调用：

```python
from src import VideoCapture

with VideoCapture() as cam:
    frame = cam.read_frame()                # np.ndarray, (H, W, 3), BGR, uint8
    cam.save_frame(frame, "outputs/f.jpg")
    print(cam.get_info())                   # 实际分辨率/帧率
```

---

## 常见问题

| 现象 | 原因 | 解决方法 |
|------|------|----------|
| `No module named 'pyaudio'` | 未安装或安装失败 | Windows: 装 Visual C++ Build Tools，或 `pip install pipwin && pipwin install pyaudio`；Linux: `apt install portaudio19-dev`；macOS: `brew install portaudio` |
| `torch.cuda.is_available()` 返回 False | torch 装成了 CPU 版 | 检查 `nvidia-smi` 的 CUDA 版本，重装带 `+cu12x` 的 torch |
| 麦克风无声音 / RMS 接近 0 | 系统未授权或选错设备 | Windows: 设置→隐私和安全性→麦克风；用 `--list-devices` 确认索引 |
| 摄像头黑屏 | 被其他程序占用 | 关闭腾讯会议 / 系统相机 / OBS / 浏览器，重启电脑 |
| 模型下载中断 | 网络不稳定 | ModelScope SDK 支持断点续传，重跑 `download_models.py` 即可 |
| conda 环境创建失败 | 网络或镜像源问题 | 配置清华镜像源（见 `.condarc`），或用 `-c defaults` |
| `No module named 'llama_cpp'` | 未装 llama-cpp-python | `pip install llama-cpp-python==0.3.35` |
| llama-cpp-python 编译报 C++ 错误 | 缺 Visual Studio Build Tools | 用预编译 wheel（见第 2 步命令），或安装 VS Build Tools |
| 下载到一半提示磁盘写入错误 | 磁盘为 FAT32，单文件 > 4 GB | 改用 NTFS 分区（VL 模型单分片约 3.8 GB） |
| 磁盘空间不足 | 四模型共约 10.5 GB | 预留 ≥ 15 GB；嵌入模型可精简掉约 840 MB 冗余格式 |
| 摄像头索引 0 打不开 | 存在多个视频设备 | `--list-cameras` 扫描后用 `--camera N` 指定 |

---

## 阶段规划

| 阶段 | 内容 | 状态 |
|------|------|------|
| 阶段01 | 环境搭建与音视频采集 | ✅ 自检 24/24 通过 |
| 阶段02 | VAD + ASR 语音识别 | ✅ ASR 0.11s / RTF 0.022 |
| 阶段03 | 本地 LLM（GGUF）+ 知识库 RAG | ✅ 首 token 0.35s |
| 阶段04 | 视觉理解（Qwen2.5-VL）+ TTS | ✅ 通过 |
| 阶段05 | 人体姿态与手势识别 + GUI | ✅ 手势 4/4 |
| 阶段06 | 系统联调与端到端测试 | ✅ 冷启动 12.3s |

## 各阶段一键验证

```bash
conda activate multimodal_ai

# 阶段01
python scripts/00_check_env.py              # 24 项自检
python scripts/01_capture_audio.py          # → outputs/test_audio.wav
python scripts/02_capture_video.py          # → outputs/test_frame.jpg

# 阶段02
python scripts/03_test_asr.py --mode vad    # VAD 三项机制
python scripts/03_test_asr.py --mode file   # ASR 识别

# 阶段03
python scripts/04_test_llm.py               # 对话 / 流式 / 知识库模式
python scripts/05_test_kb.py                # RAG 增强 vs 基线对比

# 阶段04
python scripts/06_test_vl.py --no-camera --frames 1 2
python scripts/07_test_tts.py --no-play

# 阶段05
python scripts/08_test_detection.py --seconds 20

# 阶段06
python main.py                              # GUI 完整系统
python main.py --no-gui                     # 命令行模式
python scripts/09_e2e_test.py --quick       # 端到端 10 用例
```

---

## 版本信息

模型基线版本：2026-09。
