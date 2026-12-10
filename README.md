

*

> ⚠️ **本包不含模型权重。**
> 四个预训练模型合计约 **10.5 GB**，无法随源码提交。
> 请先阅读本文第四节「三步跑起来」，按《模型获取说明.md》下载模型后即可运行。

---

## 一、项目是什么

一个**完全在本地运行**的多模态 AI 助手。所有模型推理均在本机完成，语音与摄像头画面不上传任何服务器。

打通了六条技术链路：

| 链路 | 能力 | 使用的模型 / 技术 |
|---|---|---|
| 语音识别 | 麦克风说话 → 转文字 | SenseVoiceSmall（FunASR） |
| 语音活动检测 | 自动断句，不用按键 | webrtcvad + 三段式缓冲 |
| 大模型对话 | 中文问答、流式输出 | Qwen3-4B-Instruct（GGUF int4） |
| 知识库增强 | 基于自有文档回答，注明来源 | bge-small-zh-v1.5 + FAISS（RAG） |
| 视觉理解 | 看摄像头画面并描述 | Qwen2.5-VL-3B-Instruct |
| 语音合成 | 把回答读出来 | edge-tts 流式播放 |
| 手势交互 | 免触控控制（点赞/倒赞/手掌等 6 种） | MediaPipe Pose + Hands |

**交互方式**：语音提问、手势控制、摄像头场景问答，全程无需触碰键鼠。

---

## 二、本包包含什么 / 不包含什么

### ✅ 包含（完整可运行的源码框架，共约 1.6 MB）

| 目录 / 文件 | 内容 |
|---|---|
| `main.py` | 系统主入口，一键启动完整助手 |
| `menu.py` | 分阶段菜单，可单步验证各阶段 |
| `launch.bat` | Windows 双击启动脚本 |
| `config/` | 全局配置（路径、超参、设备选择集中管理） |
| `src/` | 20 个核心模块（采集、VAD、ASR、LLM、RAG、VL、TTS、手势、GUI…） |
| `scripts/` | 10 个分阶段测试脚本 + **模型下载脚本** |
| `data/knowledge_base/` | 知识库示例文档（35 份），RAG 开箱可演示 |
| `outputs/` | 各阶段测试的原始输出证据（CSV / TXT） |
| `docs/` | 过程文档（六阶段实施指南、闪退排查报告等） |

### ❌ 不包含

| 排除项 | 原因 |
|---|---|
| `models/`（约 10.5 GB） | 模型权重，体积过大，需单独下载 |
| `temp_files/`（约 10 MB） | 调试期临时产物（日志、测试音频、截图） |
| `__pycache__/` | Python 字节码缓存 |
| 测试用音频 / 图片 | 过程性二进制产物，非源码 |

---

## 三、运行需要什么

### 硬件（本组实测环境）

- GPU：**NVIDIA RTX 4070 Laptop，8 GB 显存**
- CUDA：12.6
- 内存：16 GB 及以上
- 系统：Windows 11
- 外设：麦克风、摄像头

> 无 GPU 也可运行，但视觉理解（VL）与大模型会显著变慢（实测 VL 推理 CPU 157 秒 vs GPU 2.5 秒）。

### 软件

- Python **3.10**（conda 环境名建议 `multimodal_ai`）
- 依赖见 `requirements.txt`

---

## 四、三步跑起来

### 步骤 1：创建环境并安装依赖

```bash
conda create -n multimodal_ai python=3.10 -y
conda activate multimodal_ai

pip install uv                       # 用 uv 解析依赖，避免 pip 回溯 15 分钟无进展
uv pip install -r requirements.txt
```

**⚠️ 两个必须注意的坑（本组实测踩过）：**

1. **llama-cpp-python 必须装 CUDA 版。** 默认 PyPI 装的是纯 CPU 版，4B 模型只有约 1.9 字/秒（单轮问答 78 秒，像卡死）。装 CUDA 版后约 42 字/秒（单轮 4.4 秒）：

   ```bash
   pip install "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.35-cu125/llama_cpp_python-0.3.35-py3-none-win_amd64.whl" --force-reinstall
   ```

2. **装完后把 numpy 降回 1.26.4。** 上面的 wheel 会把 numpy 升到 2.x，而 mediapipe 0.10.x 要求 numpy<2，否则手势模块直接崩溃：

   ```bash
   pip install "numpy==1.26.4"
   ```

验证安装：`python scripts/00_check_env.py`

### 步骤 2：下载模型

```bash
python scripts/download_models.py
```

脚本会从 ModelScope 下载全部 4 个模型到 `models/` 目录，带断点续传与完整性校验。
也支持按需下载，例如只下 ASR 和 LLM：

```bash
python scripts/download_models.py --only asr llm
python scripts/download_models.py --skip vision     # 跳过最大的视觉模型
python scripts/download_models.py --dry-run         # 只看计划，不下载
```

> 需要预留约 **12 GB** 磁盘空间。详见《模型获取说明.md》。

### 步骤 3：运行

```bash
python main.py        # 启动完整助手（GUI）
python menu.py        # 分阶段菜单，便于逐项验收
```

或 Windows 下直接双击 `launch.bat`。

---

## 五、目录结构

```
第九组_多模态AI助手_源码（不含模型）/
├── README.md                  ← 本文件
├── 模型获取说明.md             ← 模型清单与下载方式
├── 项目结构说明.md             ← 每个模块负责什么
├── main.py / menu.py / launch.bat / 启动助手.bat
├── requirements.txt
├── config/                    全局配置
├── src/                       核心模块（20 个）
├── scripts/                   分阶段测试 + 模型下载
├── data/knowledge_base/       知识库示例文档
├── outputs/                   测试输出证据
├── docs/                      过程文档
└── .gitignore                 忽略模型与运行缓存
```

各模块职责见《项目结构说明.md》。

---

## 六、关键实测指标

数据来自 `outputs/` 下的原始测试记录，可复核。

| 指标 | 结果 |
|---|---|
| ASR 实时率（RTF） | 0.022（4.99 秒音频耗时 0.11 秒） |
| LLM 生成速度 | 约 42 字/秒（CUDA，int4 量化） |
| 端到端语音问答 | 约 4.4 秒 |
| VL 视觉推理 | 约 2.5 秒（GPU 4bit 量化） |
| 手势识别 | 构造用例 4/4 正确 |
| 知识库问答 | 20 道抽查题全部命中 |

---

## 七、已知限制

1. **视觉模型依赖显存。** 8 GB 显存下需 4bit 量化才能放入 GPU；显存不足时代码会自动回退 CPU，速度明显下降。
2. **TTS 依赖在线服务。** edge-tts 走微软公共接口，离线环境下语音合成不可用（其余功能均离线）。
3. **知识库检索为暴力精确检索**，未做规模化优化，适合千篇级文档。
4. **推荐系统与多模态个性化推荐模块尚未开展**，可作为后续扩展方向。

---

## 八、材料索引

| 想看什么 | 看哪里 |
|---|---|
| 项目整体介绍与模块职责 | `README.md`、`项目结构说明.md` |
| 六个阶段做了什么、如何验收 | `docs/六阶段实施指南与验收报告.md` |
| 开发中遇到的坑与修复过程 | `docs/闪退问题排查与修复报告.md` |
| 知识库能问什么问题 | `docs/知识库可提问问题清单.md` |
| 模块源码职责 | `项目结构说明.md` |
