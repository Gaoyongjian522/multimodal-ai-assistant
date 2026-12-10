"""
src/vl_model.py —— 视觉语言模型（Qwen2.5-VL-3B）

职责：
    加载 Qwen2.5-VL-3B-Instruct，接收若干视频帧 + 文本提问，
    输出对画面的自然语言描述。

============================================================
两个必须注意的关键点（2026-09 更新，关键技术点）

1. 加载类不同
   Qwen2.5-VL-3B 在 config.json 里的 model_type 是 "qwen2_5_vl"，
   必须用 Qwen2_5_VLForConditionalGeneration；
   用 Qwen2VLForConditionalGeneration 会报权重结构不匹配。
   本模块用 _detect_model_class() 读 config.json 自动判别，
   一套代码兼容两代模型。

2. 必须用 bfloat16，不要用 fp32 + int8 动态量化
   原方案（fp32 加载后再转 int8）在量化瞬间要同时持有
   fp32(8.8 GB) 与 int8(2.2 GB) 两份模型，叠加 ASR + 文本LLM 后
   内存峰值达 23 GB，直接触发 std::bad_alloc。
   改用 bfloat16 后实测：
       加载耗时  26.0s  →  1.1s
       推理耗时  7.5s   →  8.2s（基本持平）
       内存峰值  23.4GB →  6.2GB
   注意：光加 low_cpu_mem_usage=True 解决不了（实测峰值反而略升），
        根因是量化瞬间要同时持有两份模型，只能从数据类型上根治。
============================================================

帧数为什么取 2（原为 4）：
    实测 2 帧已能看清主体与主要动作，prefill 计算量比 4 帧减半，
    CPU 推理明显更快；1 帧则丢失时间维度，无法理解动作。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Union

import torch

from config import MODEL_PATHS, VISION_CONFIG


def _detect_model_class(model_path: Union[str, Path]):
    """
    按 config.json 的 model_type 判别模型家族。

    Returns:
        Qwen2_5_VLForConditionalGeneration 或 Qwen2VLForConditionalGeneration
    """
    from transformers import (
        Qwen2VLForConditionalGeneration,
        Qwen2_5_VLForConditionalGeneration,
    )

    model_type = ""
    cfg = Path(model_path) / "config.json"
    if cfg.exists():
        try:
            model_type = json.loads(cfg.read_text(encoding="utf-8")).get("model_type", "")
        except Exception:
            model_type = ""

    if model_type == "qwen2_5_vl":
        return Qwen2_5_VLForConditionalGeneration
    return Qwen2VLForConditionalGeneration


class VLModel:
    """
    Qwen2.5-VL-3B 视觉语言模型封装。

    用法::

        vl = VLModel()                                   # 建议懒加载
        msgs = vl.create_messages(["f1.jpg", "f2.jpg"], "画面里有什么？")
        print(vl.generate_response(msgs))

    Attributes:
        max_pixels: 每帧最大像素数，256*28*28 —— 控制视觉 token 数量，
                    不限制的话 prefill 会极慢
    """

    SYSTEM_PROMPT = (
        "你是多模态AI助手的视觉模块，正在通过摄像头观察用户所在的环境。"
        "请根据画面内容，用简洁的中文回答用户的问题。"
        "描述要客观准确，不要臆测画面中没有的东西。"
    )

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
        max_pixels: int = 256 * 28 * 28,
    ) -> None:
        from transformers import AutoProcessor

        self.model_path = Path(model_path or MODEL_PATHS["vision"])
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"VL 模型不存在：{self.model_path}\n"
                f"请先运行：python scripts/download_models.py"
            )

        self.device = device or VISION_CONFIG["device"]
        self.max_pixels = max_pixels
        self.quantized = False

        model_cls = _detect_model_class(self.model_path)

        # ------------------------------------------------------------
        # 加载策略（2026-09-15 修订）：
        #   原方案是 CPU bfloat16 —— 3B 模型要占约 7.2GB 系统内存，实测
        #   运行中可用内存常不足（LLM/浏览器等已占用），GUI 的内存守卫
        #   会直接拒绝加载，视觉模式形同虚设。
        #   现改为：CUDA 可用时用 **4bit(NF4) 量化直接进显存**，
        #   显存占用约 2.3GB（8GB 卡在 LLM 已占 ~3GB 后仍放得下），
        #   既绕开内存不足，推理速度也远快于 CPU。
        #   bitsandbytes 缺失或显存 <3GB 时自动回退 CPU bfloat16。
        # ------------------------------------------------------------
        use_cuda = self.device.startswith("cuda") and torch.cuda.is_available()
        load_kwargs: dict = dict(torch_dtype=torch.bfloat16, low_cpu_mem_usage=True)
        if use_cuda:
            free_b, _total = torch.cuda.mem_get_info()
            if free_b / 1024**3 < 3.0:
                print(
                    f"[VL] 可用显存仅 {free_b / 1024**3:.1f}GB（4bit 加载约需 3GB），回退 CPU"
                )
                use_cuda = False
            else:
                try:
                    from transformers import BitsAndBytesConfig

                    load_kwargs.update(
                        quantization_config=BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_compute_dtype=torch.bfloat16,
                        ),
                        device_map={"": 0},
                    )
                    self.quantized = True
                except ImportError:
                    print(
                        "[VL] 未安装 bitsandbytes（pip install bitsandbytes），"
                        "跳过 4bit 量化，回退 CPU"
                    )
                    use_cuda = False

        dtype_name = "4bit/NF4 进显存" if self.quantized else "bfloat16"
        print(f"[VL] 加载 {self.model_path.name}（{model_cls.__name__}, {dtype_name}）...")

        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_path), use_fast=True
        )
        self.model = model_cls.from_pretrained(
            str(self.model_path),
            **load_kwargs,
        )
        self.model.eval()

        if self.quantized:
            # 量化加载时 device_map 已把权重放进显存，不能再 .to()
            self.device = "cuda"
        elif self.device.startswith("cuda") and torch.cuda.is_available():
            try:
                self.model.to("cuda")
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                self.device = "cpu"
                print("[VL] 显存不足，已自动回退到 CPU 推理")

        print(f"[VL] 加载完成，用时 {time.time() - t0:.1f} s，设备 {self.device}")

    # ------------------------------------------------------------
    def create_messages(
        self,
        video_paths: list[str],
        text_prompt: str,
        fps: float = 1.0,
    ) -> list[dict]:
        """
        构造多模态 messages。

        Args:
            video_paths: 帧图片路径列表（建议 2 帧）
            text_prompt: 用户提问
            fps:         帧率，1.0 表示每秒取 1 帧
        """
        return [
            {
                "role": "system",
                "content": [{"type": "text", "text": self.SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_paths,
                        "fps": fps,
                        "max_pixels": self.max_pixels,   # 控制视觉 token 数
                    },
                    {"type": "text", "text": text_prompt},
                ],
            },
        ]

    # ------------------------------------------------------------
    def generate_response(
        self,
        messages: list[dict],
        max_new_tokens: int = VISION_CONFIG["max_new_tokens"],
    ) -> str:
        """
        执行视觉推理。

        流程：apply_chat_template → process_vision_info → 前向生成 → 解码
        """
        from qwen_vl_utils import process_vision_info

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        if self.device.startswith("cuda") and torch.cuda.is_available():
            inputs = inputs.to("cuda")

        t0 = time.time()
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=VISION_CONFIG["temperature"],
            )

        # 只保留新生成的部分
        generated_ids_trimmed = [
            out_ids[len(in_ids):]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        result = output_text[0].strip() if output_text else ""
        print(f"[VL] 推理完成，用时 {time.time() - t0:.1f} s")
        return result

    # ------------------------------------------------------------
    def describe_frames(
        self,
        frame_paths: list[str],
        prompt: str = "请用一到两句话描述画面内容。",
    ) -> str:
        """便捷方法：直接对若干帧提问。"""
        return self.generate_response(self.create_messages(frame_paths, prompt))

    def __repr__(self) -> str:
        return f"VLModel(model={self.model_path.name}, device={self.device})"
