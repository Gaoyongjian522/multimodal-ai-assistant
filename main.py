"""
main.py —— 多模态AI助手 系统统一入口

启动方式::

    conda activate multimodal_ai
    python main.py                    # 完整系统（GUI）
    python main.py --no-gui           # 命令行模式
    python main.py --no-audio         # 不启动麦克风（VL/手势测试用）

初始化顺序（严格遵守）::

    1. 加载配置 + set_seed(42)
    2. 加载模型：ASR → 文本LLM（VL 延迟加载，首次用视觉模式时才实例化）
    3. 初始化检测器 + 手势识别器
    4. 初始化知识库
    5. 初始化音频/视频采集 + 线程
    6. 创建 GUI 窗口（或命令行循环）
    7. 连接信号槽
    8. 启动采集线程

为什么 VL 要懒加载：
    Qwen2.5-VL-3B 有 7.2 GB。启动时就加载会明显拖慢冷启动，
    且常驻占用大量内存，而 VL 只在用户主动"看场景"时才用得到。
    正确做法：首次进入视觉模式时才实例化，并用状态提示告知用户。
"""
from __future__ import annotations

# ------------------------------------------------------------------
# 关键：在任何 numpy / torch / llama_cpp 被导入之前设置环境变量。
#
# 1) KMP_DUPLICATE_LIB_OK=TRUE
#    本机同时存在 torch(MKL/libiomp5md.dll)、llama.cpp(OpenMP)、
#    MediaPipe 等多份 OpenMP 运行库。Windows 上重复初始化会直接
#    abort 进程（无 Python 栈、crash.log 为空的"闪退"），
#    典型报错是 "OMP: Error #15: Initializing libiomp5md.dll ..."。
#
# 2) OMP_NUM_THREADS 限制
#    避免每个库都开满线程抢 CPU，引发调度抖动与偶发崩溃。
#
# 3) CUDA 相关：不做手动初始化，交给各库自己管理；
#    但必须保证「GPU 模型在哪个线程加载，就在哪个线程推理」。
# ------------------------------------------------------------------
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import sys
import threading
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    AUDIO_CONFIG,
    DEVICE,
    MODEL_PATHS,
    PATHS,
    VIDEO_CONFIG,
    set_seed,
)


def _install_excepthook() -> None:
    """
    把未捕获的异常写进 temp_files/crash.log。

    为什么要：GUI 程序"闪退"时控制台往往一闪而过，
    没有堆栈就没法定位。落盘后可以直接把日志拿出来看。
    """
    import traceback

    log_file = PROJECT_ROOT / "temp_files" / "crash.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)

    def hook(exc_type, exc, tb) -> None:
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            with open(log_file, "a", encoding="utf-8") as f:
                f.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} ====\n{text}")
        except OSError:
            pass
        print(text)

    sys.excepthook = hook


def build_system(args) -> dict:
    """
    按固定顺序构建所有模块。

    Returns:
        dict: 各模块实例
    """
    t_start = time.time()
    print("\n" + "=" * 70)
    print("  多模态AI助手 —— 系统启动")
    print("=" * 70)
    print(f"  项目根目录 : {PROJECT_ROOT}")
    print(f"  推理设备   : {DEVICE}")
    print(f"  Python     : {sys.version.split()[0]}")
    print("=" * 70 + "\n")

    # 1. 固定随机种子，保证可复现
    set_seed(42)
    print("[1/8] 配置加载完成，随机种子固定为 42")

    modules: dict = {}

    # 2. ASR（先加载，体积最小，失败最快暴露）
    if not args.no_audio:
        from src.asr import ASREngine

        print("\n[2/8] 加载语音识别模型 SenseVoiceSmall ...")
        # 先用知识库构建领域词表：既作为 ASR 热词提示，也用于后置同音纠错
        # （解决「国脉」被识别成「果脉」导致检索不到知识库内容的问题）
        corrector = None
        try:
            from src.vocab_corrector import VocabularyCorrector

            t_v = time.time()
            corrector = VocabularyCorrector.from_knowledge_base(
                PATHS["data"] / "knowledge_base"
            )
            print(
                f"      领域词表 {len(corrector)} 条（{time.time() - t_v:.1f}s）"
            )
        except Exception as e:
            print(f"      [WARN] 领域词表构建失败，跳过纠错：{e}")
        modules["corrector"] = corrector

        modules["asr"] = ASREngine(
            hotword=corrector.hotwords if corrector else None
        )
        modules["asr"].warmup()
    else:
        print("\n[2/8] 跳过 ASR（--no-audio）")
        modules["asr"] = None

    # 3. 文本 LLM（GGUF）
    from src.text_llm import TextLLM

    print("\n[3/8] 准备文本大模型 Qwen3-4B GGUF ...")
    # lazy=True：不在主线程加载！
    # llama.cpp 的 CUDA 上下文会绑定到"加载时所在的线程"，
    # 而实际推理发生在 GUI 的常驻 LLMWorker 线程。若这里在主线程加载，
    # 就是跨线程使用 CUDA 上下文 → 随机段错误（退出码 139）。
    # 改为惰性加载后，模型会在 LLMWorker 线程首次提问时才载入，
    # 加载与推理同线程，CUDA 上下文稳定。
    modules["llm"] = TextLLM(n_gpu_layers=0 if args.cpu_llm else None, lazy=True)
    print("      （VL 模型将延迟到首次使用视觉模式时加载）")

    # 4. 知识库（必须在 MediaPipe 之前初始化！）
    #
    # 顺序很重要：sentence-transformers 加载嵌入模型时会创建 torch 的
    # OpenMP/MKL 线程池；MediaPipe 随后会创建 TensorFlow Lite 的 XNNPACK
    # 线程池。二者在同一进程里"交叉初始化"会偶发段错误（退出码 139），
    # 表现为"启动到一半就闪退"。先把 torch 侧完全建好，再起 MediaPipe，
    # 让两个线程池按固定顺序创建，实测可消除该崩溃。
    from src.knowledge_base import VectorStore
    from src.rag import RAGPipeline

    print("\n[4/8] 初始化知识库（嵌入模型 bge-small-zh-v1.5）...")
    modules["vector_store"] = VectorStore()

    # 4.5 用户个人记忆（必须在 RAG 之前创建）
    from src.memory import PersonalMemory

    modules["memory"] = PersonalMemory(
        PATHS["data"] / "personal_memory.json",
        str(MODEL_PATHS["embedding"]),
    )
    print(f"      已加载 {len(modules['memory'])} 条历史个人记忆")

    modules["rag"] = RAGPipeline(
        modules["vector_store"], modules["llm"], memory=modules["memory"]
    )

    # 自动导入 data/knowledge_base 下的已有文档
    kb_dir = PATHS["data"] / "knowledge_base"
    if kb_dir.exists():
        n = modules["rag"].import_directory(kb_dir)
        if n:
            print(f"      已自动导入 {n} 个文本块")

    # 5. 人体检测 + 手势识别
    if not args.no_vision:
        from src.gesture import GestureRecognizer
        from src.gesture_actions import GestureActionMapper
        from src.human_detector import HumanDetector

        print("\n[5/8] 初始化 MediaPipe 检测器 ...")
        modules["detector"] = HumanDetector(model_complexity=1, max_num_hands=2)
        modules["gesture"] = GestureRecognizer(cooldown_seconds=2.0)
        modules["mapper"] = GestureActionMapper()
    else:
        print("\n[5/8] 跳过检测器（--no-vision）")
        modules["detector"] = modules["gesture"] = modules["mapper"] = None

    # 6. TTS
    from src.bridge import Bridge
    from src.tts import TTSEngine
    from src.tts_player import StreamingTTSPlayer

    print("\n[6/8] 初始化语音合成 ...")
    tts = TTSEngine(output_dir=PATHS["temp_files"])
    # 关键：在主线程预初始化音频设备。
    # 若等到 TTS 播放线程里再初始化 SDL/pygame，会和 Qt 抢音频设备，
    # Windows 上表现为无堆栈的进程崩溃（闪退）。
    try:
        tts.init_mixer()
        print("      音频设备已在主线程就绪")
    except Exception as e:
        print(f"      [WARN] 音频设备初始化失败：{e}")
    modules["tts"] = tts
    modules["tts_player"] = StreamingTTSPlayer(tts)
    modules["tts_player"].start()
    modules["bridge"] = Bridge()

    # 7. 采集器与线程
    print("\n[7/8] 初始化音视频采集 ...")
    from src.audio_capture import AudioCapture
    from src.audio_thread import AudioStreamThread
    from src.modal_router import ModalRouter
    from src.vad import VADProcessor
    from src.video_capture import VideoCapture

    modules["router"] = ModalRouter()

    modules["video"] = VideoCapture(
        camera_id=VIDEO_CONFIG["camera_id"],
        width=VIDEO_CONFIG["width"],
        height=VIDEO_CONFIG["height"],
    )
    try:
        modules["video"].start()
        print(f"      摄像头已打开 {modules['video'].actual_width}x{modules['video'].actual_height}")
    except Exception as e:
        print(f"      [WARN] 摄像头不可用：{e}")
        modules["video"] = None

    if not args.no_audio and modules["asr"]:
        modules["mic"] = AudioCapture(
            rate=AUDIO_CONFIG["rate"],
            chunk=AUDIO_CONFIG["chunk"],
            channels=AUDIO_CONFIG["channels"],
        )
        modules["vad"] = VADProcessor()
        try:
            modules["mic"].start()
            modules["audio_thread"] = AudioStreamThread(
                modules["mic"], modules["vad"], modules["asr"],
                save_segments=True,
                text_corrector=(
                    modules["corrector"].correct if modules.get("corrector") else None
                ),
            )
            modules["audio_thread"].start()
            print("      麦克风 + VAD + ASR 线程已启动")
        except Exception as e:
            # 麦克风被其它程序占用 / 上一个进程没退干净时，
            # 不能让整个系统起不来——降级为"无语音"继续运行
            print(f"      [WARN] 麦克风启动失败，本次无语音输入：{e}")
            print("             （常见原因：麦克风被其它软件独占，或旧进程未退出）")
            modules["mic"] = None
            modules["audio_thread"] = None
    else:
        modules["mic"] = None
        modules["audio_thread"] = None

    # 8. 完成
    print(f"\n[8/8] 全部就绪，总启动耗时 {time.time() - t_start:.1f} s")
    print("=" * 70 + "\n")

    return modules


def run_gui(modules: dict) -> int:
    """启动 PyQt5 界面。"""
    from PyQt5.QtWidgets import QApplication

    from src.gui import MainWindow

    app = QApplication(sys.argv)
    window = MainWindow(
        video_capture=modules.get("video"),
        audio_thread=modules.get("audio_thread"),
        detector=modules.get("detector"),
        gesture_recognizer=modules.get("gesture"),
        action_mapper=modules.get("mapper"),
        rag=modules.get("rag"),
        tts_player=modules.get("tts_player"),
        router=modules.get("router"),
        memory=modules.get("memory"),
    )

    # 信号接线统一在 MainWindow._connect_signals() 内完成。
    # 注意：不要在这里用 modules["bridge"] 再接一遍——那是另一个 Bridge 实例，
    # 之前用它的 asr_result 覆写了 audio_thread.on_result，导致识别结果
    # 发到一个没人连接的信号上，界面永远收不到"你：xxx"
    # （手势正常是因为手势信号走的是窗口自己的 bridge）。

    window.show()
    print("GUI 已启动，关闭窗口即可退出。\n")

    code = app.exec_()
    cleanup(modules)
    return code


def run_cli(modules: dict) -> int:
    """命令行交互模式（无 GUI，便于服务器/调试环境演示）。"""
    print("命令行模式。直接输入文字提问，输入 /quit 退出。")
    print("支持指令：/vision 切视觉模式，/text 切文本模式，/auto 恢复自动\n")

    router = modules["router"]
    rag = modules["rag"]

    while True:
        try:
            q = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not q:
            continue
        if q in ("/quit", "/exit", "quit"):
            break

        mode = router.route(q)
        t0 = time.time()

        if mode == "vision":
            handle_vision(modules, q)
        else:
            print("助手> ", end="", flush=True)
            try:
                for chunk in rag.answer(q, stream=True):
                    print(chunk, end="", flush=True)
                print()
            except Exception as e:
                print(f"\n[错误] {e}")

        print(f"（耗时 {time.time() - t0:.1f}s，模式 {mode}）\n")

    cleanup(modules)
    return 0


def handle_vision(modules: dict, query: str) -> None:
    """VL 懒加载 + 取 2 帧推理。"""
    import cv2

    if modules.get("vl") is None:
        from src.vl_model import VLModel

        print("[VL] 首次使用，正在加载视觉模型（约 10~60 秒）...")
        modules["vl"] = VLModel()

    frames_dir = PATHS["temp_files"] / "vl_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    cam = modules.get("video")
    paths = []
    if cam is not None:
        for i in range(2):
            p = frames_dir / f"frame_{i}.jpg"
            cv2.imwrite(str(p), cam.read_frame())
            paths.append(str(p))
            if i == 0:
                time.sleep(0.15)

    if not paths:
        print("[VL] 没有可用画面")
        return

    print("助手> ", end="", flush=True)
    try:
        ans = modules["vl"].describe_frames(paths, query)
        print(ans)
    except Exception as e:
        print(f"\n[VL 错误] {e}")


def cleanup(modules: dict) -> None:
    """按序释放所有资源，确保进程能干净退出。"""
    print("\n正在退出，释放资源...")

    order = [
        ("audio_thread", lambda m: m.stop(timeout=3)),
        ("tts_player", lambda m: m.stop(timeout=3)),
        ("mic", lambda m: m.stop()),
        ("video", lambda m: m.stop()),
        ("detector", lambda m: m.close()),
        ("tts", lambda m: m.quit()),
    ]
    for key, fn in order:
        m = modules.get(key)
        if m is None:
            continue
        try:
            fn(m)
            print(f"  [OK] {key} 已释放")
        except Exception as e:
            print(f"  [WARN] {key} 释放失败：{e}")

    print("已退出。")


def main() -> int:
    ap = argparse.ArgumentParser(description="多模态AI助手")
    ap.add_argument("--no-gui", action="store_true", help="命令行模式")
    ap.add_argument("--no-audio", action="store_true", help="不启动麦克风")
    ap.add_argument("--no-vision", action="store_true", help="不启动人体检测")
    ap.add_argument(
        "--cpu-llm",
        action="store_true",
        help="LLM 强制走 CPU（GPU 推理不稳定/崩溃时的兜底选项）",
    )
    args = ap.parse_args()

    _install_excepthook()

    try:
        modules = build_system(args)
    except Exception as e:
        print(f"\n[启动失败] {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return run_cli(modules) if args.no_gui else run_gui(modules)


if __name__ == "__main__":
    sys.exit(main())
