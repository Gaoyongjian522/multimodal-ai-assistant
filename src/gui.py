"""
src/gui.py —— PyQt5 主窗口

职责：
    把摄像头画面、识别结果、对话记录、控制按钮整合到一个窗口。

布局::

    ┌─────────────────────────┬──────────────────────┐
    │                         │                      │
    │   摄像头实时画面         │   对话 / 日志区域     │
    │   (QLabel + 骨架叠加)    │   (QTextEdit)        │
    │                         │                      │
    ├─────────────────────────┴──────────────────────┤
    │ [开始聆听] [看场景] [导入文档] [清空]   状态栏    │
    └────────────────────────────────────────────────┘

三个必须遵守的 Qt 规则：
    1. 子线程绝不直接操作 UI 组件，一律通过 pyqtSignal 投递到主线程
    2. 视频刷新用 QTimer（33ms ≈ 30fps），不用 while True
    3. 人体检测按固定间隔触发（每 100ms），不逐帧跑，否则 CPU 打满
"""
from __future__ import annotations

import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from config import PATHS
from PyQt5.QtCore import Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from config import VIDEO_CONFIG
from src.bridge import Bridge


class MainWindow(QMainWindow):
    """
    多模态 AI 助手主窗口。

    通过构造函数注入各业务对象，GUI 本身不含算法逻辑，
    只负责「显示」和「把用户操作转成回调」。
    """

    DETECT_INTERVAL_MS = 100    # 人体检测节流间隔
    # 把 pygame/SDL 的播放请求投递到 GUI 线程执行
    playRequested = pyqtSignal(object)

    FRAME_INTERVAL_MS = 33      # 画面刷新间隔（≈30fps）

    def __init__(
        self,
        video_capture=None,
        audio_thread=None,
        detector=None,
        gesture_recognizer=None,
        action_mapper=None,
        rag=None,
        tts_player=None,
        router=None,
        vl_model=None,
        memory=None,
        parent=None,
    ) -> None:
        super().__init__(parent)

        self.video_capture = video_capture
        self.audio_thread = audio_thread
        self.detector = detector
        self.gesture_recognizer = gesture_recognizer
        self.action_mapper = action_mapper
        self.rag = rag
        self.tts_player = tts_player
        self.router = router
        self.vl_model = vl_model
        self.memory = memory

        self.bridge = Bridge()
        self.current_frame: Optional[np.ndarray] = None
        self.last_detect_time = 0.0
        self.vl_loading = False

        # 常驻推理线程的任务队列（所有 LLM/VL 推理都在这一个线程里串行执行）
        self._task_queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker: Optional[threading.Thread] = None
        self._start_answer_worker()

        self.setWindowTitle("多模态AI助手")
        self.resize(1280, 720)

        self._setup_ui()
        self._connect_signals()
        self._start_timers()

        self.append_log("系统就绪。默认已开始聆听，直接对着麦克风说话即可。")

    # ============================================================
    # UI 搭建
    # ============================================================
    def _setup_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # ---- 上：画面 + 日志 ----
        splitter = QSplitter(Qt.Horizontal)

        self.video_label = QLabel("摄像头未启动")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet(
            "background:#1e1e1e; color:#999; font-size:16px;"
        )
        splitter.addWidget(self.video_label)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Microsoft YaHei", 10))
        self.log_text.setStyleSheet("background:#fafafa;")
        splitter.addWidget(self.log_text)

        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, stretch=1)

        # ---- 下：控制按钮 ----
        btn_row = QHBoxLayout()

        self.btn_listen = QPushButton("开始聆听")
        self.btn_vision = QPushButton("看场景 (VL)")
        self.btn_kb = QPushButton("导入文档")
        self.btn_clear = QPushButton("清空日志")

        for b in (self.btn_listen, self.btn_vision, self.btn_kb, self.btn_clear):
            b.setMinimumHeight(36)
            btn_row.addWidget(b)

        # 按钮文案必须与音频线程真实状态一致：
        # main.py 启动后线程已在监听（未 pause），此时应显示"暂停聆听"，
        # 否则用户点击"开始聆听"会反而把识别暂停掉。
        self._sync_listen_button()

        self.btn_listen.clicked.connect(self._on_toggle_listen)
        self.btn_vision.clicked.connect(self._on_vision)
        self.btn_kb.clicked.connect(self._on_import_doc)
        self.btn_clear.clicked.connect(self.log_text.clear)

        btn_row.addStretch(1)
        self.status_label = QLabel("就绪")
        self.status_label.setStyleSheet("color:#555;")
        btn_row.addWidget(self.status_label)

        root.addLayout(btn_row)

    def _connect_signals(self) -> None:
        self.bridge.log.connect(self.append_log)
        self.bridge.asr_result.connect(self._on_asr_result)
        self.bridge.llm_chunk.connect(self._on_llm_chunk)
        self.bridge.llm_finished.connect(self._on_llm_finished)
        self.bridge.gesture_detected.connect(self._on_gesture)
        self.bridge.status.connect(self._on_status)
        self.bridge.error.connect(lambda m: self.append_log(f"[错误] {m}"))

        # 让 TTS 播放器把 SDL/pygame 调用投递到 GUI 线程执行，
        # 避免子线程触碰 SDL 定时器导致的进程崩溃
        self.playRequested.connect(self._run_in_gui_thread)
        if self.tts_player is not None:
            self.tts_player.set_invoker(self.playRequested.emit)

        # 业务侧信号接入
        if self.audio_thread is not None and hasattr(self.audio_thread, "on_result"):
            self.audio_thread.on_result = lambda t: self.bridge.asr_result.emit(t)

        # TTS 播报期间暂停收音、播完自动恢复，防止扬声器声音被麦克风
        # 重新识别造成"自问自答"死循环
        if self.tts_player is not None and self.audio_thread is not None:
            self.tts_player.on_playback_start = self.audio_thread.pause
            self.tts_player.on_playback_end = self.audio_thread.resume

    def _start_timers(self) -> None:
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self._update_frame)
        self.frame_timer.start(self.FRAME_INTERVAL_MS)

    def closeEvent(self, event) -> None:  # noqa: N802
        """
        关闭窗口前主动停掉定时器与采集。

        不停会出现 `QObject::~QObject: Timers cannot be stopped from
        another thread`（我复现时确实抓到了），该警告之后常跟着崩溃。
        """
        try:
            timer = getattr(self, "frame_timer", None)
            if timer is not None:
                timer.stop()
        except Exception:
            pass
        # 通知常驻推理线程退出
        try:
            self._task_queue.put(None)
        except Exception:
            pass
        try:
            if self.video_capture is not None:
                self.video_capture.stop()
        except Exception:
            pass
        super().closeEvent(event)

    # ============================================================
    # 画面刷新
    # ============================================================
    @pyqtSlot()
    def _update_frame(self) -> None:
        """定时取帧 → 检测（节流）→ 显示。"""
        if self.video_capture is None:
            return

        try:
            frame = self.video_capture.read_frame()
        except Exception:
            return
        # 摄像头偶尔返回空帧，直接往下走会让 cvtColor 抛异常甚至崩进程
        if frame is None or getattr(frame, "size", 1) == 0:
            return

        self.current_frame = frame

        # 人体检测：每 100ms 一次，避免 CPU 打满
        now = time.time()
        if self.detector is not None and (now - self.last_detect_time) * 1000 >= self.DETECT_INTERVAL_MS:
            self.last_detect_time = now
            self._run_detection(frame)

        self._show_frame(frame)

    def _run_detection(self, frame: np.ndarray) -> None:
        """跑一次人体检测 + 手势识别（结果直接叠加到画面上）。"""
        try:
            results = self.detector.process_frame(frame)
            if results.get("pose") or results.get("hands"):
                self.detector.draw_landmarks(frame, results)

            for hand in results.get("hands", []):
                if self.gesture_recognizer is None:
                    break
                gesture = self.gesture_recognizer.recognize(hand)
                if gesture:
                    self.bridge.gesture_detected.emit(gesture)
                break     # 只处理第一只手，避免双手混乱
        except Exception as e:
            pass          # 检测失败不影响画面显示

    def _show_frame(self, frame: np.ndarray) -> None:
        """BGR ndarray → QImage → QLabel。"""
        if frame is None:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        # .copy() 很关键：QImage 只是引用 ndarray 的内存，
        # 数组被回收后 QImage 会指向已释放的地址 → 随机崩溃
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

    # ============================================================
    # 槽函数
    # ============================================================
    @pyqtSlot(object)
    def _run_in_gui_thread(self, fn) -> None:
        """在主线程执行被投递过来的函数（供 TTS 播放器播放音频用）。"""
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            print(f"[GUI] 主线程执行失败：{type(e).__name__}: {e}")

    @pyqtSlot(str)
    def append_log(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_text.append(f"[{ts}] {text}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    @pyqtSlot(str)
    def _on_status(self, text: str) -> None:
        self.status_label.setText(text)

    @pyqtSlot(str)
    def _on_asr_result(self, text: str) -> None:
        self.append_log(f"你：{text}")
        if self.tts_player:
            self.tts_player.interrupt()     # 用户说新话时打断旧播报（保留播放线程）
        self._process_query(text)

    @pyqtSlot(str)
    def _on_llm_chunk(self, chunk: str) -> None:
        """流式片段：追加到日志末尾（简化处理，直接 append）。"""
        cursor = self.log_text.textCursor()
        cursor.movePosition(cursor.End)
        cursor.insertText(chunk)
        self.log_text.setTextCursor(cursor)

    @pyqtSlot(str)
    def _on_llm_finished(self, text: str) -> None:
        """流式输出结束：补一个换行。TTS 已在 _answer_text 内流式处理，不再重复入队。"""
        self.append_log("")

    @pyqtSlot(str)
    def _on_gesture(self, gesture: str) -> None:
        names = getattr(self.action_mapper, "GESTURE_NAMES", {})
        self.append_log(f"手势：{names.get(gesture, gesture)}")
        if self.action_mapper:
            self.action_mapper.last_frame = self.current_frame
            self.action_mapper.handle_gesture(
                gesture,
                frame=self.current_frame,
                on_stop=self._on_stop,
                on_start_listening=self._on_toggle_listen,
            )

    # ---------------- 查询处理 ----------------
    def _process_query(self, query: str) -> None:
        """把用户问句投递给常驻推理线程（不新建线程，见下方说明）。"""
        # 先尝试把这句话里的个人事实记下来（疑问句、太短的句子会被过滤）
        if self.memory is not None:
            self.memory.add_fact(query)
        self._task_queue.put(query)

    def _start_answer_worker(self) -> None:
        """
        启动唯一的常驻推理线程。

        为什么必须是"唯一常驻"而不是每次提问新建一个线程：
            llama.cpp 的 CUDA 上下文在模型加载时绑定到线程，
            每次提问换一个新线程去推理，会让 CUDA 上下文被跨线程使用，
            结果是随机的段错误（SIGSEGV，退出码 139）——
            表现就是"说完话/问完问题就闪退"。
            固定在一个线程里做全部推理，上下文就稳定了。
        """
        self._worker = threading.Thread(
            target=self._answer_loop, daemon=True, name="LLMWorker"
        )
        self._worker.start()

    def _warmup_llm(self) -> None:
        """
        在推理线程内完成 LLM 加载。

        目的不是"提速"，而是"定线程"：llama.cpp 用 GPU 时，CUDA 上下文
        绑定在加载它的线程上。模型若在 Qt 主线程加载、却在 LLMWorker
        里推理，就是跨线程使用 CUDA 上下文（随机 SIGSEGV / 闪退）。
        这里让加载也发生在 LLMWorker，二者同线程，上下文稳定。
        """
        llm = getattr(self.rag, "text_llm", None) if self.rag else None
        if llm is None or getattr(llm, "is_loaded", True):
            return
        try:
            self.bridge.status.emit("模型加载中（首次约 5~15 秒）...")
            self.bridge.log.emit("（正在加载文本大模型，请稍候）")
            llm.warmup()
            self.bridge.status.emit("就绪")
            self.bridge.log.emit("（模型已就绪，可以开始提问）")
        except Exception as e:  # noqa: BLE001
            self.bridge.error.emit(f"模型加载失败：{e}")

    def _answer_loop(self) -> None:
        """常驻推理线程主循环：串行处理队列里的提问。"""
        self._warmup_llm()          # 先在本线程把模型载好，再处理提问
        while True:
            query = self._task_queue.get()
            if query is None:          # 退出信号
                break
            try:
                mode = self.router.route(query) if self.router else "text"
                self.bridge.log.emit(f"（模式：{mode}）")
                if mode == "vision":
                    self._answer_vision(query)
                else:
                    self._answer_text(query)
            except Exception as e:  # noqa: BLE001
                self.bridge.error.emit(f"{type(e).__name__}: {e}")

    def _answer_worker(self, query: str, mode: str) -> None:
        """在独立线程里跑 LLM / VL，避免阻塞 UI（兼容旧调用）。"""
        try:
            if mode == "vision":
                self._answer_vision(query)
            else:
                self._answer_text(query)
        except Exception as e:
            self.bridge.error.emit(f"{type(e).__name__}: {e}")

    def _answer_text(self, query: str) -> None:
        # 注意：本函数运行在子线程，绝不能直接调 append_log 操作 QTextEdit，
        # 必须走信号（bridge.log）——跨线程直接改 UI 是 Qt 崩溃的头号原因。
        self.bridge.status.emit("思考中...")
        self.bridge.log.emit("助手：")

        try:
            if self.rag is not None:
                for chunk in self.rag.answer(query, stream=True):
                    self.bridge.llm_chunk.emit(chunk)
                    if self.tts_player is not None:
                        # 边生成边分句合成：文字流式上屏，语音同步跟读
                        self.tts_player.feed(chunk)
                if self.tts_player is not None:
                    self.tts_player.finish()    # 不足一句的剩余文本也播报
            else:
                self.bridge.log.emit("（未接入知识库/LLM）")
        except Exception as e:
            self.bridge.error.emit(f"生成失败：{e}")
        finally:
            self.bridge.llm_finished.emit("")
            self.bridge.status.emit("就绪")

    def _answer_vision(self, query: str) -> None:
        """VL 懒加载 + 取最近 2 帧推理。"""
        from config import PATHS

        if self.vl_model is None:
            if self.vl_loading:
                self.bridge.status.emit("VL 模型加载中，请稍候")
                return
            # 资源守卫（加载前预检，避免加载到一半 OOM 崩掉）：
            #   首选路径是 4bit 量化进显存（约需 3GB 空闲显存，见 vl_model.py）；
            #   仅当 GPU 不可用时才检查 CPU 路径所需内存（bfloat16 约 8GB）。
            try:
                import torch as _torch

                if _torch.cuda.is_available():
                    free_b, _total = _torch.cuda.mem_get_info()
                    free_gpu_gb = free_b / (1024**3)
                    if free_gpu_gb < 3.0:
                        self.bridge.error.emit(
                            f"可用显存仅 {free_gpu_gb:.1f}GB，加载视觉模型需要约 3GB，"
                            f"已取消（请关闭其它占用显存的程序后重试）"
                        )
                        return
                else:
                    import psutil

                    avail_gb = psutil.virtual_memory().available / (1024**3)
                    if avail_gb < 8:
                        self.bridge.error.emit(
                            f"本机无可用 GPU，走 CPU 加载视觉模型需要约 8GB 内存，"
                            f"当前可用仅 {avail_gb:.1f}GB，已取消"
                            f"（请先关闭其它占用内存的程序）"
                        )
                        return
            except Exception:
                pass
            self.vl_loading = True
            self.bridge.status.emit("首次使用，正在加载视觉模型（约 10~30 秒）...")
            self.bridge.log.emit("[VL] 首次调用，懒加载模型中...")
            try:
                from src.vl_model import VLModel
                self.vl_model = VLModel()
            except Exception as e:
                self.vl_loading = False
                self.bridge.error.emit(f"VL 加载失败：{e}")
                return
            self.vl_loading = False
            self.bridge.log.emit("[VL] 模型就绪")

        # 保存最近 2 帧为临时图片
        frames_dir = PATHS["temp_files"] / "vl_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for i in range(2):
            p = frames_dir / f"frame_{i}.jpg"
            if self.current_frame is not None:
                cv2.imwrite(str(p), self.current_frame)
                paths.append(str(p))
            if i == 0:
                time.sleep(0.15)        # 让两帧有时间间隔

        if not paths:
            self.bridge.error.emit("没有可用画面")
            return

        self.bridge.status.emit("正在理解画面...")
        self.bridge.log.emit("助手：")     # 子线程中，必须走信号
        try:
            answer = self.vl_model.describe_frames(paths, query)
            self.bridge.llm_chunk.emit(answer)
            if self.tts_player is not None:
                self.tts_player.feed(answer)
                self.tts_player.finish()
            self.bridge.llm_finished.emit(answer)
        except Exception as e:
            self.bridge.error.emit(f"VL 推理失败：{e}")
        self.bridge.status.emit("就绪")

    # ---------------- 按钮 ----------------
    def _sync_listen_button(self) -> None:
        """让「聆听」按钮文案与音频线程真实状态保持一致。"""
        if self.audio_thread is None:
            self.btn_listen.setText("开始聆听")
            self.btn_listen.setEnabled(False)
            return
        listening = not self.audio_thread.is_paused
        self.btn_listen.setText("暂停聆听" if listening else "开始聆听")

    def _on_toggle_listen(self) -> None:
        if self.audio_thread is None:
            self.append_log("未接入音频线程")
            return
        if self.audio_thread.is_paused:
            self.audio_thread.resume()
            self.append_log("已开始聆听")
        else:
            self.audio_thread.pause()
            self.append_log("已暂停聆听")
        self._sync_listen_button()

    def _on_vision(self) -> None:
        self._process_query("请描述画面中有什么")

    def _on_import_doc(self) -> None:
        if self.rag is None:
            self.append_log("未接入知识库")
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "选择文档", "", "文档 (*.pdf *.txt *.md *.docx)"
        )
        if not path:
            return
        try:
            n = self.rag.import_document(path)
            self.append_log(f"已导入 {Path(path).name}：{n} 个文本块")
            # 持久化：复制到知识库目录，重启后 main.py 会自动重新加载，
            # 否则导入的文档只存在于内存，一次重启就丢
            try:
                dest_dir = PATHS["data"] / "knowledge_base" / "导入文档"
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest_dir / Path(path).name)
            except Exception:
                pass    # 持久化失败不影响本次会话使用
        except Exception as e:
            self.bridge.error.emit(f"导入失败：{e}")

    def _on_stop(self) -> None:
        if self.tts_player:
            self.tts_player.interrupt()     # 打断播报但保留播放线程，后续还能继续说话
        self.append_log("已停止")

    # ============================================================
    # 退出清理
    # ============================================================
    def closeEvent(self, event) -> None:
        """关闭窗口时按序释放所有资源。"""
        self.append_log("正在退出，释放资源...")

        try:
            self.frame_timer.stop()
        except Exception:
            pass

        if self.audio_thread is not None:
            self.audio_thread.stop(timeout=3)
        if self.tts_player is not None:
            self.tts_player.stop(timeout=3)
        if self.video_capture is not None:
            self.video_capture.stop()
        if self.detector is not None:
            self.detector.close()

        cv2.destroyAllWindows()
        event.accept()
