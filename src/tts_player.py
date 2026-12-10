"""
src/tts_player.py —— 流式 TTS 播放器

职责：
    接收 LLM 流式产出的文本，按标点分句，边生成边合成边播放。

为什么需要流式：
    长回答（比如 200 字）如果等全部生成完再合成，
    用户要干等 10 秒以上才听到第一句话。
    流式方案：每生成完整一句就入队，播放线程立刻合成播放，
    首句延迟降到 1~2 秒。

流程::

    LLM 流式生成 → 缓冲区累积
        → 出现句末标点 → 切出完整句 → 入队
        → 播放线程：取句 → 合成 MP3 → 播放 → 删临时文件

三个必须处理的细节：
    1. 播放前检查 mixer 是否忙，否则两句话会重叠播放
    2. 支持中途 stop() 打断（用户说新话时立刻停掉旧的）
    3. 播放完删除临时 MP3，否则磁盘会被慢慢堆满
"""
from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Optional


class StreamingTTSPlayer:
    """
    分句流式 TTS 播放器。

    用法::

        player = StreamingTTSPlayer(tts)
        player.start()

        for chunk in llm.stream_generate(q):   # 在独立线程遍历
            player.feed(chunk)                 # 喂入文本片段
        player.finish()                        # 剩余不足一句的也播出来

        player.stop()                          # 中途打断
    """

    def __init__(self, tts_engine, max_queue: int = 50) -> None:
        self.tts = tts_engine
        self.sentence_queue: "queue.Queue[str]" = queue.Queue(maxsize=max_queue)
        self._stop_event = threading.Event()
        self._player_thread: Optional[threading.Thread] = None

        # 播报状态回调（用于暂停/恢复麦克风收音，防止扬声器自拾音）
        self.on_playback_start = None
        self.on_playback_end = None

        # 把 pygame 调用投递到主线程执行的通道（Qt 信号注入），
        # 以及 SDL 定时器安全化：播放线程里绝不创建 pygame.time.Clock
        self._invoker = None

        self._buffer = ""        # 尚未成句的文本
        self._lock = threading.Lock()
        self.stats = {"sentences": 0, "played": 0, "failed": 0}

    # ------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------
    def start(self) -> "StreamingTTSPlayer":
        """启动播放线程。"""
        if self._player_thread and self._player_thread.is_alive():
            return self
        self._stop_event.clear()
        self._player_thread = threading.Thread(
            target=self._play_loop, daemon=True, name="TTSPlayer"
        )
        self._player_thread.start()
        return self

    def stop(self, timeout: float = 3.0) -> None:
        """停止播放、清空队列、结束线程。"""
        self._stop_event.set()
        self._drain_queue()
        if self._player_thread and self._player_thread.is_alive():
            self._player_thread.join(timeout=timeout)
        self.tts.stop()
        with self._lock:
            self._buffer = ""

    # ------------------------------------------------------------
    # 文本输入
    # ------------------------------------------------------------
    def feed(self, text_chunk: str) -> None:
        """
        喂入一段流式文本，凑够一句就入队。
        """
        if not text_chunk:
            return

        with self._lock:
            self._buffer += text_chunk

        # 只要缓冲区里出现了完整句子，就切出来
        while True:
            with self._lock:
                sentences = self.tts.split_sentences(self._buffer)
                if len(sentences) < 2:
                    break
                # 除最后一段（可能未写完）外，其余都是完整句
                complete = sentences[:-1]
                self._buffer = sentences[-1]

            for s in complete:
                self.enqueue(s)

    def finish(self) -> None:
        """生成结束时调用：把缓冲区剩余的半句也播出来。"""
        with self._lock:
            rest = self._buffer.strip()
            self._buffer = ""
        if rest:
            self.enqueue(rest)

    def set_invoker(self, fn) -> None:
        """
        注入"主线程执行器"。

        Args:
            fn: 接受一个无参可调用对象的函数，负责让它在主线程执行
                （Qt 里就是一个 pyqtSignal(object).emit）。

        pygame/SDL 的 mixer 操作应尽量在主线程执行；子线程里调用 SDL 定时器
        相关接口（如 pygame.time.Clock）会导致无堆栈崩溃。
        """
        self._invoker = fn

    def _call(self, func, *args) -> None:
        """优先走主线程执行器，没注入就直接调用。"""
        if self._invoker is None:
            func(*args)
            return
        try:
            self._invoker(lambda: func(*args))
        except Exception as e:  # noqa: BLE001
            print(f"[TTSPlayer] 主线程投递失败，直接执行：{type(e).__name__}: {e}")
            func(*args)

    def interrupt(self) -> None:
        """
        打断当前播报并清空队列，但**保留播放线程**。

        与 stop() 的区别：
            stop()  会结束播放线程（用于程序退出），线程死后 feed 进来的
                    句子永远没人播；
            interrupt() 只停掉当前声音 + 清空队列，用户说新话时立即打断
                    旧播报，且系统还能继续响应后续问题。
        """
        self._drain_queue()
        with self._lock:
            self._buffer = ""
        self.tts.stop()      # 让 play(wait=True) 立即返回

    def enqueue(self, sentence: str) -> None:
        """把一句文本放入播放队列。"""
        s = (sentence or "").strip()
        if not s:
            return
        try:
            self.sentence_queue.put_nowait(s)
            self.stats["sentences"] += 1
        except queue.Full:
            print("[TTSPlayer] 队列已满，丢弃句子")

    # ------------------------------------------------------------
    # 播放线程
    # ------------------------------------------------------------
    def _play_loop(self) -> None:
        """播放线程主循环：取句 → 合成 → 播放 → 清理。"""
        was_playing = False
        while not self._stop_event.is_set():
            try:
                sentence = self.sentence_queue.get(timeout=0.3)
            except queue.Empty:
                # 一轮播报结束：队列空且混音器空闲 → 回调恢复收音
                if was_playing and not self._is_playing():
                    was_playing = False
                    self._safe_callback(self.on_playback_end)
                continue

            if self._stop_event.is_set():
                break

            if not was_playing:
                was_playing = True
                self._safe_callback(self.on_playback_start)

            try:
                # 等上一段播完
                self._wait_until_idle()
                mp3 = self.tts.synthesize_sync(sentence)
                if mp3 and mp3.exists():
                    # 播放动作递交主线程（SDL 调用），非阻塞返回
                    self._call(self.tts.play_async, mp3)
                    time.sleep(0.15)            # 给 mixer 起播的时间
                    self._wait_until_idle(timeout=60)   # sleep 轮询等到播完
                    self.stats["played"] += 1
                    # 播完即删，避免临时文件堆积
                    try:
                        mp3.unlink()
                    except OSError:
                        pass
                else:
                    self.stats["failed"] += 1
            except Exception as e:
                self.stats["failed"] += 1
                print(f"[TTSPlayer] 播放失败：{type(e).__name__}: {e}")

    @staticmethod
    def _safe_callback(cb) -> None:
        """执行回调，异常不穿透到播放线程。"""
        if cb is None:
            return
        try:
            cb()
        except Exception as e:  # noqa: BLE001
            print(f"[TTSPlayer] 回调异常：{type(e).__name__}: {e}")

    def _wait_until_idle(self, timeout: float = 10.0) -> None:
        """
        等待上一个音频播完，防止两句话重叠。

        只做只读查询 + time.sleep 轮询：
        绝不使用 pygame.time.Clock()——它会在子线程创建 SDL 定时器，
        是"播报后闪退"的高危操作。
        """
        try:
            import pygame

            t0 = time.time()
            while pygame.mixer.music.get_busy():
                if self._stop_event.is_set() or time.time() - t0 > timeout:
                    break
                time.sleep(0.05)
        except Exception:
            pass

    def _drain_queue(self) -> None:
        """清空队列。"""
        while True:
            try:
                self.sentence_queue.get_nowait()
            except queue.Empty:
                break

    # ------------------------------------------------------------
    def wait_until_done(self, timeout: float = 60.0) -> None:
        """等到所有句子播完（用于测试脚本）。"""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.sentence_queue.empty() and not self._is_playing():
                break
            time.sleep(0.2)

    @staticmethod
    def _is_playing() -> bool:
        try:
            import pygame
            return pygame.mixer.music.get_busy()
        except Exception:
            return False

    def get_stats(self) -> dict:
        return {**self.stats, "queue": self.sentence_queue.qsize()}

    def __repr__(self) -> str:
        return f"StreamingTTSPlayer(sentences={self.stats['sentences']}, playing={self._is_playing()})"
