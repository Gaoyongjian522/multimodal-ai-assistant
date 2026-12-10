"""
menu.py —— 启动菜单（替代 bat，彻底避开 cmd 中文编码问题）

用法：双击 启动助手.bat 或 launch.bat（两者均在项目目录启动菜单）
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"

MENU = """
============================================================
   多模态 AI 助手 - 启动菜单
============================================================

 [系统]
   1  启动完整系统（图形界面，推荐）
   2  命令行对话模式

 [阶段01 环境]
   3  环境自检（24 项检查）
   4  测试麦克风录音（录 5 秒）
   5  测试摄像头（采 100 帧存图）

 [阶段02 语音识别]
   6  VAD 断句测试
   7  语音识别 - 离线文件
   8  语音识别 - 实时麦克风（30 秒）

 [阶段03 大模型与知识库]
   9  大模型对话测试
  10  知识库 RAG 测试（基线 vs 增强对比）

 [阶段04 视觉与语音]
  11  视觉理解测试（VL，CPU 较慢）
  12  语音合成测试（TTS）

 [阶段05 手势]
  13  手势与人体检测（摄像头实时 30 秒）

 [阶段06 端到端]
  14  端到端测试（10 个用例）

  0  退出
============================================================
"""

ITEMS = {
    "1":  ([str(ROOT / "main.py")], "图形界面（关闭窗口即退出）"),
    "2":  ([str(ROOT / "main.py"), "--no-gui"], "命令行模式（输入 /quit 退出）"),
    "3":  ([str(SCRIPTS / "00_check_env.py")], "环境自检"),
    "4":  ([str(SCRIPTS / "01_capture_audio.py")], "麦克风录音 5 秒"),
    "5":  ([str(SCRIPTS / "02_capture_video.py")], "摄像头采集 100 帧"),
    "6":  ([str(SCRIPTS / "03_test_asr.py"), "--mode", "vad"], "VAD 断句测试"),
    "7":  ([str(SCRIPTS / "03_test_asr.py"), "--mode", "file"], "语音识别 - 离线文件"),
    "8":  ([str(SCRIPTS / "03_test_asr.py"), "--mode", "live", "--seconds", "30"],
           "实时识别 30 秒，说完停顿 0.6 秒自动断句，Ctrl+C 提前结束"),
    "9":  ([str(SCRIPTS / "04_test_llm.py")], "大模型对话测试"),
    "10": ([str(SCRIPTS / "05_test_kb.py")], "知识库 RAG 测试"),
    "11": ([str(SCRIPTS / "06_test_vl.py"), "--no-camera", "--frames", "1", "2"],
           "视觉理解测试（7GB 模型，CPU 每帧 30~60 秒，请耐心等待）"),
    "12": ([str(SCRIPTS / "07_test_tts.py")], "语音合成测试（需联网）"),
    "13": ([str(SCRIPTS / "08_test_detection.py"), "--seconds", "30"],
           "手势检测 30 秒，Ctrl+C 提前结束"),
    "14": ([str(SCRIPTS / "09_e2e_test.py"), "--quick"], "端到端测试"),
}


def main() -> int:
    while True:
        print(MENU)
        choice = input("请输入编号后回车: ").strip()

        if choice == "0":
            print("再见！")
            return 0
        if choice not in ITEMS:
            input(f"无效编号「{choice}」，按回车返回菜单...")
            continue

        args, tip = ITEMS[choice]
        print(f"\n>>> {tip}\n")

        try:
            # sys.executable 就是当前 conda 环境的 python，无需再激活
            subprocess.run([sys.executable, *args], cwd=str(ROOT))
        except KeyboardInterrupt:
            print("\n（已中断）")
        print()
        input("按回车返回菜单...")
        print()


if __name__ == "__main__":
    sys.exit(main())
