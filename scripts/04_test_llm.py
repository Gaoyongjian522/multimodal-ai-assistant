"""
scripts/04_test_llm.py —— 阶段03 文本大模型测试

测试内容：
    1. GGUF 模型加载（验证路径是文件而非目录）
    2. 一次性生成：自我介绍
    3. 流式生成：逐段打印，测首 token 延迟
    4. 知识问答
    5. 记录每次生成的耗时

用法::

    python scripts/04_test_llm.py
    python scripts/04_test_llm.py --no-stream     # 跳过流式测试
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_PATHS, PATHS, set_seed  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="阶段03 文本 LLM 测试")
    parser.add_argument("--no-stream", action="store_true", help="跳过流式生成测试")
    args = parser.parse_args()

    set_seed(42)

    print("\n" + "#" * 70)
    print("#  阶段03：文本大模型（Qwen3-4B GGUF）测试")
    print("#" * 70)

    from src.text_llm import TextLLM

    # ---------------- 1. 加载 ----------------
    print("\n" + "=" * 70)
    print("测试1：加载 GGUF 模型")
    print("=" * 70)
    print(f"  模型路径: {MODEL_PATHS['llm']}")
    print(f"  是文件  : {MODEL_PATHS['llm'].is_file()}  （必须是 True，目录会报错）")

    t0 = time.time()
    llm = TextLLM()
    load_time = time.time() - t0
    print(f"  [PASS] 加载成功，耗时 {load_time:.1f} s")
    print(f"  {llm}")

    records = []

    # ---------------- 2. 一次性生成 ----------------
    print("\n" + "=" * 70)
    print("测试2：一次性生成 —— 自我介绍")
    print("=" * 70)
    q1 = "请介绍一下你自己，说明你是谁、能做什么。"
    print(f"  问：{q1}")

    t0 = time.time()
    a1 = llm.generate(q1)
    t1 = time.time() - t0
    print(f"  答：{a1}")
    print(f"  耗时：{t1:.1f} s，约 {len(a1)} 字")
    records.append(("自我介绍", q1, a1, t1, "一次性"))

    # ---------------- 3. 流式生成 ----------------
    if not args.no_stream:
        print("\n" + "=" * 70)
        print("测试3：流式生成（逐段输出，测首 token 延迟）")
        print("=" * 70)
        q2 = "用两句话解释什么是检索增强生成（RAG）。"
        print(f"  问：{q2}")
        print("  答：", end="", flush=True)

        t0 = time.time()
        first_token_time = None
        full = ""
        for piece in llm.stream_generate(q2):
            if first_token_time is None:
                first_token_time = time.time() - t0
            full += piece
            print(piece, end="", flush=True)
        t2 = time.time() - t0

        print(f"\n  首段延迟：{first_token_time:.2f} s，总耗时：{t2:.1f} s")
        records.append(("RAG 解释", q2, full, t2, f"流式(首段 {first_token_time:.2f}s)"))

    # ---------------- 4. 知识问答 ----------------
    print("\n" + "=" * 70)
    print("测试4：知识问答")
    print("=" * 70)
    q3 = "什么是推荐系统？举一个生活中的例子。"
    print(f"  问：{q3}")
    t0 = time.time()
    a3 = llm.generate(q3)
    t3 = time.time() - t0
    print(f"  答：{a3}")
    print(f"  耗时：{t3:.1f} s")
    records.append(("知识问答", q3, a3, t3, "一次性"))

    # ---------------- 5. 知识库模式提示词验证 ----------------
    print("\n" + "=" * 70)
    print("测试5：知识库模式（注入参考资料）")
    print("=" * 70)
    kb_ctx = "[1] 来源：员工手册.pdf（第 3 页）\n公司年假为 10 天，入职满一年后可享受。"
    q4 = "公司年假有几天？"
    print(f"  问：{q4}")
    t0 = time.time()
    a4 = llm.generate(q4, kb_context=kb_ctx, kb_mode=True)
    t4 = time.time() - t0
    print(f"  答：{a4}")
    print(f"  耗时：{t4:.1f} s")
    records.append(("知识库问答", q4, a4, t4, "kb_mode"))

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 70)
    print("测试汇总")
    print("=" * 70)
    print(f"{'项目':<14}{'耗时(s)':>10}{'字数':>8}   模式")
    print("-" * 70)
    for name, q, a, t, mode in records:
        print(f"{name:<14}{t:>10.1f}{len(a):>8}   {mode}")
    print("-" * 70)
    print(f"模型加载耗时: {load_time:.1f} s")

    # 保存日志
    out = PATHS["outputs"] / "llm_test_log.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("阶段03 LLM 测试记录\n")
        f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"模型: {MODEL_PATHS['llm'].name}\n")
        f.write("=" * 70 + "\n\n")
        for name, q, a, t, mode in records:
            f.write(f"【{name}】（{mode}，{t:.1f}s）\n")
            f.write(f"问：{q}\n答：{a}\n\n")
        f.write(f"模型加载耗时: {load_time:.1f}s\n")
    print(f"\n日志已保存: {out}")

    print("\n" + "#" * 70)
    print("#  测试完成")
    print("#" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
