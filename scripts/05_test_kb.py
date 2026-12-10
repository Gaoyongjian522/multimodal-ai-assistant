"""
scripts/05_test_kb.py —— 阶段03 知识库 RAG 测试

测试内容：
    1. 自动生成两个测试文档（TXT + PDF），确保任何环境都能跑
    2. 文档解析：分块数量与块长度
    3. 向量嵌入：384 维
    4. FAISS 检索：top-k 命中验证
    5. RAG 对比：有知识库 vs 无知识库 的回答差异

用法::

    python scripts/05_test_kb.py
    python scripts/05_test_kb.py --doc-dir data/knowledge_base
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import PATHS, set_seed  # noqa: E402


# 测试用文档内容（确保离线可测）
SAMPLE_TXT = """多模态AI助手项目说明

第一章 项目背景
本项目目标是构建一个完全本地运行的多模态AI助手。
所谓多模态，是指系统同时具备语音、视觉、文本三种输入输出能力。
所有模型均在本地运行，不调用任何在线API，保证数据隐私。

第二章 技术选型
语音识别采用 SenseVoiceSmall 模型，由 FunASR 框架加载，支持中文、英文、日文、韩文、粤语。
文本对话采用 Qwen3-4B-Instruct-2507 的 GGUF int4 量化版本，由 llama.cpp 加载。
视觉理解采用 Qwen2.5-VL-3B-Instruct 模型，由 transformers 加载，必须使用 bfloat16 精度。
文本嵌入采用 BAAI/bge-small-zh-v1.5 模型，生成 384 维向量，配合 FAISS 做向量检索。

第三章 性能指标
语音识别端到端延迟要求小于 1 秒。
文本大模型首 token 延迟要求小于 3 秒。
视觉理解推理延迟要求小于 10 秒。
手势识别准确率要求大于 80%。
系统常驻内存约 6 到 8 GB，视觉推理峰值内存小于 12 GB。

第四章 常见问题
VAD 频繁误断句时，应将静音阈值从 600 毫秒调至 800 毫秒。
说话开头第一个字被吞掉，是因为没有做前置缓冲，应引入 240 毫秒的前置缓冲。
加载视觉模型时报内存不足，通常是因为使用了 fp32 加 int8 量化，应改用 bfloat16。
"""

SAMPLE_PDF_TEXT = """员工手册（节选）

一、工作时间
公司实行弹性工作制，核心工作时间为上午 10 点至下午 4 点。
员工可在此区间之外自由安排上下班时间，每日工作满 8 小时即可。

二、年假规定
入职满一年的员工每年享有 10 天带薪年假。
入职满三年的员工每年享有 15 天带薪年假。
年假需提前 3 个工作日提交申请，经部门主管审批后生效。
未使用的年假可结转至次年 3 月 31 日，逾期作废。

三、报销政策
差旅费用需在行程结束后 15 个工作日内提交报销申请。
单笔超过 500 元的支出需提供发票原件。
报销款项通常在审批通过后 5 个工作日内到账。

四、设备申请
新员工入职时可申请一台笔记本电脑和一台显示器。
设备使用满三年后可申请更换。
设备遗失或损坏需按折旧价赔偿。
"""


def make_test_docs(kb_dir: Path) -> list[Path]:
    """生成测试文档（TXT 直接写，PDF 用 PyMuPDF 生成）。"""
    kb_dir.mkdir(parents=True, exist_ok=True)
    created = []

    # TXT
    txt = kb_dir / "项目说明.txt"
    txt.write_text(SAMPLE_TXT, encoding="utf-8")
    created.append(txt)

    # PDF（用 PyMuPDF 生成，顺便验证 PDF 解析链路）
    pdf = kb_dir / "员工手册.pdf"
    try:
        import fitz

        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), SAMPLE_PDF_TEXT, fontsize=11, fontname="china-s")
        doc.save(str(pdf))
        doc.close()
        created.append(pdf)
    except Exception as e:
        print(f"  [WARN] PDF 生成失败（{e}），改用 TXT 代替")
        pdf2 = kb_dir / "员工手册.txt"
        pdf2.write_text(SAMPLE_PDF_TEXT, encoding="utf-8")
        created.append(pdf2)

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="阶段03 知识库 RAG 测试")
    parser.add_argument("--doc-dir", default=str(PATHS["data"] / "knowledge_base"))
    parser.add_argument("--no-llm", action="store_true", help="只测检索，不加载 LLM")
    args = parser.parse_args()

    set_seed(42)

    print("\n" + "#" * 70)
    print("#  阶段03：知识库 RAG 测试")
    print("#" * 70)

    kb_dir = Path(args.doc_dir)

    # ---------------- 1. 准备文档 ----------------
    print("\n" + "=" * 70)
    print("步骤1：准备测试文档")
    print("=" * 70)
    existing = [p for p in kb_dir.glob("*") if p.suffix.lower() in (".pdf", ".txt", ".md")]
    if existing:
        docs = existing
        print(f"  使用已有文档 {len(docs)} 个：")
    else:
        docs = make_test_docs(kb_dir)
        print(f"  自动生成测试文档 {len(docs)} 个：")
    for d in docs:
        print(f"    - {d.name}  ({d.stat().st_size / 1024:.1f} KB)")

    # ---------------- 2. 解析与向量化 ----------------
    print("\n" + "=" * 70)
    print("步骤2：文档解析 + 向量嵌入")
    print("=" * 70)

    from src.knowledge_base import DocumentParser, VectorStore

    parser_ = DocumentParser()
    store = VectorStore()
    print(f"  {store}")

    all_chunks = []
    for d in docs:
        t0 = time.time()
        chunks = parser_.parse(d)
        all_chunks.extend(chunks)
        print(f"  {d.name}: {len(chunks)} 块，耗时 {time.time() - t0:.2f}s，"
              f"平均 {sum(len(c['text']) for c in chunks) // max(len(chunks), 1)} 字/块")

    t0 = time.time()
    n = store.add_documents(all_chunks)
    print(f"  向量化入库：{n} 块，耗时 {time.time() - t0:.2f}s，向量维度 {store.dim}")

    # ---------------- 3. 检索测试 ----------------
    print("\n" + "=" * 70)
    print("步骤3：FAISS 检索测试")
    print("=" * 70)

    queries = [
        "年假有几天？",
        "视觉模型应该用什么精度加载？",
        "报销需要多久到账？",
        "VAD 误断句怎么办？",
    ]

    for q in queries:
        t0 = time.time()
        hits = store.search(q, k=2)
        dt = (time.time() - t0) * 1000
        print(f"\n  问：{q}")
        if hits:
            for h in hits:
                print(f"    [{h['score']:.3f}] {h['source']} p{h['page']}：{h['text'][:50]}...")
        else:
            print("    （无命中）")
        print(f"    检索耗时 {dt:.1f} ms")

    # ---------------- 4. RAG 对比 ----------------
    if args.no_llm:
        print("\n[跳过] 未加载 LLM，跳过 RAG 对比。")
        return 0

    print("\n" + "=" * 70)
    print("步骤4：RAG 增强 vs 基线对比")
    print("=" * 70)
    print("  加载文本大模型（约 10~30 秒）...")

    from src.rag import RAGPipeline
    from src.text_llm import TextLLM

    llm = TextLLM()
    rag = RAGPipeline(store, llm)
    for d in docs:
        rag.imported_files.append(d.name)   # 已在 store 中，只登记文件名

    test_q = "公司年假有几天？报销多久到账？"

    print(f"\n  问题：{test_q}\n")

    print("  【基线：不查知识库，纯 LLM】")
    t0 = time.time()
    base = llm.generate(test_q)
    print(f"  {base}")
    print(f"  （耗时 {time.time() - t0:.1f}s）\n")

    print("  【RAG：注入知识库上下文】")
    t0 = time.time()
    context, hits = rag.build_context(test_q, k=3)
    print(f"  命中 {len(hits)} 条参考资料：")
    for h in hits:
        print(f"    - {h['source']} p{h['page']}（score {h['score']:.3f}）")
    answer = rag.answer(test_q)
    print(f"\n  {answer}")
    print(f"  （耗时 {time.time() - t0:.1f}s）")

    # ---------------- 保存日志 ----------------
    out = PATHS["outputs"] / "kb_test_log.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        f.write("阶段03 知识库 RAG 测试记录\n")
        f.write(f"时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"文档数: {len(docs)}，文本块: {store.size}，维度: {store.dim}\n\n")
        f.write(f"问题: {test_q}\n\n")
        f.write(f"【基线回答】\n{base}\n\n")
        f.write(f"【RAG 回答】\n{answer}\n\n")
        f.write("【检索命中】\n")
        for h in hits:
            f.write(f"  - {h['source']} p{h['page']} score={h['score']}\n    {h['text'][:200]}\n")
    print(f"\n日志已保存: {out}")

    print("\n" + "#" * 70)
    print("#  测试完成")
    print("#" * 70 + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
