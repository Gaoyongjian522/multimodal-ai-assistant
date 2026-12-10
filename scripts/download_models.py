"""
scripts/download_models.py —— 预训练模型下载脚本

从 ModelScope 下载四个核心模型到 models/ 目录：

    1. asr       : iic/SenseVoiceSmall                        (~0.9 GB)  FunASR 加载
    2. llm       : bullerwins/Qwen3-4B-Instruct-2507-GGUF     (~2.5 GB)  llama.cpp 加载（GGUF）
    3. vision    : Qwen/Qwen2.5-VL-3B-Instruct                (~7.2 GB)  transformers 加载
    4. embedding : BAAI/bge-small-zh-v1.5                     (~0.09 GB) sentence-transformers 加载

用法::

    python scripts/download_models.py                 # 下载全部
    python scripts/download_models.py --only llm      # 只下载指定模型
    python scripts/download_models.py --only asr embedding
    python scripts/download_models.py --skip vision   # 跳过指定模型
    python scripts/download_models.py --dry-run       # 只看将要下载什么

设计要点：
    · 逐个下载 + 单独计时，中断后重跑会自动跳过已完成部分（ModelScope 支持断点续传）
    · 下载完成后做「完整性校验」：检查关键文件是否存在、大小是否非空
    · embedding 模型下载后自动清理 onnx/ openvino/ *.ot *.h5 等冗余格式，可省约 840 MB
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# 保证能从项目根目录直接运行本脚本
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_IDS, MODEL_PATHS, PATHS  # noqa: E402


# 每个模型下载后必须存在的关键文件（用于完整性校验）
_REQUIRED_FILES: dict[str, list[str]] = {
    "asr": ["config.yaml", "configuration.json"],
    "llm": [],  # 单文件，路径本身就是文件
    "vision": ["config.json", "tokenizer.json"],
    "embedding": ["config.json", "modules.json"],
}

# embedding 模型可安全删除的冗余格式（保留 pytorch_model.bin 即可）
_EMBEDDING_JUNK_DIRS = ["onnx", "openvino", "tf", "rust"]
_EMBEDDING_JUNK_SUFFIXES = [".ot", ".h5", ".msgpack", ".pb"]


def human_size(num_bytes: float) -> str:
    """字节数转人类可读字符串。"""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} PB"


def dir_size(path: Path) -> int:
    """递归统计目录/文件大小。"""
    if path.is_file():
        return path.stat().st_size
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def download_one(key: str, force: bool = False) -> dict:
    """
    下载单个模型。

    Returns:
        dict: {key, ok, size, seconds, path, message}
    """
    from modelscope import snapshot_download

    model_id = MODEL_IDS[key]
    local_dir = MODEL_PATHS[key]

    result = {
        "key": key,
        "ok": False,
        "size": 0,
        "seconds": 0.0,
        "path": str(local_dir),
        "message": "",
    }

    print(f"\n{'=' * 70}")
    print(f"[{key}] 开始下载")
    print(f"  仓库   : {model_id}")
    print(f"  目标   : {local_dir}")
    print(f"{'=' * 70}")

    # LLM 是单文件，另外走 allow_patterns 分支
    is_single_file = key == "llm"

    if not force:
        # 已存在且通过校验则跳过
        if _check_complete(key, local_dir):
            size = dir_size(local_dir)
            print(f"  [SKIP] 已存在且完整（{human_size(size)}），跳过下载")
            result.update(ok=True, size=size, message="已存在，跳过")
            return result

    t0 = time.time()
    try:
        local_dir.parent.mkdir(parents=True, exist_ok=True)
        if is_single_file:
            # 只下载指定 gguf 文件，避免把十几个量化版本全拉下来
            from config import LLM_GGUF_FILENAME
            snapshot_download(
                model_id,
                local_dir=str(local_dir.parent),
                allow_patterns=[LLM_GGUF_FILENAME],
                max_workers=4,
            )
        else:
            snapshot_download(model_id, local_dir=str(local_dir), max_workers=4)
    except Exception as e:  # noqa: BLE001
        result["message"] = f"下载失败: {type(e).__name__}: {e}"
        print(f"  [FAIL] {result['message']}")
        return result

    elapsed = time.time() - t0
    size = dir_size(local_dir) if local_dir.exists() else 0
    ok = _check_complete(key, local_dir)

    result.update(ok=ok, size=size, seconds=elapsed)
    result["message"] = "完成" if ok else "下载结束但完整性校验未通过"

    print(
        f"  [{'OK' if ok else 'WARN'}] 用时 {elapsed:.1f} s"
        f"（{elapsed / 60:.1f} min），大小 {human_size(size)}"
    )

    # embedding 模型瘦身
    if key == "embedding" and ok:
        _slim_embedding_model(local_dir)

    return result


def _check_complete(key: str, local_dir: Path) -> bool:
    """校验模型是否下载完整。"""
    if key == "llm":
        return local_dir.is_file() and local_dir.stat().st_size > 100 * 1024 * 1024

    if not local_dir.is_dir():
        return False

    # 目录非空 + 关键文件存在（关键文件缺失时只警告，不算失败，
    # 因为不同版本模型的配置文件名可能略有差异）
    has_any_file = any(local_dir.rglob("*"))
    if not has_any_file:
        return False

    for rel in _REQUIRED_FILES.get(key, []):
        if not (local_dir / rel).exists():
            print(f"  [WARN] 缺少关键文件: {rel}")
            # 只要目录里有实质权重文件就认为可用
            weight_files = list(local_dir.rglob("*.bin")) + list(
                local_dir.rglob("*.safetensors")
            )
            if not weight_files:
                return False
    return True


def _slim_embedding_model(local_dir: Path) -> None:
    """删除 embedding 模型的冗余格式，节省约 840 MB。"""
    freed = 0
    for junk_dir in _EMBEDDING_JUNK_DIRS:
        d = local_dir / junk_dir
        if d.is_dir():
            freed += dir_size(d)
            import shutil

            shutil.rmtree(d, ignore_errors=True)
            print(f"  [SLIM] 删除目录 {d.name}")

    for f in local_dir.rglob("*"):
        if f.is_file() and f.suffix in _EMBEDDING_JUNK_SUFFIXES:
            freed += f.stat().st_size
            try:
                f.unlink()
            except OSError:
                pass

    if freed:
        print(f"  [SLIM] 共释放 {human_size(freed)} 空间")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="下载多模态 AI 助手所需的四个预训练模型"
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(MODEL_IDS.keys()),
        help="只下载指定的模型（可多选）",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        choices=sorted(MODEL_IDS.keys()),
        help="跳过指定的模型（可多选）",
    )
    parser.add_argument("--force", action="store_true", help="忽略已存在，强制重新下载")
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不实际下载")
    args = parser.parse_args()

    targets = list(MODEL_IDS.keys())
    if args.only:
        targets = [t for t in targets if t in args.only]
    if args.skip:
        targets = [t for t in targets if t not in args.skip]

    print("=" * 70)
    print("模型下载计划")
    print("=" * 70)
    for t in targets:
        print(f"  {t:<10} {MODEL_IDS[t]:<45} -> {MODEL_PATHS[t]}")
    print(f"\n预计总下载量: 约 10.5 GB，请确保磁盘剩余空间 >= 15 GB")

    if args.dry_run:
        print("\n[dry-run] 未实际下载。")
        return 0

    # 磁盘空间预检
    try:
        import shutil

        free = shutil.disk_usage(str(PATHS["models"])).free
        print(f"目标磁盘剩余空间: {human_size(free)}")
        if free < 12 * 1024**3:
            print("[WARN] 磁盘剩余空间可能不足 12 GB，下载可能失败！")
    except Exception:
        pass

    results = []
    total_t0 = time.time()
    for key in targets:
        results.append(download_one(key, force=args.force))

    total_elapsed = time.time() - total_t0

    # 汇总报告
    print("\n" + "=" * 70)
    print("下载结果汇总")
    print("=" * 70)
    print(f"{'模型':<12}{'状态':<8}{'大小':>12}{'用时':>10}   路径")
    print("-" * 70)
    for r in results:
        status = "OK" if r["ok"] else "FAIL"
        print(
            f"{r['key']:<12}{status:<8}{human_size(r['size']):>12}"
            f"{r['seconds']:>9.0f}s   {r['path']}"
        )
    print("-" * 70)
    total_size = sum(r["size"] for r in results)
    print(f"合计: {human_size(total_size)}，总耗时 {total_elapsed / 60:.1f} min")

    failed = [r["key"] for r in results if not r["ok"]]
    if failed:
        print(f"\n以下模型未成功下载: {failed}")
        print("可重新运行本脚本继续下载（已完成的会自动跳过）。")
        return 1

    print("\n全部模型下载完成！接下来可运行：python scripts/00_check_env.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
