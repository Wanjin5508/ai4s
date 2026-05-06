#!/bin/bash
# ============================================================
# SAISfold 路线A：Protenix 推理一键脚本
# 用法：bash run_protenix_inference.sh
# 环境：Linux + NVIDIA GPU (>=16GB显存) + CUDA
# 已验证：Protenix 0.5.5 + RTX 4090 D (24GB)
# ============================================================

set -e

# ===================== 配置区 =====================
# 模型名称（必须用 v0.5.0 后缀！v1.0.0 会报 not supported）
MODEL_NAME="protenix_base_default_v0.5.0"
# 赛题JSON所在目录（相对于脚本位置）
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
JSON_DIR="${SCRIPT_DIR}/赛题"
# 输出目录
OUTPUT_BASE="${SCRIPT_DIR}/protenix_outputs"
# 是否使用MSA（必须关闭，MSA服务器不可达）
USE_MSA=false
# 采样数（赛题2较大，建议1；其余可用默认5）
# 留空则使用Protenix默认值(5)
SAMPLE_NUM=""
# ===================== 配置区结束 =====================

echo "============================================"
echo " SAISfold 路线A - Protenix 推理一键脚本"
echo " 模型: ${MODEL_NAME}"
echo " MSA: ${USE_MSA}"
echo "============================================"

# ---------- Step 1: 环境检查与准备 ----------
echo ""
echo "[Step 1/5] 环境检查..."

# 检查GPU
if command -v nvidia-smi &> /dev/null; then
    GPU_INFO=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "unknown")
    echo "  GPU: ${GPU_INFO}"
else
    echo "  ❌ 未检测到 nvidia-smi，必须有 NVIDIA GPU 才能运行！"
    exit 1
fi

# 检查Python
if ! command -v python &> /dev/null; then
    echo "  ❌ 未找到 python，请先安装 Python 3.10+"
    exit 1
fi
PY_VER=$(python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "  Python: ${PY_VER}"

# ---------- Step 2: 安装 Protenix ----------
echo ""
echo "[Step 2/5] 安装 Protenix..."

if python -c "import protenix" 2>/dev/null; then
    PROT_VER=$(python -c "import importlib.metadata; print(importlib.metadata.version('protenix'))" 2>/dev/null || echo "unknown")
    echo "  Protenix 已安装: v${PROT_VER}"
else
    echo "  pip install protenix (首次安装需要几分钟)..."
    pip install protenix
fi

# 卸载 deepspeed（否则 CLI 启动报 ImportError）
if python -c "import deepspeed" 2>/dev/null; then
    echo "  检测到 deepspeed，卸载中（推理不需要，会导致 ImportError）..."
    pip uninstall deepspeed -y
else
    echo "  deepspeed 未安装，无需处理"
fi

# 验证 CLI 可用并自动检测命令格式（不同版本差异很大）
if ! protenix --help &> /dev/null; then
    echo "  ❌ protenix CLI 启动失败！请检查上方错误信息"
    exit 1
fi

# 自动检测 CLI 命令格式
# 新版(如0.5.5)：protenix predict --input --out_dir --model_name --use_msa
# 旧版(如0.3.x)：protenix pred -i -o -n
if protenix predict --help &> /dev/null 2>&1; then
    CLI_CMD="predict"
    FLAG_INPUT="--input"
    FLAG_OUTDIR="--out_dir"
    FLAG_MODEL="--model_name"
    FLAG_MSA="--use_msa"
    FLAG_SAMPLE="--sample"
    echo "  CLI 格式: 新版 (protenix predict --input ...)"
else
    CLI_CMD="pred"
    FLAG_INPUT="-i"
    FLAG_OUTDIR="-o"
    FLAG_MODEL="-n"
    FLAG_MSA=""
    FLAG_SAMPLE="-s"
    echo "  CLI 格式: 旧版 (protenix pred -i ...)"
fi
echo "  protenix CLI 验证通过 ✓"

# ---------- Step 3: 检查赛题文件 ----------
echo ""
echo "[Step 3/5] 检查赛题文件..."

if [ ! -d "${JSON_DIR}" ]; then
    echo "  ❌ 赛题目录不存在: ${JSON_DIR}"
    exit 1
fi

JSON_COUNT=$(ls "${JSON_DIR}"/*.json 2>/dev/null | wc -l)
if [ "${JSON_COUNT}" -eq 0 ]; then
    echo "  ❌ 赛题目录中未找到 .json 文件: ${JSON_DIR}"
    exit 1
fi
echo "  找到 ${JSON_COUNT} 个赛题文件:"
for f in "${JSON_DIR}"/*.json; do
    echo "    - $(basename "$f")"
done

# ---------- Step 4: 逐个运行推理（串行，避免OOM） ----------
echo ""
echo "[Step 4/5] 运行 Protenix 推理（串行执行）..."
mkdir -p "${OUTPUT_BASE}"

SUCCESS_COUNT=0
FAIL_COUNT=0

for json_file in "${JSON_DIR}"/*.json; do
    [ ! -f "$json_file" ] && continue

    basename_noext=$(basename "$json_file" .json)
    OUT_DIR="${OUTPUT_BASE}/${basename_noext}"

    echo ""
    echo "  ──────────────────────────────────"
    echo "  推理: ${basename_noext}.json"
    echo "  输出: ${OUT_DIR}"
    echo "  ──────────────────────────────────"

    # 构建推理命令（自动适配新旧版本CLI）
    CMD="protenix ${CLI_CMD} ${FLAG_INPUT} ${json_file} ${FLAG_OUTDIR} ${OUT_DIR} ${FLAG_MODEL} ${MODEL_NAME}"
    # MSA 标志（旧版无此参数）
    if [ -n "${FLAG_MSA}" ]; then
        CMD="${CMD} ${FLAG_MSA} ${USE_MSA}"
    fi
    # 如果指定了采样数则加上
    if [ -n "${SAMPLE_NUM}" ]; then
        CMD="${CMD} ${FLAG_SAMPLE} ${SAMPLE_NUM}"
    fi

    echo "  命令: ${CMD}"

    SECONDS=0
    if eval "${CMD}"; then
        ELAPSED=${SECONDS}
        echo "  ✓ ${basename_noext} 推理完成！耗时: $((ELAPSED/60))分$((ELAPSED%60))秒"
        SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
    else
        echo "  ✗ ${basename_noext} 推理失败！"
        FAIL_COUNT=$((FAIL_COUNT + 1))
    fi
done

# ---------- Step 5: 按 ranking_score 选择最佳 CIF 文件，打包提交 ----------
echo ""
echo "[Step 5/5] 按 ranking_score 选择最佳 CIF，打包提交..."

export SCRIPT_DIR
export OUTPUT_BASE
export SUCCESS_COUNT
export FAIL_COUNT

python - <<'PY_POSTPROCESS'
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Optional

script_dir = Path(os.environ["SCRIPT_DIR"])
output_base = Path(os.environ["OUTPUT_BASE"])
success_count = os.environ.get("SUCCESS_COUNT", "unknown")
fail_count = os.environ.get("FAIL_COUNT", "unknown")
submit_dir = output_base / "submit"
zip_path = output_base / "output.zip"

def find_key_recursive(obj: Any, key: str) -> Optional[Any]:
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for value in obj.values():
            found = find_key_recursive(value, key)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for item in obj:
            found = find_key_recursive(item, key)
            if found is not None:
                return found
    return None

def extract_submit_idx(top_dir: str, inner_name: str) -> Optional[int]:
    # 优先用外层目录开头数字：1-update-msa -> 1, 2-update-msa -> 2
    m = re.match(r"^(\d+)(?:\D|$)", top_dir)
    if m:
        return int(m.group(1))
    # 兜底用 Protenix 内部样本名：r001 -> 1
    m = re.match(r"^r0*(\d+)$", inner_name)
    if m:
        return int(m.group(1))
    return None

def extract_sample_idx(path: Path) -> Optional[int]:
    m = re.search(r"sample_(\d+)", path.name)
    return int(m.group(1)) if m else None

def read_ranking_score(json_path: Path) -> Optional[float]:
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        score = find_key_recursive(data, "ranking_score")
        return None if score is None else float(score)
    except Exception as exc:
        print(f"  ! 跳过无法读取的 JSON: {json_path} ({exc})")
        return None

def best_candidate_for_predictions(pred_dir: Path):
    rel = pred_dir.relative_to(output_base).parts
    if len(rel) < 4:
        return None
    top_dir, inner_name = rel[0], rel[1]
    submit_idx = extract_submit_idx(top_dir, inner_name)
    if submit_idx is None:
        print(f"  ! 跳过无法推断提交编号的目录: {pred_dir}")
        return None

    # 关键修正：真实文件名是 r001_summary_confidence_sample_0.json，前面可能有样本名前缀
    json_files = sorted(pred_dir.glob("*summary_confidence*sample_*.json"))
    if not json_files:
        print(f"  - 跳过无 summary_confidence JSON 的目录: {pred_dir}")
        return None

    best = None
    for jf in json_files:
        sample_idx = extract_sample_idx(jf)
        if sample_idx is None:
            continue
        score = read_ranking_score(jf)
        if score is None:
            continue
        cif_matches = sorted(pred_dir.glob(f"*sample_{sample_idx}.cif"))
        if not cif_matches:
            print(f"  ! 找到 {jf.name}，但未找到对应 sample_{sample_idx}.cif")
            continue
        cand = {
            "submit_idx": submit_idx,
            "sample_idx": sample_idx,
            "score": score,
            "cif": cif_matches[0],
            "json": jf,
            "pred_dir": pred_dir,
        }
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best

if not output_base.exists():
    print(f"❌ 输出目录不存在: {output_base}")
    sys.exit(1)

pred_dirs = sorted(p for p in output_base.glob("*/**/predictions") if p.is_dir())
if not pred_dirs:
    print(f"❌ 未找到任何 predictions 目录: {output_base}")
    sys.exit(1)

best_by_idx = {}
for pred_dir in pred_dirs:
    cand = best_candidate_for_predictions(pred_dir)
    if cand is None:
        continue
    old = best_by_idx.get(cand["submit_idx"])
    # 如果同一个编号有多个版本，例如 1 和 1-update-msa，只保留 ranking_score 最高的完整结果
    if old is None or cand["score"] > old["score"]:
        best_by_idx[cand["submit_idx"]] = cand

if not best_by_idx:
    print("❌ 没有成功选择任何 CIF 文件，无法打包！")
    sys.exit(1)

if submit_dir.exists():
    shutil.rmtree(submit_dir)
submit_dir.mkdir(parents=True, exist_ok=True)

print("")
print("  选择结果:")
for idx in sorted(best_by_idx):
    cand = best_by_idx[idx]
    dst = submit_dir / f"{idx}_pred.cif"
    shutil.copy2(cand["cif"], dst)
    size_kb = dst.stat().st_size / 1024
    print(
        f"  ✓ {dst.name}: sample_{cand['sample_idx']}, "
        f"ranking_score={cand['score']:.6f}, "
        f"source={cand['cif']}, size={size_kb:.1f}KB"
    )

if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for cif_path in sorted(submit_dir.glob("*_pred.cif")):
        # 保证 zip 根目录直接是 1_pred.cif / 2_pred.cif / 3_pred.cif，不包含 submit/ 子目录
        zf.write(cif_path, arcname=cif_path.name)

print("")
print("============================================")
print(f" 完成！成功推理: {success_count}, 推理失败: {fail_count}")
print(f" 提交文件: {zip_path}")
print(" 内容:")
with zipfile.ZipFile(zip_path, "r") as zf:
    for info in zf.infolist():
        print(f"  {info.filename}\t{info.file_size} bytes")
print("============================================")
PY_POSTPROCESS
