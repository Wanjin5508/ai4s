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

# ---------- Step 5: 按 ranking_score 选择最佳 CIF，打包提交 ----------
echo ""
echo "[Step 5/5] 按 ranking_score 选择最佳 CIF，打包提交..."

SUBMIT_DIR="${OUTPUT_BASE}/submit"
# 清理旧 submit，避免上一次运行残留的 CIF 混入本次 output.zip
rm -rf "${SUBMIT_DIR}"
mkdir -p "${SUBMIT_DIR}"

# 选择逻辑：
# 1) 对每个赛题 JSON，在 protenix_outputs/<样本>/ 下递归查找所有 summary_confidence_*.json
# 2) 读取其中的 ranking_score
# 3) 选择 ranking_score 最大的 summary
# 4) 从 summary 文件名中解析 sample 编号，例如 sample_3
# 5) 复制同一 predictions 目录下对应的 *_sample_3.cif 到 submit/<样本>_pred.cif
JSON_DIR="${JSON_DIR}" OUTPUT_BASE="${OUTPUT_BASE}" SUBMIT_DIR="${SUBMIT_DIR}" python - <<'PY'
import json
import os
import re
import shutil
import sys
from pathlib import Path

json_dir = Path(os.environ["JSON_DIR"])
output_base = Path(os.environ["OUTPUT_BASE"])
submit_dir = Path(os.environ["SUBMIT_DIR"])


def read_ranking_score(summary_path: Path) -> float:
    """读取 Protenix summary_confidence_*.json 中的 ranking_score。"""
    with summary_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if "ranking_score" not in data:
        raise KeyError(f"missing ranking_score: {summary_path}")
    return float(data["ranking_score"])


def extract_sample_id(summary_path: Path) -> str | None:
    """从 summary 文件名中提取 sample 编号，兼容 sample_3 / sample-3 / sample3。"""
    name = summary_path.stem
    patterns = [
        r"sample[_-]?(\d+)",             # summary_confidence_xxx_sample_3
        r"summary_confidence[_-]?(\d+)$" # summary_confidence_3
    ]
    for pat in patterns:
        m = re.search(pat, name)
        if m:
            return m.group(1)
    return None


def find_matching_cif(summary_path: Path, sample_root: Path, sample_id: str) -> Path | None:
    """优先在 summary 所在 predictions 目录找对应 sample 的 CIF，失败后在样本输出目录内递归兜底。"""
    pred_dir = summary_path.parent
    patterns = [
        f"*sample_{sample_id}.cif",
        f"*sample-{sample_id}.cif",
        f"*sample{sample_id}.cif",
    ]

    for pat in patterns:
        candidates = sorted(pred_dir.glob(pat))
        if candidates:
            return candidates[0]

    # 兜底：部分 Protenix 版本可能文件层级略有差异
    for pat in patterns:
        candidates = sorted(sample_root.rglob(pat))
        if candidates:
            return candidates[0]

    return None


copied = 0
json_files = sorted(json_dir.glob("*.json"), key=lambda p: p.name)

for json_file in json_files:
    sample_name = json_file.stem
    sample_root = output_base / sample_name

    summaries = sorted(sample_root.rglob("summary_confidence_*.json"))
    if not summaries:
        print(f"  ✗ {sample_name}: 未找到 summary_confidence_*.json")
        print("    输出目录内容:")
        for p in list(sample_root.rglob("*"))[:10]:
            if p.is_file():
                print(f"      {p}")
        continue

    scored = []
    for summary_path in summaries:
        try:
            score = read_ranking_score(summary_path)
        except Exception as e:
            print(f"  ⚠ 跳过无法读取 ranking_score 的文件: {summary_path} ({e})")
            continue
        scored.append((score, summary_path))

    if not scored:
        print(f"  ✗ {sample_name}: 所有 summary_confidence_*.json 都无法读取 ranking_score")
        continue

    best_score, best_summary = max(scored, key=lambda x: x[0])
    sample_id = extract_sample_id(best_summary)
    if sample_id is None:
        print(f"  ✗ {sample_name}: 无法从文件名解析 sample 编号: {best_summary.name}")
        continue

    best_cif = find_matching_cif(best_summary, sample_root, sample_id)
    if best_cif is None:
        print(f"  ✗ {sample_name}: 找到最佳 sample_{sample_id}，但未找到对应 CIF")
        print(f"    best_summary: {best_summary}")
        print("    predictions 目录内容:")
        for p in list(best_summary.parent.glob("*"))[:10]:
            if p.is_file():
                print(f"      {p.name}")
        continue

    dst = submit_dir / f"{sample_name}_pred.cif"
    shutil.copy2(best_cif, dst)
    size_mb = best_cif.stat().st_size / 1024 / 1024
    print(
        f"  ✓ {dst.name} <- sample_{sample_id}, "
        f"ranking_score={best_score:.6f}, size={size_mb:.2f}MB"
    )
    copied += 1

if copied == 0:
    print("\n❌ 没有成功复制任何 CIF 文件，无法打包！")
    sys.exit(1)
PY

# 打包成 output.zip，保持 baseline 的 zip 根目录格式：
# output.zip
# ├── 1_pred.cif
# ├── 2_pred.cif
# └── 3_pred.cif
ZIP_PATH="${OUTPUT_BASE}/output.zip"
if ls "${SUBMIT_DIR}"/*.cif &> /dev/null; then
    cd "${SUBMIT_DIR}"
    zip -j "${ZIP_PATH}" *.cif
    cd "${SCRIPT_DIR}"

    echo ""
    echo "============================================"
    echo " 完成！成功: ${SUCCESS_COUNT}, 失败: ${FAIL_COUNT}"
    echo " 提交文件: ${ZIP_PATH}"
    echo " 内容:"
    unzip -l "${ZIP_PATH}"
    echo "============================================"
else
    echo ""
    echo "❌ 没有成功生成任何 CIF 文件，无法打包！"
    exit 1
fi
