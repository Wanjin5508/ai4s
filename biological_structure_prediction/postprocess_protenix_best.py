#!/usr/bin/env python3
"""
Post-process Protenix outputs for SAIS RNA-protein structure prediction submission.

For each completed Protenix prediction directory, read all summary_confidence JSON files,
select the CIF with the largest ranking_score, copy it to submit/<idx>_pred.cif,
and package submit files into output.zip with the same flat layout required by the baseline.

Expected real-world Protenix layout example:
protenix_outputs/1-update-msa/r001/seed_101/predictions/
  r001_sample_0.cif
  r001_summary_confidence_sample_0.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class Candidate:
    submit_idx: int
    top_dir: str
    pred_dir: Path
    sample_idx: int
    ranking_score: float
    cif_path: Path
    json_path: Path


def find_key_recursive(obj: Any, key: str) -> Optional[Any]:
    """Recursively find the first occurrence of `key` in a nested JSON object."""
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
    """
    Prefer leading numeric prefix from the outer output dir:
      1-update-msa -> 1
      2            -> 2
    Fallback to inner Protenix name:
      r001 -> 1
      r002 -> 2
    """
    m = re.match(r"^(\d+)(?:\D|$)", top_dir)
    if m:
        return int(m.group(1))

    m = re.match(r"^r0*(\d+)$", inner_name)
    if m:
        return int(m.group(1))

    return None


def extract_sample_idx(path: Path) -> Optional[int]:
    m = re.search(r"sample_(\d+)", path.name)
    if not m:
        return None
    return int(m.group(1))


def read_ranking_score(json_path: Path) -> Optional[float]:
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        value = find_key_recursive(data, "ranking_score")
        if value is None:
            return None
        return float(value)
    except Exception as exc:
        print(f"  ! 跳过无法读取的 JSON: {json_path} ({exc})")
        return None


def find_candidate_for_pred_dir(output_base: Path, pred_dir: Path) -> Optional[Candidate]:
    rel_parts = pred_dir.relative_to(output_base).parts
    if len(rel_parts) < 4:
        return None

    top_dir = rel_parts[0]
    inner_name = rel_parts[1]
    submit_idx = extract_submit_idx(top_dir, inner_name)
    if submit_idx is None:
        print(f"  ! 跳过无法推断提交编号的目录: {pred_dir}")
        return None

    # Match both real Protenix names such as r001_summary_confidence_sample_0.json
    # and possible names such as summary_confidence_sample_0.json.
    confidence_jsons = sorted(pred_dir.glob("*summary_confidence*sample_*.json"))
    if not confidence_jsons:
        return None

    best: Optional[Candidate] = None
    for json_path in confidence_jsons:
        sample_idx = extract_sample_idx(json_path)
        if sample_idx is None:
            continue

        ranking_score = read_ranking_score(json_path)
        if ranking_score is None:
            continue

        cif_matches = sorted(pred_dir.glob(f"*sample_{sample_idx}.cif"))
        if not cif_matches:
            print(f"  ! 找到 confidence 但找不到对应 CIF: {json_path.name}")
            continue

        cand = Candidate(
            submit_idx=submit_idx,
            top_dir=top_dir,
            pred_dir=pred_dir,
            sample_idx=sample_idx,
            ranking_score=ranking_score,
            cif_path=cif_matches[0],
            json_path=json_path,
        )

        if best is None or cand.ranking_score > best.ranking_score:
            best = cand

    return best


def build_submission(output_base: Path, expected_count: Optional[int] = None) -> int:
    output_base = output_base.resolve()
    submit_dir = output_base / "submit"
    zip_path = output_base / "output.zip"

    if not output_base.exists():
        print(f"❌ 输出目录不存在: {output_base}")
        return 1

    # Collect every completed predictions directory instead of looping over JSON_DIR.
    # This avoids duplicate/incomplete input JSON variants such as 1.json and 1-update-msa.json.
    pred_dirs = sorted(p for p in output_base.glob("*/**/predictions") if p.is_dir())
    if not pred_dirs:
        print(f"❌ 未找到任何 predictions 目录: {output_base}")
        return 1

    best_by_idx: dict[int, Candidate] = {}
    scanned = 0

    print("[Postprocess] 扫描 Protenix predictions 目录...")
    for pred_dir in pred_dirs:
        scanned += 1
        cand = find_candidate_for_pred_dir(output_base, pred_dir)
        if cand is None:
            print(f"  - 跳过无有效 ranking_score/CIF 的目录: {pred_dir}")
            continue

        old = best_by_idx.get(cand.submit_idx)
        if old is None or cand.ranking_score > old.ranking_score:
            best_by_idx[cand.submit_idx] = cand

    if not best_by_idx:
        print("❌ 没有成功选择任何 CIF 文件，无法打包。")
        return 1

    if submit_dir.exists():
        shutil.rmtree(submit_dir)
    submit_dir.mkdir(parents=True, exist_ok=True)

    print("\n[Postprocess] 复制最佳 CIF 到 submit/ ...")
    for submit_idx in sorted(best_by_idx):
        cand = best_by_idx[submit_idx]
        dst = submit_dir / f"{submit_idx}_pred.cif"
        shutil.copy2(cand.cif_path, dst)
        size_kb = dst.stat().st_size / 1024
        print(
            f"  ✓ {dst.name}: sample_{cand.sample_idx}, "
            f"ranking_score={cand.ranking_score:.6f}, "
            f"source={cand.cif_path}, size={size_kb:.1f}KB"
        )

    if expected_count is not None:
        missing = [i for i in range(1, expected_count + 1) if i not in best_by_idx]
        if missing:
            print(f"\n⚠️  缺少以下提交编号的 CIF: {missing}")
            print("   output.zip 仍会生成，但提交可能不完整。请检查对应样本的 ERR/*.txt 或重新推理。")

    if zip_path.exists():
        zip_path.unlink()

    print("\n[Postprocess] 打包 output.zip ...")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for cif_path in sorted(submit_dir.glob("*_pred.cif")):
            # Flat ZIP layout: 1_pred.cif, 2_pred.cif, ... at zip root.
            zf.write(cif_path, arcname=cif_path.name)

    print(f"\n✅ 完成: {zip_path}")
    print("ZIP 内容:")
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            print(f"  {info.filename}\t{info.file_size} bytes")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-base",
        default="protenix_outputs",
        help="Protenix output base directory, default: ./protenix_outputs",
    )
    parser.add_argument(
        "--expected-count",
        type=int,
        default=None,
        help="Optional expected number of test samples, e.g. 3. Used only for warning about missing CIFs.",
    )
    args = parser.parse_args()

    return build_submission(Path(args.output_base), args.expected_count)


if __name__ == "__main__":
    sys.exit(main())
