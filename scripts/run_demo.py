"""课题 3.3 demo：协议状态机 + OVAT 表 + 合成图质量代理冒烟，落盘 results/demo.json。

边界写死：硬件型号仍为占位 → status=unfrozen（明确未冻结）；
图像为本脚本构造的合成数组（非模型产出），质量分仅演示固定规则排序，不测加速收益。
运行（仓库根目录）：python3 scripts/run_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from protocol import (  # noqa: E402
    BaselineProtocol,
    build_one_at_a_time_table,
    full_factorial_count,
    rank_images,
)


def synthetic_images() -> dict[str, np.ndarray]:
    """构造两组合成小图：结构清晰彩色渐变 vs 模糊灰图（常数）。"""
    h, w = 32, 32
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    good = np.stack([
        (xx / w) * 0.8 + 0.1,
        (yy / h) * 0.6 + 0.2 + 0.1 * np.sin(xx / 3.0),
        ((xx + yy) / (h + w)) * 0.7 + 0.15,
    ], axis=2)
    bad = np.full((h, w, 3), 0.5)
    blurred_gray = np.stack([np.full((h, w), 0.45), np.full((h, w), 0.5), np.full((h, w), 0.55)], axis=2)
    return {"good_synthetic": np.clip(good, 0, 1), "bad_constant_gray": bad,
            "bad_blurred_near_gray": blurred_gray}


def main() -> int:
    protocol = BaselineProtocol(
        prompt_set=["a cat on a mat", "a red apple on a table", "mountain lake at dawn"],
        model="TODO_MODEL_NAME",  # 演示占位 → 仍不可冻结（与硬件占位同理如实未冻结）
        resolution=(512, 512),
        steps=30,
        hardware_model="待定",  # 占位未填实：协议保持 unfrozen
    )

    # 同一协议填实硬件+模型后的可冻结路径只演状态机（数值标注 demo 内临时对象）
    filled = BaselineProtocol(
        prompt_set=protocol.prompt_set, model="demo-model-placeholder-name",
        resolution=(512, 512), steps=30, hardware_model="DEMO_GPU_NAME (占位演示，非真实型号)",
    )
    filled_status_before = filled.status
    filled_freeze_result = filled.freeze()

    alternates = {
        "steps": [50, 10],
        "cache": ["on"],
        "precision": ["fp16", "int8"],
        "vram_strategy": ["offload"],
    }
    table = build_one_at_a_time_table(protocol, alternates)
    factorial = full_factorial_count({
        "steps": [10, 30, 50], "cache": ["off", "on"],
        "precision": ["fp32", "fp16", "int8"], "vram_strategy": ["full", "offload"],
    })

    ranking = rank_images(synthetic_images())

    demo = {
        "topic": "3.3",
        "generated_by": "scripts/run_demo.py",
        "protocol": {**protocol.to_dict()},
        "protocol_frozen": protocol.frozen,
        "state_machine_demo": {
            "placeholder_hardware_status": protocol.status,
            "filled_status_before_freeze": filled_status_before,
            "filled_status_after_freeze": filled_freeze_result,
            "note": "填实演示用的是演示名字符串，不能当作真实硬件/模型定版；正式冻结须 Mentor/deadline 口径确认后填实并登记来源。",
        },
        "scan_table": {
            "rows": table,
            "full_factorial_count_example": factorial,
            "note": "OVAT 表每行恰改一维；全因子计数含基线值，用于登记组合规模，不在本 demo 全跑。",
        },
        "quality_proxy_demo": {
            "data": "synthetic_constructed_arrays_not_model_outputs",
            "ranking": ranking,
        },
        "claims_boundary": "未冻结（硬件/模型占位未填）、合成数据；不测推理时长/显存/加速收益，待固定 GPU 与真实模型后按协议实测。",
    }

    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(demo, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    print(f"status={protocol.status} rows={len(table)} factorial={factorial} "
          f"top={ranking[0]['name']} last={ranking[-1]['name']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
