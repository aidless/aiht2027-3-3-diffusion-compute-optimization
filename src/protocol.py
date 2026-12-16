"""Diffusion 计算优化基线协议（课题 3.3 最小原型）。

两块：
1. BaselineProtocol 状态机：固定提示集/模型/分辨率/步数 + 硬件型号必填。
   硬件型号还是占位（未填实）→ ``unfrozen``（不可冻结）；填实且其余字段合法 → ``freezable``；
   freeze() 成功 → ``frozen``。占位未填时 freeze() 抛错，防「协议未冻结先测收益」。
2. 质量代理打分（固定频度、固定规则）：只吃 numpy 数组、纯函数，
   没有「看图挑图」路径；代理量与主观质量的口径差异在 docstring 与输出里明示。

只依赖标准库 + numpy。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# 占位词：命中即视为「未填实」（硬件待 Mentor 定版前协议不得冻结）。
PLACEHOLDER_TOKENS = {"", "todo", "tbd", "to_be_determined", "placeholder", "待定", "未定", "待确认", "none", "null"}


def is_placeholder(value: str | None) -> bool:
    if value is None:
        return True
    return str(value).strip().lower() in PLACEHOLDER_TOKENS


@dataclass
class BaselineProtocol:
    """基线协议：字段固定后一次一变量扫描才有对照意义。"""

    prompt_set: list[str]
    model: str
    resolution: tuple[int, int]  # (width, height)
    steps: int
    hardware_model: str = "待定"  # 占位必填：填实前状态 unfrozen
    cache: str = "off"
    precision: str = "fp32"
    vram_strategy: str = "full"
    frozen: bool = False

    def problems(self) -> list[str]:
        """列出阻碍冻结的问题（空 = 可冻结）。"""
        out: list[str] = []
        if not self.prompt_set or any(is_placeholder(p) for p in self.prompt_set):
            out.append("prompt_set 未填实或含占位项")
        if is_placeholder(self.model):
            out.append("model 未填实")
        width, height = self.resolution
        if width <= 0 or height <= 0:
            out.append("resolution 非正数")
        if self.steps <= 0:
            out.append("steps 非正数")
        if is_placeholder(self.hardware_model):
            out.append("hardware_model 仍为占位，未填实")
        return out

    @property
    def status(self) -> str:
        if self.frozen:
            return "frozen"
        return "unfrozen" if self.problems() else "freezable"

    def freeze(self) -> str:
        """冻结协议；有问题抛 ValueError（防未冻结先测收益）。"""
        problems = self.problems()
        if problems:
            raise ValueError("协议不可冻结: " + "; ".join(problems))
        self.frozen = True
        return self.status

    def to_dict(self) -> dict:
        return {
            "prompt_set": list(self.prompt_set),
            "model": self.model,
            "resolution": list(self.resolution),
            "steps": self.steps,
            "hardware_model": self.hardware_model,
            "cache": self.cache,
            "precision": self.precision,
            "vram_strategy": self.vram_strategy,
            "status": self.status,
            "frozen": self.frozen,
        }


# ---- 一次一变量（OVAT）扫描表 ----

SCAN_DIMENSIONS = ("steps", "cache", "precision", "vram_strategy")


def build_one_at_a_time_table(baseline: BaselineProtocol,
                              alternates: dict[str, list]) -> list[dict]:
    """生成单变量对照表：baseline 一行 + 每维每个备选值一行（恰改一维）。

    alternates 必须恰含 SCAN_DIMENSIONS 四维键（步数/缓存/精度/显存策略）；
    每行与 baseline 比较后的 changed_dimensions 必须恰为一维（函数内断言）。
    """
    if set(alternates) != set(SCAN_DIMENSIONS):
        raise ValueError(f"alternates 须恰含四维 {SCAN_DIMENSIONS}，实际 {sorted(alternates)}")
    base_values = {dim: getattr(baseline, dim) for dim in SCAN_DIMENSIONS}
    rows: list[dict] = [{"row_id": "base", "changed_dimension": None, "values": dict(base_values)}]
    for dim in SCAN_DIMENSIONS:
        for value in alternates[dim]:
            if value == base_values[dim]:
                continue  # 与基线同值不另成行（避免伪对照）
            values = dict(base_values)
            values[dim] = value
            diff = [d for d in SCAN_DIMENSIONS if values[d] != base_values[d]]
            assert diff == [dim], f"OVAT 行必须恰改一维: {diff} != [{dim}]"
            rows.append({"row_id": f"{dim}={value}", "changed_dimension": dim, "values": values})
    return rows


def full_factorial_count(alternates: dict[str, list]) -> int:
    """全因子组合数（各维取值数之积，含基线值时调用方应把基线值计入各维列表）。"""
    total = 1
    for dim in SCAN_DIMENSIONS:
        total *= max(1, len(alternates.get(dim, [])))
    return total


# ---- 质量代理（固定频度、固定规则；禁止主观挑图） ----

# 固定权重（登记在案，改权重=改口径，须在 RESEARCH 记录）：
# score = sharpness_z + color_z，两个代理量先按全图统计归一的原始量直接相加（同为 [0, ~1] 量纲近似）。
SHARPNESS_WEIGHT = 1.0
COLOR_WEIGHT = 1.0


def _as_float_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"期望 HxWx3 图像数组，实际 shape={arr.shape}")
    if arr.size == 0:
        raise ValueError("空图像数组")
    return arr


def sharpness_proxy(image: np.ndarray) -> float:
    """清晰度代理：灰度梯度幅值均值（结构越丰富越高；常数图为 0）。

    口径差异（明示）：该代理分不出「真纹理」与「高频噪声」——加噪图也会得高分，
    它只反「糊成常数/严重过平滑」，不等同主观质量或任何感知指标（非 LPIPS/PSNR/人评）。
    """
    gray = _as_float_image(image).mean(axis=2)
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return 0.0
    gy, gx = np.gradient(gray)
    return float(np.mean(np.abs(gx) + np.abs(gy)))


def color_proxy(image: np.ndarray) -> float:
    """色彩代理：通道均值离散度 + 通道内标准差均值的组合（灰图为 0）。

    口径差异：只量「颜色在不在、分布开不开」，不判色准、不判美学，与主观质量口径不同。
    """
    arr = _as_float_image(image)
    channel_means = arr.mean(axis=(0, 1))
    spread = float(channel_means.std())
    within = float(arr.std(axis=(0, 1)).mean())
    return spread + within


def quality_proxy(image: np.ndarray) -> dict:
    """固定规则打分（纯函数、无文件挑选路径）：返回两项代理与合成总分。"""
    arr = _as_float_image(image)
    sharp = sharpness_proxy(arr)
    color = color_proxy(arr)
    score = SHARPNESS_WEIGHT * sharp + COLOR_WEIGHT * color
    return {
        "sharpness_proxy": sharp,
        "color_proxy": color,
        "score": float(score),
        "weights": {"sharpness": SHARPNESS_WEIGHT, "color": COLOR_WEIGHT},
        "caveat": "代理指标≠主观质量：分不出纹理与噪声，不判色准/美学；正式质量须固定提示+固定频度评测并登记口径。",
    }


def rank_images(images: dict[str, np.ndarray]) -> list[dict]:
    """对一组已给定数组按固定规则排名（输入集合由调用方先定死，函数内没有挑图环节）。"""
    scored = [{"name": name, **quality_proxy(arr)} for name, arr in images.items()]
    scored.sort(key=lambda r: r["score"], reverse=True)
    for i, row in enumerate(scored, start=1):
        row["rank"] = i
    return scored
