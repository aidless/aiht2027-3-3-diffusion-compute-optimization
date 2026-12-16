"""课题 3.3 新增模块测试：协议状态机、OVAT 表、质量代理排序与确定性。

只用标准库 unittest（+ numpy 经被测模块）。仓库根目录：python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from protocol import (  # noqa: E402
    BaselineProtocol,
    build_one_at_a_time_table,
    full_factorial_count,
    quality_proxy,
    rank_images,
)


def make_protocol(**overrides) -> BaselineProtocol:
    kwargs = dict(
        prompt_set=["p1", "p2", "p3"],
        model="some-model",
        resolution=(512, 512),
        steps=30,
        hardware_model="SOME-GPU",
    )
    kwargs.update(overrides)
    return BaselineProtocol(**kwargs)


class TestProtocolStateMachine(unittest.TestCase):
    def test_placeholder_hardware_unfrozen_and_cannot_freeze(self) -> None:
        proto = make_protocol(hardware_model="待定")
        self.assertEqual(proto.status, "unfrozen")
        self.assertIn("hardware_model 仍为占位，未填实", proto.problems())
        with self.assertRaises(ValueError):
            proto.freeze()
        self.assertFalse(proto.frozen)

    def test_filled_becomes_freezable_then_frozen(self) -> None:
        proto = make_protocol(hardware_model="待定")
        proto.hardware_model = "SOME-GPU-48GB"
        self.assertEqual(proto.status, "freezable")
        self.assertEqual(proto.problems(), [])
        self.assertEqual(proto.freeze(), "frozen")
        self.assertTrue(proto.frozen)

    def test_other_placeholders_block_freeze(self) -> None:
        for overrides in ({"model": "TODO"}, {"prompt_set": []}, {"steps": 0}, {"resolution": (0, 512)}):
            proto = make_protocol(**overrides)
            self.assertEqual(proto.status, "unfrozen", str(overrides))
            with self.assertRaises(ValueError):
                proto.freeze()


class TestOvatTable(unittest.TestCase):
    def test_rows_change_exactly_one_dimension(self) -> None:
        proto = make_protocol()
        alternates = {"steps": [50, 10], "cache": ["on"], "precision": ["fp16"], "vram_strategy": ["offload"]}
        rows = build_one_at_a_time_table(proto, alternates)
        # 手算：base 1 行 + (2 + 1 + 1 + 1) = 6 行
        self.assertEqual(len(rows), 6)
        self.assertIsNone(rows[0]["changed_dimension"])
        base = rows[0]["values"]
        for row in rows[1:]:
            diff = [d for d in base if row["values"][d] != base[d]]
            self.assertEqual(diff, [row["changed_dimension"]])

    def test_full_factorial_count_hand_computed(self) -> None:
        # 3 * 2 * 3 * 2 = 36
        n = full_factorial_count({"steps": [10, 30, 50], "cache": ["off", "on"],
                                  "precision": ["fp32", "fp16", "int8"], "vram_strategy": ["full", "offload"]})
        self.assertEqual(n, 36)

    def test_missing_dimension_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_one_at_a_time_table(make_protocol(), {"steps": [50]})


class TestQualityProxy(unittest.TestCase):
    def _good(self) -> np.ndarray:
        h = w = 32
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        return np.clip(np.stack([xx / w, yy / h, (xx + yy) / (h + w)], axis=2), 0, 1)

    def test_good_beats_bad_and_deterministic(self) -> None:
        good = self._good()
        bad = np.full((32, 32, 3), 0.5)
        ranked = rank_images({"bad": bad, "good": good})
        self.assertEqual(ranked[0]["name"], "good")
        self.assertEqual(ranked[1]["name"], "bad")
        self.assertGreater(ranked[0]["score"], ranked[1]["score"])
        # 常数灰图两项代理均为 0
        self.assertEqual(quality_proxy(bad)["score"], 0.0)
        # 确定性：同输入同分数
        self.assertEqual(quality_proxy(good), quality_proxy(good.copy()))

    def test_wrong_shape_rejected(self) -> None:
        with self.assertRaises(ValueError):
            quality_proxy(np.zeros((8, 8)))


if __name__ == "__main__":
    unittest.main()
