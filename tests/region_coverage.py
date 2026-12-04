"""Direct tile extraction against the existing fine adaptor's semantic work.

The fine builder is used only as a test oracle. The tile build is executed with
both fine entry points disabled, so fallback cannot count as coverage.
"""

import gzip
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import gtsim_tilelang as fine
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tir import compile_tir
from region_tir_cases import work


class CoverageTests(unittest.TestCase):
    def test_extended_fine_fixtures_use_direct_tile_model(self):
        cases = [(name, None) for name in ("fused_cast", "copy_2d")]
        cases += [
            ("deepseek_v41/" + name, None)
            for name in ("act_fp8", "act_fp4_qdq", "gemm_fp8", "gemm_fp4", "mhc_sinkhorn")
        ]
        cases += [
            ("deepseek_v41/mhc_dynamic", {"n": 2}),
            (
                "deepseek_v41/sparse_window",
                {"topk_idxs": [-1 if i % 7 == 0 else 512 + (i * 11) % 57 for i in range(128)]},
            ),
        ]
        profile = Profile(default_profile())
        for name, inputs in cases:
            with self.subTest(name=name):
                source = json.loads(
                    gzip.decompress((ROOT / "tests/data/tilelang" / (name + ".json.gz")).read_bytes())
                )
                with patch.object(
                    fine, "build_block", side_effect=AssertionError("fine fallback")
                ), patch.object(fine, "Node", side_effect=AssertionError("warp DAG")):
                    program = Program(compile_tir(source, profile, inputs), profile)
                    report = Simulator(program).run()
                _, nodes = fine.build(source, inputs)
                expected = work(nodes)
                actual = report["accounting"]["work"]
                for field, reference in (
                    ("logical_bytes:read", "read"),
                    ("logical_bytes:write", "write"),
                    ("logical_bytes:atomic_add", "atomic"),
                    ("bytes:TSM", "tsm"),
                    ("fragments", "fragments"),
                ):
                    self.assertEqual(actual.get(field, 0), expected[reference], (name, field))
                self.assertEqual(
                    report["memory_stats"]["submitted_bytes"], report["memory_stats"]["completed_bytes"]
                )


if __name__ == "__main__":
    unittest.main()
