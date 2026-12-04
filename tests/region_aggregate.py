"""Register-chain proof boundaries and per-step rounded work conservation."""

import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gtsim_region_aggregate import aggregate_register_chains
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from region_model import example


def dependency(name, lanes="same"):
    return dict(region=name, distance=0, lanes=lanes, view="y", event="complete", reason="test")


def chain_document(count=64, elements=3):
    document = example()
    document["templates"] = [
        dict(
            id="step",
            view="y",
            execution="dag",
            chunks=1,
            evidence="uniform register recurrence",
            operations=[
                dict(id="mul", kind="vector", op="mul", dtype="float32", elements=elements),
                dict(id="add", kind="vector", op="add", dtype="float32", elements=elements, depends=["mul"]),
            ],
        )
    ]
    document["phases"][0]["regions"] = [
        dict(
            id=f"step{i}",
            template="step",
            reads=["x", "y"],
            writes=["y"],
            depends=[dependency(f"step{i - 1}")] if i else [],
        )
        for i in range(count)
    ]
    return document


class AggregationTests(unittest.TestCase):
    def setUp(self):
        self.profile = Profile(default_profile())

    def aggregate(self, doc, controls=()):
        result = copy.deepcopy(doc)
        aggregate_register_chains(result, self.profile, controls)
        return result

    def test_uniform_chain_retains_step_rounding_work_and_isolated_time(self):
        for elements in (3, 127, 128, 129):
            with self.subTest(elements=elements):
                before = chain_document(elements=elements)
                after = self.aggregate(before)
                self.assertEqual(len(after["phases"][0]["regions"]), 1)
                self.assertEqual(after["templates"][0]["chunks"], 64)
                self.assertEqual(after["templates"][0]["operations"], before["templates"][0]["operations"])
                a, b = (Simulator(Program(d, self.profile)).run() for d in (before, after))
                self.assertEqual(a["accounting"]["work"], b["accounting"]["work"])
                self.assertEqual(a["physical_service_cycles"], b["physical_service_cycles"])
                self.assertAlmostEqual(a["cycles"], b["cycles"])
                self.assertLess(b["events"], a["events"] / 8)
                self.assertEqual(after, self.aggregate(after))

    def test_consumers_and_new_inputs_remain_boundaries(self):
        doc = chain_document(4)
        regions = doc["phases"][0]["regions"]
        # A distinct consumer observes the first step. It prevents that step
        # being hidden; the remaining unobserved suffix can still be folded.
        consumer = dict(regions[0], id="observer", depends=[dependency("step0")])
        consumer["writes"] = []
        regions.append(consumer)
        result = self.aggregate(doc)
        self.assertEqual([r["id"] for r in result["phases"][0]["regions"]], ["step0", "step1", "observer"])
        self.assertEqual(result["phases"][0]["regions"][-1]["depends"], [dependency("step0")])

        doc = chain_document(2)
        regions = doc["phases"][0]["regions"]
        regions[0]["depends"] = [dependency("producerA")]
        regions[1]["depends"].append(dependency("producerB"))
        self.assertEqual(doc, self.aggregate(doc))
        regions[0]["depends"].append(dependency("producerB"))
        result = self.aggregate(doc)
        self.assertEqual(len(result["phases"][0]["regions"]), 1)
        self.assertEqual(result["phases"][0]["regions"][0]["depends"], regions[0]["depends"])

    def test_storage_sync_shape_and_resource_boundaries(self):
        for kind in (
            "tsm",
            "global",
            "sync",
            "mixed",
            "changed_work",
            "changed_destination",
            "all_lanes",
            "window",
            "parallel_ops",
        ):
            with self.subTest(kind=kind):
                doc = chain_document(2)
                regions = doc["phases"][0]["regions"]
                controls = ()
                if kind in ("tsm", "global"):
                    doc["allocations"]["r"]["storage"] = kind
                elif kind == "sync":
                    controls = ("step0",)
                elif kind == "mixed":
                    doc["templates"][0]["operations"][0]["op"] = "exp"
                elif kind == "changed_work":
                    changed = copy.deepcopy(doc["templates"][0])
                    changed["id"] = "different"
                    changed["operations"][0]["elements"] += 1
                    doc["templates"].append(changed)
                    regions[1]["template"] = "different"
                elif kind == "changed_destination":
                    regions[1]["writes"] = ["x"]
                elif kind == "all_lanes":
                    regions[1]["depends"][0]["lanes"] = "all"
                elif kind == "parallel_ops":
                    doc["templates"][0]["operations"][1]["depends"] = []
                else:
                    doc["phases"][0]["iterations"] = 2
                self.assertEqual(doc, self.aggregate(doc, controls))

    def test_shared_inputs_and_last_consumer_are_rewired(self):
        doc = chain_document(4)
        regions = doc["phases"][0]["regions"]
        for index, region in enumerate(regions):
            name = f"input{index}"
            doc["views"][name] = dict(doc["views"]["x"], offset=index * 4, shape=[1])
            region["reads"] = [name, "y"]
        consumer = dict(regions[-1], id="consumer", reads=["y"], writes=[], depends=[dependency("step3")])
        regions.append(consumer)
        folded = self.aggregate(doc)
        self.assertEqual(
            folded["phases"][0]["regions"][0]["reads"], ["input0", "input1", "input2", "input3", "y"]
        )
        self.assertEqual(folded["phases"][0]["regions"][-1]["depends"], [dependency("step0")])
        self.assertEqual(folded["allocations"], doc["allocations"])
        Program(folded, self.profile).summary()

    def test_reuse_fence_waiting_for_all_readers_does_not_prevent_folding(self):
        doc = chain_document(64)
        regions = doc["phases"][0]["regions"]
        regions.append(
            dict(
                id="reuse",
                template="step",
                reads=[],
                writes=["x"],
                depends=[dependency(r["id"]) for r in regions],
            )
        )
        folded = self.aggregate(doc)
        self.assertEqual(len(folded["phases"][0]["regions"]), 2)
        self.assertEqual(folded["phases"][0]["regions"][-1]["depends"], [dependency("step0")])
        a, b = (Simulator(Program(d, self.profile)).run() for d in (doc, folded))
        self.assertEqual(a["accounting"]["work"], b["accounting"]["work"])
        self.assertEqual(a["cycles"], b["cycles"])

    def test_competing_compute_jobs_and_multiple_resident_ctas_keep_completion_times(self):
        for ctas in (1, 64):
            with self.subTest(ctas=ctas):
                doc = chain_document(16, elements=129)
                doc["grid"] = [ctas, 1, 1]
                doc["views"]["other"] = dict(doc["views"]["x"], offset=32768)
                doc["templates"].append(
                    dict(
                        id="other",
                        view="other",
                        chunks=1,
                        execution="dag",
                        evidence="independent SIMD work",
                        operations=[
                            dict(id="add", kind="vector", op="add", dtype="float32", elements=128 * 17)
                        ],
                    )
                )
                doc["phases"][0]["regions"].insert(
                    0,
                    dict(
                        id="other",
                        template="other",
                        reads=["x"],
                        writes=["other"],
                        depends=[],
                    ),
                )
                folded = self.aggregate(doc)
                traces, results = [], []
                for version in (doc, folded):
                    trace = []
                    results.append(Simulator(Program(version, self.profile), trace=trace.append).run())
                    traces.append(trace)
                self.assertAlmostEqual(results[0]["cycles"], results[1]["cycles"])
                self.assertEqual(results[0]["physical_service_cycles"], results[1]["physical_service_cycles"])

                def visible(trace, last):
                    return {
                        (e["cta"], "last" if e["region"] == last else e["region"]): e["cycle"]
                        for e in trace
                        if e["event"] == "complete" and e["region"] in ("other", last)
                    }

                a, b = visible(traces[0], "step15"), visible(traces[1], "step0")
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    self.assertAlmostEqual(a[key], b[key])


if __name__ == "__main__":
    unittest.main()
