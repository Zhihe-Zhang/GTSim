"""Register sample reuse must preserve executable input and state boundaries."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gtsim_region_samples import RegisterSamples
from gtsim_region_tir import Address
from gtsim_region_model import Profile, Program, default_profile
from gtsim_region_runtime import Simulator
from gtsim_region_tile import TileExtractor, compile_bundle
from region_bundle_coverage import load


class SampleTests(unittest.TestCase):
    def cache(self):
        extractor = SimpleNamespace(aliases={}, local_sizes={7: 1024}, extents=[1, 1, 1])
        cache = RegisterSamples(extractor)
        cache.specs[1] = ((2,), (7,))
        return cache

    def test_keys_track_geometry_and_reject_value_bindings(self):
        cache = self.cache()
        contexts = [{"tid": 0, 2: Address(3)}]
        key = cache.key(1, contexts)
        # An irrelevant outer-loop variable or current control producer must
        # not prevent reuse. Both are handled outside the geometry sample.
        contexts[0].update({4: Address(9), "__controls": {"new_producer"}})
        self.assertEqual(key, cache.key(1, contexts))
        for field, value in ((2, Address(4)), ("tid", 1), ("vector_index", 1)):
            changed = deepcopy(contexts)
            changed[0][field] = value
            self.assertNotEqual(key, cache.key(1, changed))
        self.assertNotEqual(key, cache.key(1, contexts * 2))
        cache.extractor.extents[0] = 2
        self.assertNotEqual(key, cache.key(1, contexts))
        cache.extractor.extents[0] = 1
        cache.extractor.local_sizes[7] = 2048
        self.assertNotEqual(key, cache.key(1, contexts))
        cache.extractor.aliases[7] = (8, 0)
        self.assertIsNone(cache.key(1, contexts))
        cache.extractor.aliases.clear()
        contexts[0][2] = ("expression", 10, {})
        self.assertIsNone(cache.key(1, contexts))

    def test_cache_is_bounded_and_samples_have_independent_ownership(self):
        cache = self.cache()
        cache.MAX_VALUES = 4
        first = cache.key(1, [{2: Address(0), "tid": 0}])
        sample = dict(operations=[dict(elements=128)], reads=["x"], writes=["y"])
        cache.put(first, sample)
        sample["reads"].append("later")
        found = cache.get(first)
        self.assertEqual(found["reads"], ["x"])
        found["operations"][0]["elements"] = 1
        self.assertEqual(cache.get(first)["operations"][0]["elements"], 128)
        for i in range(1, 5):
            cache.put(cache.key(1, [{2: Address(i), "tid": 0}]), sample)
        self.assertLessEqual(cache.weight, cache.MAX_VALUES)
        self.assertIsNone(cache.get(first))
        self.assertIsNone(cache.key(1, [{2: Address(0), "tid": 0}] * 3))

    def test_archived_domains_keep_identical_graphs_and_event_traces(self):
        profile = Profile(default_profile())
        total_hits = 0
        sample = TileExtractor.pointwise_sample

        def repeated_sample(extractor, ref, environments):
            nonlocal total_hits
            first = sample(extractor, ref, environments)
            key = extractor.register_samples.key(ref, extractor.contexts(environments))
            if key is not None:
                hits = extractor.register_samples.hits
                self.assertEqual(first, sample(extractor, ref, environments))
                total_hits += extractor.register_samples.hits - hits
            return first

        # Bindings, masks, index-dependent control, explicit threads and
        # repeated reductions exercise cache reuse and conservative fallback.
        for name, inputs in (
            ("bound_parallel", None),
            ("bound_inline", None),
            ("masked", None),
            ("indexed_loop", {"I": [1, 2]}),
            ("accumulating", None),
            ("mhc_sinkhorn", {}),
        ):
            with self.subTest(name=name):
                bundle = load(name)
                with patch.object(TileExtractor, "pointwise_sample", repeated_sample):
                    cached = compile_bundle(bundle, profile, inputs)
                with patch.object(RegisterSamples, "key", return_value=None):
                    reference = compile_bundle(bundle, profile, inputs)

                def executable(doc):
                    return {
                        k: v for k, v in doc.items() if k not in ("analysis", "assumptions", "provenance")
                    }

                self.assertEqual(executable(cached), executable(reference))
                traces = ([], [])
                results = [
                    Simulator(Program(doc, profile), trace=trace.append).run()
                    for doc, trace in zip((cached, reference), traces)
                ]
                self.assertEqual(results[0], results[1])
                self.assertEqual(traces[0], traces[1])
        self.assertGreater(total_hits, 0)


if __name__ == "__main__":
    unittest.main()
