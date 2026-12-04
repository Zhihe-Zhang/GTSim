"""Independent byte-cache, backpressure, NoC and atomic invariants."""

import copy
from pathlib import Path
import random
import sys
import unittest
from types import SimpleNamespace
from bisect import bisect_left, bisect_right
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from region_model import example, profile, simulate
import gtsim_region_memory as memory_module
from gtsim_region_memory import ByteCache, Hierarchy, Starts, byte_count, fabric_rates
from gtsim_region_runtime import Job

NATIVE = Path(sys.argv.pop(1)).resolve() if len(sys.argv) > 1 else None


def memory_program(size=1024, access="read", repeat=2, ctas=1):
    doc = example()
    doc.update(
        schema="gtsim.region.v2",
        memory_model="effective-byte-hierarchy",
        request_quantum_bytes=128,
        grid=[ctas, 1, 1],
    )
    doc["allocations"]["data"] = dict(storage="global", bytes=size, slots=1, lane_stride=0)
    doc["views"]["data"] = dict(allocation="data", offset=0, shape=[size], dtype="uint8")
    region = doc["phases"][0]["regions"][0]
    region["reads"] = ["data"] if access == "read" else []
    region["writes"] = [] if access == "read" else ["data"]
    doc["templates"][0].update(
        chunks=1,
        execution="dag",
        operations=[
            dict(id="access", kind="memory", access=access, allocation="data", ranges=[[0, size]], path="kvd")
        ],
    )
    doc["phases"][0]["iterations"] = repeat
    return doc


class MemoryTests(unittest.TestCase):
    def test_repeated_byte_access_preserves_cache_work_and_atomic_updates(self):
        for size in (4, 132, 256):
            for access in ("read", "write", "atomic_add"):
                with self.subTest(size=size, access=access):
                    explicit = memory_program(size, access=access, repeat=4)
                    if access == "read":
                        explicit["phases"][0]["iterations"] = 1
                        operation = explicit["templates"][0]["operations"][0]
                        explicit["templates"][0]["operations"] = [
                            dict(operation, id=f"read{i}") for i in range(4)
                        ]
                    reference = simulate(explicit)
                    document = memory_program(size, access=access, repeat=1)
                    document["templates"][0]["operations"][0]["repeat"] = 4
                    repeated = simulate(document)
                    self.assertEqual(repeated["accounting"]["work"], reference["accounting"]["work"])
                    self.assertEqual(repeated["cycles"], reference["cycles"])
                    for key, value in reference["memory_stats"].items():
                        if key.startswith(("bytes:", "hit_bytes:", "miss_bytes:", "atomic_updates")):
                            self.assertEqual(repeated["memory_stats"].get(key), value)
                    self.assertEqual(repeated["memory_stats"]["submitted_bytes"], 4 * size)
                    self.assertEqual(repeated["memory_stats"]["completed_bytes"], 4 * size)
                    self.assertEqual(
                        repeated["memory_stats"]["source_requests"],
                        reference["memory_stats"]["source_requests"],
                    )

    def test_independent_read_repetitions_match_expansion_under_cache_limits(self):
        from gtsim_region_model import Program
        from gtsim_region_runtime import Simulator

        for path in ("kvd", "l2"):
            for limit in (1, 3, 1000000):
                for warm in (0, 32, 128):
                    for mixed in (False, "dependent", "address-locks"):
                        with self.subTest(path=path, limit=limit, warm=warm, mixed=mixed):
                            hw = profile()
                            for prefix in ("kvd", "local_cache", "cache"):
                                for suffix in ("queue_depth", "inflight_requests"):
                                    hw.values[prefix + "_" + suffix] = str(limit)
                            doc = memory_program(256, repeat=1)
                            ops = doc["templates"][0]["operations"]
                            ops[0].update(ranges=[[0, 32], [64, 96]], path=path, repeat=7, request_bytes=32)
                            if mixed:
                                ops.extend(
                                    [
                                        dict(ops[0], id="overlap", ranges=[[16, 80]], repeat=3),
                                        dict(ops[0], id="disjoint", ranges=[[128, 160]], repeat=2),
                                        dict(
                                            ops[0],
                                            id="write",
                                            access="write",
                                            repeat=1,
                                            depends=(
                                                ["access", "overlap", "disjoint"]
                                                if mixed == "dependent"
                                                else []
                                            ),
                                        ),
                                        dict(
                                            ops[0],
                                            id="atomic",
                                            access="atomic_add",
                                            path="l2",
                                            repeat=2,
                                            depends=["write"],
                                        ),
                                    ]
                                )
                                doc["phases"][0]["regions"][0]["writes"] = ["data"]
                            explicit = copy.deepcopy(doc)
                            expanded, replacements = [], {}
                            for op in explicit["templates"][0]["operations"]:
                                dependencies = [p for d in op.get("depends", []) for p in replacements[d]]
                                names = []
                                for i in range(op.get("repeat", 1)):
                                    name = f"{op['id']}:{i}"
                                    expanded.append(dict(op, id=name, repeat=1, depends=dependencies))
                                    names.append(name)
                                    if op["access"] != "read":
                                        dependencies = [name]
                                replacements[op["id"]] = names
                            explicit["templates"][0]["operations"] = expanded
                            reports = []
                            for program, strategy in ((doc, "indexed"), (doc, "scan"), (explicit, "indexed")):
                                sim = Simulator(Program(program, hw), admission_strategy=strategy)
                                if warm:
                                    sim.memory.cache("KVD" if path == "kvd" else "L2", 0).fill(
                                        "data", [(0, warm)]
                                    )
                                reports.append(sim.run())
                            variants = ["scan", "expanded"]
                            if NATIVE:
                                from gtsim_region_native import cache_factory

                                sim = Simulator(Program(doc, hw), cache_factory=cache_factory(NATIVE))
                                if warm:
                                    sim.memory.cache("KVD" if path == "kvd" else "L2", 0).fill(
                                        "data", [(0, warm)]
                                    )
                                reports.append(sim.run())
                                variants.append("native")
                            for variant, result in zip(variants, reports[1:]):
                                self.assertAlmostEqual(
                                    result["cycles"], reports[0]["cycles"], places=6, msg=variant
                                )
                                self.assertEqual(
                                    result["accounting"]["work"], reports[0]["accounting"]["work"]
                                )
                                for key, value in reports[0]["memory_stats"].items():
                                    if (
                                        key.startswith("bytes:")
                                        or key.endswith((":hit_bytes", ":miss_bytes"))
                                        or key
                                        in (
                                            "source_requests",
                                            "submitted_bytes",
                                            "completed_bytes",
                                            "atomic_updates",
                                        )
                                    ):
                                        self.assertEqual(result["memory_stats"].get(key), value, key)
                                for key, value in reports[0]["physical_service_cycles"].items():
                                    self.assertAlmostEqual(
                                        result["physical_service_cycles"][key], value, places=6
                                    )

    def test_pending_read_repetitions_use_one_capacity_cursor(self):
        from gtsim_region_model import Program
        from gtsim_region_runtime import Simulator

        for count in (1000, 1000000):
            doc = memory_program(4, repeat=1)
            doc["templates"][0]["operations"][0]["repeat"] = count
            sim = Simulator(Program(doc, profile(kvd_queue_depth=2, kvd_inflight_requests=2)))
            sim.memory.cache("KVD", 0).fill("data", [(0, 4)])
            sim.settle()
            self.assertEqual(len(sim.jobs), 2)
            self.assertEqual(sim.memory.pending.count, 1)
            self.assertEqual(sim.memory.used["KVD", 0], 2)
            self.assertEqual(sim.memory.stats["source_requests"], count)

    def test_hit_paths_do_not_reserve_unvisited_cache_credits(self):
        from gtsim_region_model import Program
        from gtsim_region_runtime import Simulator

        for hit_level, inactive in (("KVD", ("cache", "local_cache")), ("L2", ("cache",)), ("LLC", ())):
            results = []
            for limit in (1, 128):
                hw = profile()
                for prefix in inactive:
                    hw.values[prefix + "_inflight_requests"] = str(limit)
                    hw.values[prefix + "_queue_depth"] = str(limit)
                sim = Simulator(Program(memory_program(16384, repeat=1), hw))
                sim.memory.cache(hit_level, 0).fill("data", [(0, 16384)])
                result = sim.run()
                self.assertEqual(result["memory_stats"].get("bytes:HBM:read", 0), 0)
                for prefix in inactive:
                    level = "LLC" if prefix == "cache" else "L2"
                    self.assertEqual(result["memory_stats"].get("peak_credits:" + str((level, 0)), 0), 0)
                results.append(result)
            self.assertEqual(results[0]["cycles"], results[1]["cycles"])
            self.assertEqual(results[0]["memory_stats"], results[1]["memory_stats"])

    def test_mixed_miss_charges_only_missing_bytes_downstream(self):
        from gtsim_region_model import Program
        from gtsim_region_runtime import Simulator

        sim = Simulator(Program(memory_program(1024, repeat=1), profile()))
        sim.memory.cache("KVD", 0).fill("data", [(0, 512)])
        sim.memory.cache("L2", 0).fill("data", [(512, 768)])
        sim.memory.cache("LLC", 0).fill("data", [(768, 896)])
        stats = sim.run()["memory_stats"]
        self.assertEqual(stats["bytes:HBM:read"], 128)
        self.assertEqual(stats["peak_credits:('KVD', 0)"], 8)
        self.assertEqual(stats["peak_credits:('L2', 0)"], 4)
        self.assertEqual(stats["peak_credits:('LLC', 0)"], 2)

    def test_relaxed_limits_are_stable_and_reported(self):
        doc = memory_program(65536, repeat=2, ctas=4)
        baseline = simulate(doc)
        hw = profile()
        for prefix in ("cache", "local_cache", "kvd"):
            for suffix in ("_inflight_requests", "_queue_depth"):
                hw.values[prefix + suffix] = str(int(hw.values[prefix + suffix]) * 10)
        enlarged = simulate(doc, hw)
        self.assertEqual(baseline["cycles"], enlarged["cycles"])
        self.assertEqual(baseline["memory_stats"], enlarged["memory_stats"])
        self.assertEqual(baseline["accounting"], enlarged["accounting"])
        self.assertEqual(baseline["memory_configuration"]["policy"], "relaxed")
        self.assertTrue(
            all(v["effective"] == 1000000 for v in baseline["memory_configuration"]["limits"].values())
        )

    def test_indexed_admission_matches_fifo_scan_with_mixed_capacity_and_lock_waits(self):
        from collections import Counter, deque
        import heapq
        from gtsim_region_admission import AdmissionQueue

        rng = random.Random(224)
        definitions = []
        for number in range(600):
            keys = tuple((r, rng.randrange(2)) for r in rng.sample("ABC", rng.randrange(1, 4)))
            definitions.append(
                dict(
                    number=number,
                    keys=keys,
                    credits=rng.randrange(1, 6),
                    address=rng.randrange(12),
                    duration=rng.randrange(1, 9),
                    arrival=rng.randrange(20),
                )
            )

        def run(indexed):
            memory = SimpleNamespace(used=Counter(), limits=dict(A=5, B=6, C=7))
            pending = AdmissionQueue(memory) if indexed else deque()
            owners = {}
            events = []
            accepted = []
            now = [0]
            sequence = [0]

            def blocker(request):
                return owners.get(request.address)

            memory.blocker = blocker

            def admit(request):
                owners[request.address] = request
                for key in request.keys:
                    memory.used[key] += request.credits
                if indexed:
                    pending.changed(request.keys)
                accepted.append((now[0], request.number))
                sequence[0] += 1
                heapq.heappush(events, (now[0] + request.duration, sequence[0], False, request))

            memory.admit_request = admit
            for definition in definitions:
                sequence[0] += 1
                heapq.heappush(
                    events, (definition["arrival"], sequence[0], True, SimpleNamespace(**definition))
                )
            while events:
                time, _, arrival, request = heapq.heappop(events)
                now[0] = time
                if arrival:
                    pending.append(request)
                else:
                    del owners[request.address]
                    for key in request.keys:
                        memory.used[key] -= request.credits
                    if indexed:
                        pending.changed(request.keys)
                        pending.unlocked(request)
                if indexed:
                    pending.pump()
                else:
                    for _ in range(len(pending)):
                        request = pending.popleft()
                        if (
                            any(memory.used[k] + request.credits > memory.limits[k[0]] for k in request.keys)
                            or blocker(request) is not None
                        ):
                            pending.append(request)
                        else:
                            admit(request)
            self.assertFalse(pending)
            return accepted

        self.assertEqual(run(False), run(True))

    @unittest.skipUnless(NATIVE, "native interval-cache library not provided")
    def test_native_matches_reference_cache_state_and_eviction_order(self):
        from gtsim_region_native import cache_factory

        native = cache_factory(NATIVE)(2048)
        reference = ByteCache(2048)
        rng = random.Random(751)
        for _ in range(5000):
            allocation = rng.randrange(3)
            ranges = [
                (lo, lo + rng.randrange(1, 97))
                for lo in sorted(rng.sample(range(0, 8192, 128), rng.randrange(1, 5)))
            ]
            operation = rng.randrange(4)
            if operation < 2:
                self.assertEqual(
                    reference.fill(allocation, ranges, bool(operation)),
                    native.fill(allocation, ranges, bool(operation)),
                )
            elif operation == 2:
                self.assertEqual(reference.probe(allocation, ranges), native.probe(allocation, ranges))
            else:
                reference.invalidate(allocation, ranges)
                native.invalidate(allocation, ranges)
            self.assertEqual(reference.used, native.used)
            self.assertEqual(reference.dirty_bytes(), native.dirty_bytes())
            self.assertEqual(list(reference.entries.items()), list(native.entries.items()))

    @unittest.skipUnless(NATIVE, "native interval-cache library not provided")
    def test_native_preserves_hierarchy_timing_traffic_and_atomic_locking(self):
        from gtsim_region_model import Program
        from gtsim_region_runtime import Simulator
        from gtsim_region_native import cache_factory

        for access in ("read", "atomic_add"):
            for size in (128, 1024, 4096):
                program = Program(
                    memory_program(size, access=access, repeat=3, ctas=4),
                    profile(cu_count=2, device_cache_bytes=2048, kvd_queue_depth=2),
                )
                reference_events = []
                native_events = []
                reference = Simulator(program, reference_events.append, admission_strategy="scan").run()
                native = Simulator(program, native_events.append, cache_factory=cache_factory(NATIVE)).run()
                self.assertEqual(reference, native)
                self.assertEqual(reference_events, native_events)

    def test_cache_index_preserves_exact_lru_dirty_and_eviction_results(self):
        class ReferenceStarts:
            def __init__(self):
                self.values = []

            def __bool__(self):
                return bool(self.values)

            def add(self, v):
                self.values.insert(bisect_left(self.values, v), v)

            def remove(self, v):
                self.values.remove(v)

            def floor(self, v):
                i = bisect_right(self.values, v) - 1
                return self.values[i] if i >= 0 else None

            def between(self, lo, hi, predecessor=False):
                i = bisect_left(self.values, lo)
                if predecessor and i and self.values[i - 1] < lo:
                    yield self.values[i - 1]
                yield from self.values[i : bisect_left(self.values, hi)]

        class ReferenceCache(ByteCache):
            def probe(self, allocation, ranges, dirty=False):
                missing = []
                for begin, end in ranges:
                    if dirty:
                        self.cut(allocation, begin)
                        self.cut(allocation, end)
                    values = self.starts.get(allocation)
                    cursor = begin
                    for start in values.between(begin, end, True) if values else ():
                        stop, _ = self.entries[allocation, start]
                        if stop > cursor:
                            if start > cursor:
                                missing.append((cursor, min(start, end)))
                            cursor = min(end, stop)
                            self.entries.move_to_end((allocation, start))
                            if dirty:
                                self.entries[allocation, start] = (stop, True)
                    if cursor < end:
                        missing.append((cursor, end))
                return missing

        optimized = ByteCache(4096)
        with patch.object(memory_module, "Starts", ReferenceStarts):
            reference = ReferenceCache(4096)
        rng = random.Random(49)
        for _ in range(5000):
            alloc = rng.randrange(2)
            lo = rng.randrange(8192)
            hi = lo + rng.randrange(1, 65)
            ranges = [(lo, hi)]
            choice = rng.randrange(4)
            if choice < 2:
                self.assertEqual(
                    optimized.fill(alloc, ranges, bool(choice)), reference.fill(alloc, ranges, bool(choice))
                )
            elif choice == 2:
                self.assertEqual(optimized.probe(alloc, ranges), reference.probe(alloc, ranges))
            else:
                optimized.invalidate(alloc, ranges)
                reference.invalidate(alloc, ranges)
            self.assertEqual(list(optimized.entries.items()), list(reference.entries.items()))
            self.assertEqual(optimized.used, reference.used)

    def test_request_geometry_controls_credits_without_changing_bytes(self):
        doc = memory_program(1024, repeat=1)
        doc["templates"][0]["operations"][0]["request_bytes"] = 512
        wide = simulate(doc, profile(kvd_queue_depth=2))
        del doc["templates"][0]["operations"][0]["request_bytes"]
        narrow = simulate(doc, profile(kvd_queue_depth=2))
        self.assertEqual(wide["memory_stats"]["source_requests"], 2)
        self.assertEqual(narrow["memory_stats"]["source_requests"], 8)
        self.assertEqual(wide["memory_stats"]["completed_bytes"], narrow["memory_stats"]["completed_bytes"])
        self.assertLess(wide["memory_stats"]["admission_chunks"], narrow["memory_stats"]["admission_chunks"])

    def test_memory_side_effect_must_be_declared(self):
        doc = memory_program(access="write", repeat=1)
        doc["phases"][0]["regions"][0]["writes"] = []
        with self.assertRaisesRegex(ValueError, "footprint"):
            simulate(doc)

    def test_dirty_eviction_is_bounded_by_incoming_effective_bytes(self):
        cache = ByteCache(64)
        cache.fill("old", [(0, 64)], dirty=True)
        self.assertEqual(cache.fill("new", [(0, 1)]), [("old", 0, 1)])
        self.assertEqual(cache.used, 64)
        self.assertEqual(cache.entries["old", 1], (64, True))

    def test_overlapping_writeback_versions_and_read_hazards(self):
        callbacks = []
        completed = []
        sim = SimpleNamespace(
            program=SimpleNamespace(profile=profile()), job=lambda *args, **kw: callbacks.append(args[5])
        )
        memory = Hierarchy(sim, 128)
        request = SimpleNamespace(cta=SimpleNamespace(cu=0), state=None)
        memory.writebacks(request, [("a", 0, 128)], lambda: completed.append("old"))
        memory.writebacks(request, [("a", 64, 192)], lambda: completed.append("new"))
        self.assertEqual(len(callbacks), 1)

        def reader():
            if not memory.await_writeback("a", [(64, 128)], reader):
                completed.append("read")

        reader()
        callbacks.pop(0)()
        self.assertEqual(completed, ["old"])
        self.assertEqual(len(callbacks), 1)
        callbacks.pop(0)()
        self.assertEqual(completed, ["old", "new", "read"])

    def test_writeback_capacity_is_a_separate_budget(self):
        doc = memory_program(128, access="write", repeat=1, ctas=3)
        doc["allocations"]["data"]["bytes"] = 384
        doc["templates"][0]["operations"][0]["shift"] = [128, 0, 0, 0, 0]
        doc["views"]["data"]["shift"] = [128, 0, 0, 0, 0]
        report = simulate(doc, profile(cu_count=3, device_cache_bytes=128, cache_writeback_bytes=128))
        stats = report["memory_stats"]
        self.assertLessEqual(stats["peak_writeback_reserved_bytes"], 128)
        self.assertEqual(stats["eviction_writeback_bytes"] + stats["final_writeback_bytes"], 384)

    def test_blocked_index_matches_sorted_set(self):
        rng = random.Random(1985)
        index = Starts()
        values = set()
        for _ in range(10000):
            value = rng.randrange(5000)
            if value not in values:
                index.add(value)
                values.add(value)
            else:
                index.remove(value)
                values.remove(value)
            lo = rng.randrange(5000)
            hi = lo + 200
            self.assertEqual(list(index.between(lo, hi)), sorted(v for v in values if lo <= v < hi))
            self.assertEqual(index.floor(lo), max((v for v in values if v <= lo), default=None))

    def test_exact_partial_hits_and_dirty_bytes(self):
        cache = ByteCache(64)
        self.assertEqual(cache.fill("a", [(0, 32)]), [])
        self.assertEqual(cache.probe("a", [(16, 48)]), [(32, 48)])
        cache.fill("a", [(16, 24)], dirty=True)
        dirty = sum(end - lo for (_, lo), (end, d) in cache.entries.items() if d)
        self.assertEqual(dirty, 8)
        self.assertEqual(cache.probe("b", [(0, 32)]), [(0, 32)])
        cache.invalidate("a", [(20, 28)])
        self.assertEqual(cache.probe("a", [(16, 32)]), [(20, 28)])
        self.assertEqual(cache.used, 24)

    def test_cache_random_against_byte_oracle_without_eviction(self):
        rng = random.Random(13)
        cache, oracle = ByteCache(4096), set()
        for _ in range(1000):
            lo = rng.randrange(500)
            hi = lo + rng.randrange(1, 30)
            missing = cache.probe("tensor", [(lo, hi)])
            self.assertEqual({x for a, b in missing for x in range(a, b)}, set(range(lo, hi)) - oracle)
            if rng.random() < 0.5:
                cache.fill("tensor", [(lo, hi)])
                oracle.update(range(lo, hi))
            else:
                cache.invalidate("tensor", [(lo, hi)])
                oracle.difference_update(range(lo, hi))
            self.assertEqual(cache.used, len(oracle))

    def test_cold_then_hot_and_capacity_eviction(self):
        result = simulate(memory_program())
        stats = result["memory_stats"]
        self.assertEqual(stats["bytes:HBM:read"], 1024)
        self.assertEqual(stats["KVD:hit_bytes"], 1024)
        self.assertEqual(stats["submitted_bytes"], stats["completed_bytes"])
        doc = memory_program(2048)
        small = simulate(doc, profile(kvd_bytes=512, local_cache_bytes=512, device_cache_bytes=512))
        # The second aggregate probe sees the retained 512-byte suffix. Host
        # fill batching must not replay misses on the prefix before this probe.
        self.assertEqual(small["memory_stats"]["bytes:HBM:read"], 4096 - 512)

    def test_byte_credits_not_one_request_per_tile(self):
        result = simulate(memory_program(1024, repeat=1, ctas=2), profile(cu_count=1, kvd_queue_depth=2))
        stats = result["memory_stats"]
        # Eight KVD windows plus four cold windows at each of L2 and LLC.
        self.assertEqual(stats["admission_chunks"], 16)
        self.assertEqual(stats["peak_credits:('KVD', 0)"], 2)
        self.assertEqual(stats["completed_bytes"], 2048)
        slower = simulate(memory_program(1024, repeat=1, ctas=2), profile(cu_count=1, kvd_queue_depth=1))
        self.assertGreater(slower["cycles"], result["cycles"])

    def test_atomic_conflicts_hold_until_write_ack_and_drain(self):
        events = []
        report = simulate(
            memory_program(128, access="atomic_add", repeat=1, ctas=2), profile(cu_count=2), events
        )
        stats = report["memory_stats"]
        self.assertEqual(stats["atomic_updates"], 64)
        self.assertEqual(stats["final_writeback_bytes"], 128)
        self.assertEqual(stats["bytes:HBM:read"], 128)
        self.assertGreater(report["drain_cycles"], 0)
        work = [e for e in events if e["event"] == "service_ready" and e.get("stage") == "memory:atomic"]
        self.assertEqual([e["cta"] for e in work], [0, 1])
        first_done = next(e["cycle"] for e in events if e["event"] == "complete" and e["cta"] == 0)
        self.assertGreaterEqual(work[1]["cycle"], first_done)

    def test_write_allocate_does_not_read_unwritten_bytes(self):
        report = simulate(memory_program(1024, access="write", repeat=1))
        stats = report["memory_stats"]
        self.assertEqual(stats.get("bytes:HBM:read", 0), 0)
        self.assertEqual(stats["final_writeback_bytes"], 1024)
        self.assertEqual(report["physical_service_cycles"]["device:HBM"], 1024 / (3200 * 1000 / 1300))

    def test_noc_equal_ce_and_directions_oldest_request(self):
        hw = profile()

        def job(cu, direction):
            return Job(100, {}, None, dict(cu=cu), (direction, 1))

        jobs = {0: job(0, "read"), 1: job(1, "read"), 2: job(0, "write"), 3: job(4, "read")}
        rates = fabric_rates(jobs, hw)
        self.assertEqual(rates[1], 0)  # Same CE/direction, younger request.
        self.assertEqual(rates[0], 256)
        self.assertEqual(rates[3], 256)
        self.assertEqual(rates[2], 1536)  # Redistributed unused read budgets.
        self.assertEqual(sum(rates.values()), 2048)


if __name__ == "__main__":
    unittest.main()
