"""Parameterized iteration readiness, independent of host expansion batches.

Blocked instances have no RegionState. Completed/launched iteration domains are
stored as interval sets; translated predecessor completions unlock exact domains
including holes and out-of-order results. Actual runnable work still needs live
service/cache state: this is not an approximation which samples independent jobs.
"""

from bisect import bisect_left
from collections import defaultdict
import heapq


def intersection(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) < min(b, d):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return result


def difference(left, right):
    result = []
    j = 0
    for start, stop in left:
        while j < len(right) and right[j][1] <= start:
            j += 1
        cursor, k = start, j
        while k < len(right) and right[k][0] < stop:
            lo, hi = right[k]
            if cursor < lo:
                result.append((cursor, min(lo, stop)))
            cursor = max(cursor, hi)
            k += 1
        if cursor < stop:
            result.append((cursor, stop))
    return result


class Intervals:
    def __init__(self):
        self.ranges = []

    def add(self, start, stop):
        ranges = self.ranges
        i = bisect_left(ranges, (start,))
        if i and ranges[i - 1][1] >= start:
            i -= 1
        j = i
        while j < len(ranges) and ranges[j][0] <= stop:
            start, stop = min(start, ranges[j][0]), max(stop, ranges[j][1])
            j += 1
        ranges[i:j] = [(start, stop)]


class Frontier:
    def __init__(self, phase, lanes):
        self.phase, self.lanes = phase, lanes
        self.positions = {r["id"]: i for i, r in enumerate(phase["regions"])}
        self.completed = 0
        self.total = phase["iterations"] * lanes * len(phase["regions"])
        self.done = {(lane, r["id"]): Intervals() for lane in range(lanes) for r in phase["regions"]}
        self.launched = {key: Intervals() for key in self.done}
        self.successors = defaultdict(set)
        for lane in range(lanes):
            for index, spec in enumerate(phase["regions"]):
                for dep in spec["depends"]:
                    parents = range(lanes) if dep["lanes"] == "all" else (lane,)
                    for parent in parents:
                        self.successors[parent, dep["region"]].add((lane, index))
        # Initial seeds include positive-distance dependencies. Thereafter only
        # completion of a direct predecessor can change an available domain.
        self.dirty = {(lane, i) for lane in range(lanes) for i in range(len(phase["regions"]))}

    def finish(self, state):
        self.done[state.lane, state.spec["id"]].add(state.iteration, state.iteration + 1)
        self.completed += 1
        self.dirty.update(self.successors.get((state.lane, state.spec["id"]), ()))

    def available(self, lane, spec):
        count = self.phase["iterations"]
        ready = [(0, count)]
        for dep in spec["depends"]:
            distance = dep["distance"]
            lanes = range(self.lanes) if dep["lanes"] == "all" else (lane,)
            for parent_lane in lanes:
                # Negative predecessor indices are the protocol's explicit
                # initial=ready seed, not completion of an absent real result.
                completed = [(0, min(count, distance))] if distance else []
                completed += [
                    (a + distance, min(count, b + distance))
                    for a, b in self.done[parent_lane, dep["region"]].ranges
                    if a + distance < count
                ]
                ready = intersection(ready, completed)
                if not ready:
                    return []
        return difference(ready, self.launched[lane, spec["id"]].ranges)

    def ready_instances(self):
        """Drain ALL currently ready domains at the same simulated timestamp.

        window is a host chunk size here. Chunks never yield to latency timers
        or cache lookups; changing it cannot change same-time submission order.
        Ordering is lane/iteration/declaration order, independent of chunk size.
        """
        streams = []
        batch = self.phase["window"]

        def instances(lane, index, ranges):
            for start, stop in ranges:
                for chunk in range(start, stop, batch):
                    for iteration in range(chunk, min(stop, chunk + batch)):
                        yield lane, iteration, index

        dirty, self.dirty = self.dirty, set()
        for lane, index in sorted(dirty):
            spec = self.phase["regions"][index]
            ranges = self.available(lane, spec)
            if ranges:
                for start, stop in ranges:
                    self.launched[lane, spec["id"]].add(start, stop)
                streams.append(instances(lane, index, ranges))
        yield from heapq.merge(*streams)
