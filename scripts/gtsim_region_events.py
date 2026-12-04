"""Lazy service clocks for independently contended resource components.

Only a component whose membership changes or whose next job finishes is
advanced. Unrelated timer events do not rescan/reprice all resident work.
"""

import heapq
import math
from collections import defaultdict


class ServiceEvents:
    def __init__(self, sim):
        self.sim = sim
        self.groups = {}
        self.resources = {}
        self.dirty = set()
        self.added = set()
        self.heap = []
        self.sequence = 0

    def keys(self, job):
        # NoC arbitration couples all active CE/direction queues, including
        # jobs currently receiving zero bandwidth.
        return ("@fabric",) if job.fabric else tuple(job.demand)

    def add(self, key):
        self.added.add(key)
        for resource in self.keys(self.sim.jobs[key]):
            if resource in self.resources:
                self.dirty.add(self.resources[resource])

    def advance(self, group, now):
        start, members, rates, _ = group
        elapsed = now - start
        if elapsed <= 0:
            return
        for key in members:
            job = self.sim.jobs.get(key)
            rate = rates[key]
            if job is None or not rate:
                continue
            amount = min(job.remaining, elapsed * rate)
            # A rounded-up due time pays the complete service remainder.
            if job.remaining / rate <= elapsed:
                amount = job.remaining
            for resource, demand in job.demand.items():
                if not resource.startswith("private"):
                    self.sim.service[resource] += demand * amount
            if self.sim.trace and (self.sim.trace_ctas is None or job.identity["cta"] in self.sim.trace_ctas):
                self.sim.trace(
                    dict(
                        model=self.sim.model,
                        event="service",
                        cycle=start,
                        **job.identity,
                        end=now,
                        speed=rate,
                        work_cycles={r: d * amount for r, d in job.demand.items()}
                    )
                )
            job.remaining -= amount
        group[0] = now

    def flush(self):
        from gtsim_region_runtime import fair_rates
        from gtsim_region_memory import fabric_rates

        if not self.added and not self.dirty:
            return
        pending = set(self.added)
        self.added.clear()
        # Newly added work can bridge several formerly independent groups.
        for key in pending:
            for resource in self.keys(self.sim.jobs[key]):
                if resource in self.resources:
                    self.dirty.add(self.resources[resource])
        for gid in self.dirty:
            group = self.groups.pop(gid)
            self.advance(group, self.sim.time)
            pending.update(k for k in group[1] if k in self.sim.jobs)
            for resource in group[3]:
                del self.resources[resource]
        self.dirty.clear()
        # Rebuild only affected connected components. Completion may separate a
        # multi-resource component, so retaining its old grouping is insufficient.
        by_resource = defaultdict(list)
        for key in pending:
            for resource in self.keys(self.sim.jobs[key]):
                by_resource[resource].append(key)
        while pending:
            stack = [min(pending)]
            members = set()
            resources = set()
            while stack:
                key = stack.pop()
                if key not in pending:
                    continue
                pending.remove(key)
                members.add(key)
                for resource in self.keys(self.sim.jobs[key]):
                    if resource not in resources:
                        resources.add(resource)
                        stack.extend(by_resource[resource])
            ordered = sorted(members)
            jobs = {k: self.sim.jobs[k] for k in ordered}
            rates = (
                fabric_rates(jobs, self.sim.program.profile)
                if "@fabric" in resources
                else fair_rates({k: j.demand for k, j in jobs.items()})
            )
            duration = min(j.remaining / rates[k] if rates[k] else math.inf for k, j in jobs.items())
            target = self.sim.time + duration
            if target <= self.sim.time or target - self.sim.time < duration:
                target = math.nextafter(target, math.inf)
            self.sequence += 1
            gid = self.sequence
            self.groups[gid] = [self.sim.time, ordered, rates, resources]
            self.resources.update((r, gid) for r in resources)
            heapq.heappush(self.heap, (target, gid))
        # Bound stale scheduled events when many arrivals reprice one resource.
        if len(self.heap) > 4 * len(self.groups) + 64:
            self.heap = [(t, g) for t, g in self.heap if g in self.groups]
            heapq.heapify(self.heap)

    def next_time(self):
        self.flush()
        while self.heap and self.heap[0][1] not in self.groups:
            heapq.heappop(self.heap)
        return self.heap[0][0] if self.heap else math.inf

    def finish(self):
        finished = []
        while self.heap and self.heap[0][0] <= self.sim.time:
            _, gid = heapq.heappop(self.heap)
            if gid not in self.groups:
                continue
            group = self.groups[gid]
            self.advance(group, self.sim.time)
            finished.extend(k for k in group[1] if self.sim.jobs[k].remaining <= 0)
            self.dirty.add(gid)
        callbacks = [self.sim.jobs.pop(k).callback for k in sorted(finished)]
        for callback in callbacks:
            callback()
