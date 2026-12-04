"""Event-driven fluid regions with parameterized dependency-ready loop domains.

Resource work is measured in exclusive service cycles at the profile's rate.
Jobs receive max-min fair fractions of their isolated speed, constrained by every
physical resource they use. Latency timers hold no bandwidth or compute budget.
"""

from dataclasses import dataclass, field
from collections import defaultdict
import heapq
import math

from gtsim_region_model import require


def fair_rates(demands):
    """Progressive filling over normalized demands; deterministic job insertion order.

    demands[job][resource] = budget used at the job's isolated speed, in [0,1].
    Each nonempty job has at least one demand of 1. No per-dtype virtual pools.
    """
    # Disconnected CU/resource components cannot affect each other's allocation.
    # Solve each component independently instead of repeatedly scanning every CU
    # while one busy resource saturates in progressive filling.
    coupled = {r for work in demands.values() if len(work) > 1 for r in work}
    simple = defaultdict(list)
    remaining = {}
    result = {}
    for key, work in demands.items():
        if len(work) == 1 and not coupled.intersection(work):
            simple[next(iter(work))].append(key)
        else:
            remaining[key] = work
    for keys in simple.values():
        for key in keys:
            result[key] = 1.0 / len(keys)
    demands = remaining
    owners, parent = {}, {key: key for key in demands}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for key, work in demands.items():
        for resource in work:
            if resource in owners:
                parent[root(key)] = root(owners[resource])
            else:
                owners[resource] = key
    groups = defaultdict(dict)
    for key, work in demands.items():
        groups[root(key)][key] = work
    for group in groups.values():
        result.update(fill_rates(group))
    return result


def fill_rates(demands):
    rates = dict.fromkeys(demands, 0.0)
    free = list(demands)
    residual = defaultdict(lambda: 1.0)
    while free:
        slopes = defaultdict(float)
        for key in free:
            for resource, demand in demands[key].items():
                slopes[resource] += demand
        step = min(max(0.0, residual[r]) / slope for r, slope in slopes.items())
        for key in free:
            rates[key] += step
        saturated = set()
        for resource, slope in slopes.items():
            residual[resource] -= step * slope
            if residual[resource] <= 1e-12:
                saturated.add(resource)
        next_free = [key for key in free if not saturated.intersection(demands[key])]
        require(len(next_free) < len(free), "resource allocation did not converge")
        free = next_free
    return rates


@dataclass
class RegionState:
    lane: int
    iteration: int
    spec: dict
    started: bool = False
    done: bool = False
    started_ops: set = field(default_factory=set)
    done_ops: set = field(default_factory=set)
    bulk_started: bool = False
    phase: int = 0  # Stable identity for background work after the CTA advances.
    operations_dirty: bool = True


class CTA:
    def __init__(self, number, cu, program):
        self.number, self.cu, self.program = number, cu, program
        self.phase = 0
        self.states = {}
        self.base = [0] * program.lanes
        self.next_iteration = [0] * program.lanes
        self.completed_prefix = [0] * program.lanes
        self.done = False
        self.frontier = None

    def refresh_frontier(self, phase):
        from gtsim_region_frontier import Frontier

        changed = self.frontier is None
        if changed:
            self.frontier = Frontier(phase, self.program.lanes)
        for key, state in list(self.states.items()):
            if state.done:
                self.frontier.finish(state)
                del self.states[key]
                changed = True
        if not changed:
            return False  # Readiness domains change only on predecessor completion.
        for lane, iteration, index in self.frontier.ready_instances():
            spec = phase["regions"][index]
            self.states[lane, iteration, spec["id"]] = RegionState(lane, iteration, spec, phase=self.phase)
            changed = True
        return changed

    def refresh(self):
        """Use completion domains, or an explicitly bounded semantic schedule."""
        changed = False
        while self.phase < len(self.program.phases):
            phase = self.program.phases[self.phase]
            count, window = phase["iterations"], phase["window"]
            if phase.get("window_kind", "semantic") == "software":
                changed |= self.refresh_frontier(phase)
                if self.frontier.completed < self.frontier.total:
                    return changed
                self.frontier = None
                self.phase += 1
                self.base = [0] * self.program.lanes
                self.next_iteration = [0] * self.program.lanes
                self.completed_prefix = [0] * self.program.lanes
                changed = True
                continue
            for lane in range(self.program.lanes):
                while self.base[lane] < self.next_iteration[lane]:
                    # Completion is monotone until this iteration retires.
                    # Remember its completed declaration-order prefix instead
                    # of rebuilding and checking every key on every event.
                    regions = phase["regions"]
                    cursor = self.completed_prefix[lane]
                    while cursor < len(regions):
                        if not self.states[lane, self.base[lane], regions[cursor]["id"]].done:
                            break
                        cursor += 1
                    self.completed_prefix[lane] = cursor
                    if cursor < len(regions):
                        break
                    for spec in regions:
                        del self.states[lane, self.base[lane], spec["id"]]
                    self.base[lane] += 1
                    self.completed_prefix[lane] = 0
                    changed = True
                end = min(count, self.base[lane] + window)
                for iteration in range(self.next_iteration[lane], end):
                    for spec in phase["regions"]:
                        self.states[lane, iteration, spec["id"]] = RegionState(
                            lane, iteration, spec, phase=self.phase
                        )
                    changed = True
                self.next_iteration[lane] = end
            if any(base < count for base in self.base):
                return changed
            # A phase boundary is an explicit CTA-wide barrier in this protocol.
            self.phase += 1
            self.base = [0] * self.program.lanes
            self.next_iteration = [0] * self.program.lanes
            self.completed_prefix = [0] * self.program.lanes
            changed = True
        self.done = True
        return changed

    def ready(self, state):
        if self.frontier is not None:
            return True  # Only dependency-ready instances are materialized.
        for dep in state.spec["depends"]:
            iteration = state.iteration - dep["distance"]
            lanes = range(self.program.lanes) if dep["lanes"] == "all" else (state.lane,)
            for lane in lanes:
                if iteration < self.base[lane]:
                    continue  # Retired iterations and explicit negative-index seeds.
                predecessor = self.states.get((lane, iteration, dep["region"]))
                if predecessor is None or not predecessor.done:
                    return False
        return True

    def active_states(self):
        if self.frontier is None:
            return self.states.values()
        positions = self.frontier.positions
        return sorted(self.states.values(), key=lambda s: (s.lane, s.iteration, positions[s.spec["id"]]))


@dataclass
class Job:
    remaining: float
    demand: dict
    callback: object
    identity: dict
    fabric: object = None


class Simulator:
    def __init__(
        self,
        program,
        trace=None,
        trace_ctas=None,
        progress=None,
        event_strategy="components",
        cache_factory=None,
        admission_strategy="indexed",
    ):
        from gtsim_region_events import ServiceEvents

        require(event_strategy in ("components", "scan"), "unknown service event strategy")
        self.model = program.profile.model
        self.cache_factory = cache_factory
        require(admission_strategy in ("indexed", "scan"), "unknown admission strategy")
        self.admission_strategy = admission_strategy
        self.service_events = ServiceEvents(self) if event_strategy == "components" else None
        self.program, self.trace = program, trace
        program.summary()  # Validate every specialized domain before executing.
        self.trace_ctas = None if trace_ctas is None else set(trace_ctas)
        self.progress = progress
        self.completed_ctas = 0
        self.time = 0.0
        self.sequence = 0
        self.next_cta = 0
        self.next_cu = 0
        self.ctas = {}
        self.cu_counts = [0] * program.profile.count("cu_count")
        self.cu_budgets = [defaultdict(int) for _ in self.cu_counts]
        self.jobs = {}
        self.timers = []
        self.service = defaultdict(float)
        self.completed_regions = 0
        self.events = 0
        self.peak = dict(ctas=0, regions=0, jobs=0, timers=0)
        self.dynamic_service = defaultdict(float)
        self.compute_end = None
        self.dirty_ctas = set()
        self.active_regions = 0
        self.memory = None
        if program.document["memory_model"] == "effective-byte-hierarchy":
            from gtsim_region_memory import Hierarchy

            self.memory = Hierarchy(self, program.document["request_quantum_bytes"])

    def identity(self, cta, state):
        template = cta.program.templates[state.spec["template"]]
        return dict(
            cta=cta.number,
            cu=cta.cu,
            phase=state.phase,
            lane=state.lane,
            iteration=state.iteration,
            region=state.spec["id"],
            template=template.name,
            view=template.view,
        )

    def emit(self, event, identity, **values):
        if self.trace and (self.trace_ctas is None or identity["cta"] in self.trace_ctas):
            self.trace(dict(model=self.model, event=event, cycle=self.time, **identity, **values))

    def timer(self, delay, callback):
        self.sequence += 1
        heapq.heappush(self.timers, (self.time + delay, self.sequence, callback))

    def bind(self, work, cu, unique):
        result = {}
        for resource, amount in work.items():
            scope, name = resource.split(":", 1)
            if scope == "cu":
                resource = f"cu{cu}:{name}"
            elif scope == "ce":
                resource = f"ce{cu // self.program.profile.count('cus_per_local_cache')}:{name}"
            elif scope == "private":
                resource = f"private{unique}:{name}"
            result[resource] = amount
        return result

    def job(self, cta, state, work, tail, stage, callback, dynamic=False, fabric=None):
        self.sequence += 1
        key = self.sequence
        identity = dict(self.identity(cta, state), stage=stage)
        work = self.bind(work, cta.cu, key)
        if dynamic:
            for resource, amount in work.items():
                self.dynamic_service[resource] += amount
        self.emit("service_ready", identity, work_cycles=work)

        def service_complete():
            self.emit("service_complete", identity, result_delay=tail)
            self.timer(tail, callback)

        duration = max(work.values(), default=0)
        if duration:
            self.jobs[key] = Job(
                duration,
                {r: w / duration for r, w in work.items()},
                service_complete,
                identity,
                (fabric[0], fabric[1] / duration) if fabric else None,
            )
            if self.service_events:
                self.service_events.add(key)
        else:
            service_complete()

    def finish_region(self, cta, state):
        state.done = True
        self.dirty_ctas.add(cta.number)
        self.completed_regions += 1
        self.emit(
            "complete", self.identity(cta, state), reads=state.spec["reads"], writes=state.spec["writes"]
        )

    def progress_region(self, cta, state):
        if state.done or not state.operations_dirty:
            return False
        template = cta.program.templates[state.spec["template"]]
        changed = False
        if not state.started:
            if not cta.ready(state):
                return False
            state.started = True
            self.emit("ready", self.identity(cta, state), depends=state.spec["depends"])
            changed = True
        # Once started, only this region's own operation completions can
        # unlock another operation. Other work in the CTA cannot change it.
        state.operations_dirty = False
        for op in template.operations:
            if op.name not in state.started_ops and set(op.depends) <= state.done_ops:
                state.started_ops.add(op.name)
                self.emit("operation_ready", self.identity(cta, state), operation=op.name)

                def callback(name=op.name, state=state, cta=cta):
                    state.done_ops.add(name)
                    state.operations_dirty = True
                    self.emit("operation_complete", self.identity(cta, state), operation=name)
                    self.dirty_ctas.add(cta.number)

                if op.memory:
                    self.memory.submit(cta, state, op.memory, callback)
                else:
                    self.job(cta, state, op.service, op.tail, "first:" + op.name, callback)
                changed = True
        if len(state.done_ops) == len(template.operations) and not state.bulk_started:
            state.bulk_started = True
            self.job(
                cta,
                state,
                template.bulk,
                template.drain,
                "steady",
                lambda cta=cta, state=state: self.finish_region(cta, state),
            )
            changed = True
        return changed

    def admit(self):
        changed = False
        count = len(self.cu_counts)
        while self.next_cta < self.program.ctas:
            program = self.program.program_for(self.next_cta)
            charge = dict(
                warps=program.cta["warps"],
                registers=program.register_budget["charged_bytes"],
                tsm=program.cta["tsm_bytes"],
            )
            capacity = dict(
                registers=self.program.profile.count("register_bytes_per_cu"),
                tsm=self.program.profile.count("shared_bytes_per_cu"),
            )
            if self.program.profile.basic:
                charge.pop("warps")
            else:
                capacity["warps"] = self.program.profile.count("warp_slots_per_cu")
            candidates = ((self.next_cu + offset) % count for offset in range(count))
            chosen = next(
                (
                    cu
                    for cu in candidates
                    if (
                        self.program.profile.basic
                        or self.cu_counts[cu] < self.program.profile.count("max_blocks_per_cu")
                    )
                    and all(self.cu_budgets[cu][k] + n <= capacity[k] for k, n in charge.items())
                ),
                None,
            )
            if chosen is None:
                break
            cta = CTA(self.next_cta, chosen, program)
            cta.charge = charge
            for key, amount in charge.items():
                self.cu_budgets[chosen][key] += amount
            self.ctas[cta.number] = cta
            self.dirty_ctas.add(cta.number)
            self.cu_counts[chosen] += 1
            self.next_cta += 1
            self.next_cu = (chosen + 1) % count
            self.emit("cta_admit", dict(cta=cta.number, cu=chosen))
            changed = True
        return changed

    def settle(self):
        """Close zero-time transitions before selecting the next future event."""
        changed = True
        while changed:
            changed = False
            while self.timers and self.timers[0][0] <= self.time:
                _, _, callback = heapq.heappop(self.timers)
                callback()
                changed = True
            dirty = sorted(self.dirty_ctas)
            self.dirty_ctas.clear()
            for number in dirty:
                cta = self.ctas[number]
                before = len(cta.states)
                changed |= cta.refresh()
                self.active_regions += len(cta.states) - before
                if cta.done:
                    self.emit("cta_complete", dict(cta=number, cu=cta.cu))
                    del self.ctas[number]
                    self.cu_counts[cta.cu] -= 1
                    for key, amount in cta.charge.items():
                        self.cu_budgets[cta.cu][key] -= amount
                    self.completed_ctas += 1
                    if self.progress:
                        self.progress(self.completed_ctas, self.time, self.events)
                    changed = True
                else:
                    for state in cta.active_states():
                        changed |= self.progress_region(cta, state)
            changed |= self.admit()
            self.peak["ctas"] = max(self.peak["ctas"], len(self.ctas))
            self.peak["regions"] = max(self.peak["regions"], self.active_regions)
            self.peak["jobs"] = max(self.peak["jobs"], len(self.jobs))
            self.peak["timers"] = max(self.peak["timers"], len(self.timers))

    def run(self):
        while True:
            self.settle()
            if not self.ctas and self.next_cta == self.program.ctas:
                if self.compute_end is None:
                    self.compute_end = self.time
                    if self.memory:
                        self.memory.drain()
                if not self.jobs and not self.timers:
                    break
            if self.service_events:
                target = min(self.service_events.next_time(), self.timers[0][0] if self.timers else math.inf)
                require(
                    math.isfinite(target) and target > self.time,
                    "region program deadlock or invalid event time",
                )
                self.time = target
                self.service_events.finish()
                self.events += 1
                continue
            rates = fair_rates({key: job.demand for key, job in self.jobs.items() if not job.fabric})
            if self.memory:
                from gtsim_region_memory import fabric_rates

                rates.update(
                    fabric_rates(
                        {key: job for key, job in self.jobs.items() if job.fabric}, self.program.profile
                    )
                )
            times = {
                key: job.remaining / rates[key] if rates[key] else math.inf for key, job in self.jobs.items()
            }
            next_job = min(times.values(), default=math.inf)
            next_timer = self.timers[0][0] - self.time if self.timers else math.inf
            dt = min(next_job, next_timer)
            require(math.isfinite(dt) and dt > 0, "region program deadlock or invalid event time")
            # Round event time upward to the next representable timestamp. This
            # delays an event by at most an ULP instead of dropping a tiny unpaid
            # service remainder or completing a request early with an epsilon.
            target = self.time + dt
            if target <= self.time or target - self.time < dt:
                target = math.nextafter(target, math.inf)
            dt = target - self.time
            finished = []
            # Complete exact minima together. Do not use an absolute early-finish
            # epsilon: that would erase small requests and their remaining work.
            for key, job in self.jobs.items():
                if not rates[key]:
                    continue
                amount = job.remaining if times[key] <= dt else min(job.remaining, dt * rates[key])
                for resource, demand in job.demand.items():
                    served = demand * amount
                    if not resource.startswith("private"):
                        self.service[resource] += served
                if self.trace and (self.trace_ctas is None or job.identity["cta"] in self.trace_ctas):
                    self.emit(
                        "service",
                        job.identity,
                        end=self.time + dt,
                        speed=rates[key],
                        work_cycles={r: d * amount for r, d in job.demand.items()},
                    )
                job.remaining -= amount
                if job.remaining <= 0:
                    finished.append(key)
            previous = self.time
            self.time = target
            require(self.time > previous, "time resolution exhausted; rescale input")
            for key in finished:
                self.jobs.pop(key).callback()
            self.events += 1
        expected = self.program.summary()
        require(self.completed_regions == expected["regions"], "region completion count mismatch")
        # Independent accounting catches dropped/duplicated service in the scheduler.
        actual = defaultdict(float)
        for resource, value in self.service.items():
            scope, name = resource.split(":", 1)
            scope = "device" if scope == "device" else "cu" if scope.startswith("cu") else "ce"
            actual[f"{scope}:{name}"] += value
        requested = defaultdict(float, expected["physical_service_cycles"])
        for resource, value in self.dynamic_service.items():
            scope, name = resource.split(":", 1)
            scope = "device" if scope == "device" else "cu" if scope.startswith("cu") else "ce"
            requested[f"{scope}:{name}"] += value
        # Compare full positive totals. Subtracting two large dynamic totals
        # before comparing a zero static budget magnifies rounding cancellation.
        for resource in actual.keys() | requested.keys():
            require(
                math.isclose(
                    actual[resource],
                    requested[resource],
                    rel_tol=1e-8,
                    abs_tol=1e-8,
                ),
                f"service conservation failed: {resource}",
            )
        return dict(
            model=self.model,
            cycles=self.time,
            compute_cycles=self.compute_end,
            drain_cycles=self.time - self.compute_end,
            memory_stats=dict(self.memory.stats) if self.memory else {},
            memory_configuration=dict(
                profile=str(self.program.profile.path),
                profile_sha256=self.program.profile.sha256,
                policy="unlimited"
                if self.program.profile.basic
                else self.program.profile.values.get("memory_concurrency_policy", "finite"),
                limits=self.program.profile.memory_limits(),
                source="ISSUE 13: no request/queue credits"
                if self.program.profile.basic
                else "selected profile; request limits are uncalibrated scenario assumptions",
            ),
            microseconds=self.time / self.program.profile.rate("core_frequency_mhz"),
            completed_regions=self.completed_regions,
            events=self.events,
            peak_active=self.peak,
            physical_service_cycles=dict(self.service),
            accounting=expected,
            timing_boundary="all CTA regions, explicit writes and result-delay timers completed",
        )

    def drain_service(self, size):
        """Bound final dirty writeback by the configured byte window."""
        profile = self.program.profile
        window = size if profile.basic else profile.count("cache_writeback_bytes")
        rate = profile.rate("dram_bandwidth_gbps") * 1000 / profile.rate("core_frequency_mhz")

        def next_chunk(remaining):
            if not remaining:
                return
            amount = min(window, remaining)
            duration = amount / rate
            self.sequence += 1
            key = self.sequence
            self.dynamic_service["device:HBM"] += duration
            self.jobs[key] = Job(
                duration,
                {"device:HBM": 1.0},
                lambda: self.timer(
                    profile.latency("dram_latency_cycles"), lambda: next_chunk(remaining - amount)
                ),
                dict(cta=-1, cu=0, stage="kernel_drain"),
            )
            if self.service_events:
                self.service_events.add(key)

        next_chunk(size)
