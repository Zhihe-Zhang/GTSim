"""Effective-byte cache hierarchy for region events (no cache-line rounding).

Admission credits are explicit byte windows derived from the profile's request
limits and a declared request quantum. A tile consumes ceil(bytes/quantum)
credits; it is never silently treated as one hardware request.
"""

from bisect import bisect_left, bisect_right
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass

from gtsim_region_model import require


def union(ranges):
    result = []
    for start, end in sorted((start, end) for start, end in ranges):
        require(0 <= start < end, "invalid effective byte range")
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(result[-1][1], end))
        else:
            result.append((start, end))
    return result


class ByteRanges(tuple):
    """Immutable request geometry with reusable byte count/native encoding."""

    def __new__(cls, ranges):
        if isinstance(ranges, cls):
            return ranges
        result = super().__new__(cls, ranges)
        result.nbytes = sum(end - start for start, end in result)
        return result


def byte_count(ranges):
    return ranges.nbytes if isinstance(ranges, ByteRanges) else sum(end - start for start, end in ranges)


def overlaps(first, second):
    # Inputs are sorted interval sequences. Disjoint envelopes are common in
    # chunk proofs and need no interval-by-interval scan.
    if not first or not second or first[-1][1] <= second[0][0] or second[-1][1] <= first[0][0]:
        return False
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        if a < d and c < b:
            return True
        if b <= c:
            i += 1
        else:
            j += 1
    return False


class Starts:
    """Sorted blocked index: bounded list shifts instead of O(cache-size) inserts.

    Block size affects host work only, never cache capacity or modeled traffic.
    """

    def __init__(self):
        self.blocks = []
        self.maxima = []

    def __bool__(self):
        return bool(self.blocks)

    def add(self, value):
        if not self.blocks:
            self.blocks = [[value]]
            self.maxima = [value]
            return
        i = min(bisect_left(self.maxima, value), len(self.blocks) - 1)
        block = self.blocks[i]
        block.insert(bisect_left(block, value), value)
        self.maxima[i] = block[-1]
        if len(block) > 512:
            self.blocks[i : i + 1] = [block[:256], block[256:]]
            self.maxima[i : i + 1] = [block[255], block[-1]]

    def remove(self, value):
        i = bisect_left(self.maxima, value)
        block = self.blocks[i]
        j = bisect_left(block, value)
        require(j < len(block) and block[j] == value, "cache interval index mismatch")
        block.pop(j)
        if not block:
            self.blocks.pop(i)
            self.maxima.pop(i)
            return
        self.maxima[i] = block[-1]
        if len(block) < 128 and i + 1 < len(self.blocks) and len(block) + len(self.blocks[i + 1]) <= 512:
            block.extend(self.blocks.pop(i + 1))
            self.maxima.pop(i + 1)
            self.maxima[i] = block[-1]

    def floor(self, value):
        if not self.blocks:
            return None
        i = min(bisect_left(self.maxima, value), len(self.blocks) - 1)
        j = bisect_right(self.blocks[i], value) - 1
        return self.blocks[i][j] if j >= 0 else self.blocks[i - 1][-1] if i else None

    def between(self, begin, end, predecessor=False):
        if not self.blocks:
            return
        i = bisect_left(self.maxima, begin)
        if predecessor:
            before = self.floor(begin)
            if before is not None and before < begin:
                yield before
        while i < len(self.blocks):
            block = self.blocks[i]
            j = bisect_left(block, begin)
            for value in block[j:]:
                if value >= end:
                    return
                yield value
            i += 1


def split_bytes(ranges, limit):
    """Lazy bounded chunks, preserving holes without materializing byte addresses."""
    chunk, size = [], 0
    for start, end in ranges:
        while start < end:
            stop = min(end, start + limit - size)
            chunk.append((start, stop))
            size += stop - start
            start = stop
            if size == limit:
                yield ByteRanges(chunk)
                chunk, size = [], 0
    if chunk:
        yield ByteRanges(chunk)


class ByteCache:
    """Disjoint interval index + exact effective-byte LRU, including dirty ranges."""

    def __init__(self, capacity):
        self.capacity, self.used = capacity, 0
        self.starts = defaultdict(Starts)
        self.entries = OrderedDict()  # (allocation, start) -> (end, dirty)

    def remove(self, key):
        end, dirty = self.entries.pop(key)
        allocation, start = key
        values = self.starts[allocation]
        values.remove(start)
        if not values:
            del self.starts[allocation]
        self.used -= end - start
        return allocation, start, end, dirty

    def dirty_bytes(self):
        return sum(end - start for (_, start), (end, dirty) in self.entries.items() if dirty)

    def insert(self, allocation, start, end, dirty=False):
        values = self.starts[allocation]
        values.add(start)
        self.entries[allocation, start] = (end, dirty)
        self.used += end - start

    def cut(self, allocation, address):
        values = self.starts.get(allocation)
        start = values.floor(address) if values else None
        if start is not None:
            end, dirty = self.entries[allocation, start]
            if start < address < end:
                self.remove((allocation, start))
                self.insert(allocation, start, address, dirty)
                self.insert(allocation, address, end, dirty)

    def probe(self, allocation, ranges, dirty=False):
        if allocation not in self.starts:
            return list(ranges)
        missing = []
        for begin, end in ranges:
            key = (allocation, begin)
            exact = self.entries.get(key)
            if exact is not None and (exact[0] == end or (not dirty and exact[0] > end)):
                self.entries.move_to_end(key)
                if dirty:
                    self.entries[key] = (exact[0], True)
                continue
            if dirty:
                self.cut(allocation, begin)
                self.cut(allocation, end)
            values = self.starts.get(allocation)
            cursor = begin
            for start in values.between(begin, end, True) if values else ():
                stop, old_dirty = self.entries[allocation, start]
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

    def fill(self, allocation, ranges, dirty=False):
        evicted = []
        # Already-present bytes may have arrived through a concurrent miss.
        for begin, end in self.probe(allocation, ranges, dirty):
            require(end - begin <= self.capacity, "cache fill exceeds bounded admission window")
            while self.used + end - begin > self.capacity:
                needed = self.used + end - begin - self.capacity
                alloc, lo, hi, was_dirty = self.remove(next(iter(self.entries)))
                # Effective-byte replacement evicts only the required prefix.
                # Keep the remainder at its previous (oldest) LRU position.
                stop = min(hi, lo + needed)
                if stop < hi:
                    self.insert(alloc, stop, hi, was_dirty)
                    self.entries.move_to_end((alloc, stop), last=False)
                if was_dirty:
                    evicted.append((alloc, lo, stop))
            self.insert(allocation, begin, end, dirty)
        return evicted

    def invalidate(self, allocation, ranges):
        if allocation not in self.starts:
            return
        for begin, end in ranges:
            self.cut(allocation, begin)
            self.cut(allocation, end)
            values = self.starts.get(allocation)
            keys = [(allocation, start) for start in values.between(begin, end)] if values else []
            for key in keys:
                self.remove(key)


@dataclass
class Stage:
    """Admission to one actually visited cache, after the parent owns its address lock."""

    keys: tuple
    credits: int
    action: object
    remaining: int = 1


@dataclass
class Request:
    cta: object
    state: object
    operation: object
    allocation: str
    ranges: list
    callback: object
    chunk: list = None
    credits: int = 0
    locked: bool = False
    started: float = 0
    quantum: int = 0
    keys: tuple = ()
    repetitions: int = 1


class Hierarchy:
    def __init__(self, simulator, quantum):
        self.sim, self.profile, self.quantum = simulator, simulator.program.profile, quantum
        p = self.profile
        require(
            p.values["local_cache_write_miss"] == "write_through"
            and p.values["device_cache_write_miss"] == "allocate_written_bytes",
            "region hierarchy currently requires L2 write-through and LLC allocate-written-bytes",
        )
        require(p.count("cus_per_kvd") == 1, "region hierarchy requires per-CU KVD")
        require(
            p.values["fabric_arbitration"] == "ce_equal"
            and p.values["fabric_direction_policy"] == "equal_ready",
            "region hierarchy requires equal-CE/equal-ready-direction NoC arbitration",
        )
        self.caches = {}
        self.capacity = dict(
            LLC=p.count("device_cache_bytes"), L2=p.count("local_cache_bytes"), KVD=p.count("kvd_bytes")
        )
        self.limits = {level: values["effective"] for level, values in p.memory_limits().items()}
        self.used = Counter()
        from gtsim_region_admission import AdmissionQueue, ScanAdmissionQueue

        queue = (
            AdmissionQueue
            if getattr(simulator, "admission_strategy", "indexed") == "indexed"
            else ScanAdmissionQueue
        )
        self.pending = queue(self)
        self.locks = []
        self.allocation_locks = defaultdict(list)
        self.write_locks = defaultdict(list)
        self.stats = Counter()
        self.pumping = False
        self.drained = False
        self.writeback_hazards = []
        self.fill_queue = deque()
        self.writeback_reserved = 0
        self.filling = False

    def key(self, level, cu):
        return (
            level,
            0 if level == "LLC" else cu // self.profile.count("cus_per_local_cache") if level == "L2" else cu,
        )

    def cache(self, level, cu):
        key = self.key(level, cu)
        if key not in self.caches:
            factory = getattr(self.sim, "cache_factory", None) or ByteCache
            self.caches[key] = factory(self.capacity[level])
        return self.caches[key]

    def levels(self, request):
        if request.operation["access"] == "atomic_add":
            return ("LLC",)
        return ("KVD", "L2", "LLC") if request.operation["path"] == "kvd" else ("L2", "LLC")

    def submit(self, cta, state, operation, callback):
        x, y, z = self.sim.program.address_coordinates(cta.number, cta.program)
        axes = (x, y, z, state.iteration, state.lane)
        shift = sum(a * b for a, b in zip(axes, operation.get("shift", [0] * 5)))
        ranges = ByteRanges((lo + shift, hi + shift) for lo, hi in operation["ranges"])
        request = Request(
            cta,
            state,
            operation,
            operation["allocation"],
            ranges,
            callback,
            started=self.sim.time,
            quantum=operation.get("request_bytes", self.quantum),
            repetitions=operation.get("repeat", 1),
        )
        # Address serialization is separate from cache-entry admission. No
        # downstream cache is reserved until a miss actually reaches it.
        request.chunk = ranges
        self.pending.append(request)
        self.stats["submitted_bytes"] += byte_count(ranges) * request.repetitions
        self.stats["logical_submitted_bytes"] += operation.get(
            "logical_bytes", byte_count(ranges) * request.repetitions
        )
        self.stats["requests"] += 1
        self.stats["source_requests"] += request.repetitions * (
            (byte_count(ranges) + request.quantum - 1) // request.quantum
        )
        self.pump()

    def blocker(self, request):
        if isinstance(request, Stage):
            return None
        owners = (self.write_locks if request.operation["access"] == "read" else self.allocation_locks).get(
            request.allocation, ()
        )
        for owner in owners:
            if owner is request:
                continue
            if request.operation["access"] == owner.operation["access"] == "read":
                continue
            if overlaps(request.ranges, owner.ranges):
                return owner
        return None

    def admit_request(self, request):
        if isinstance(request, Stage):
            for key in request.keys:
                self.used[key] += request.credits
                self.stats["peak_credits:" + str(key)] = max(
                    self.stats["peak_credits:" + str(key)], self.used[key]
                )
            if hasattr(self.pending, "changed"):
                self.pending.changed(request.keys)
            self.stats["admission_chunks"] += 1
            request.action()
            request.remaining -= 1
            return request.remaining > 0
        if not request.locked:
            request.locked = True
            self.locks.append(request)
            self.allocation_locks[request.allocation].append(request)
            if request.operation["access"] != "read":
                self.write_locks[request.allocation].append(request)
        self.execute(request)

    def visit(self, request, level, ranges, action, callback, repeat=1):
        """Finite credits split only this visited level, not the entire route.

        Cache/writeback capacity batching is handled at fill time, without
        replaying HBM/NoC latency for a host-side geometry batch.
        """
        if self.profile.basic:
            outstanding = repeat

            def complete():
                nonlocal outstanding
                outstanding -= 1
                if not outstanding:
                    callback()

            # Retain FIFO repetition order and re-probe the actual cache on
            # every visit. Empty keys mean no capacity admission constraint,
            # not a large synthetic credit window.
            self.pending.append(Stage((), 0, lambda: action(ranges, complete), remaining=repeat))
            self.pump()
            return
        key = self.key(level, request.cta.cu)
        window = self.limits[level] * request.quantum
        first = next(iter(split_bytes(ranges, window)))
        first_credits = (byte_count(first) + request.quantum - 1) // request.quantum
        outstanding = repeat

        def start():
            # One compact admission cursor represents all pending repetitions.
            # Only hardware-admitted visits acquire callbacks/cache state; each
            # probes the real cache at its own admission time. No host batch
            # size limits how many independent reads may overlap.
            chunks = iter(split_bytes(ranges, window))

            def serve(chunk, credits):
                def release():
                    self.used[key] -= credits
                    if hasattr(self.pending, "changed"):
                        self.pending.changed((key,))
                    advance()
                    self.pump()

                action(chunk, release)

            def advance():
                nonlocal outstanding
                chunk = next(chunks, None)
                if chunk is None:
                    outstanding -= 1
                    if not outstanding:
                        callback()
                    return
                credits = (byte_count(chunk) + request.quantum - 1) // request.quantum
                self.pending.append(Stage((key,), credits, lambda: serve(chunk, credits)))
                self.pump()

            serve(next(chunks), first_credits)

        self.pending.append(Stage((key,), first_credits, start, remaining=repeat))
        self.pump()

    def pump(self):
        if self.pumping:
            return
        self.pumping = True
        try:
            self.pending.pump()
        finally:
            self.pumping = False

    def service(self, request, port, size, callback, write=False):
        if size == 0:
            callback()
            return
        rates, latency = self.profile.port(port)
        work = {r: size / rate for r, rate in rates}
        fabric = None
        if port == "LLC":
            if not write:
                work["ce:RETURN"] = size / self.profile.rate("local_cache_fabric_read_bytes_per_cycle")
            fabric = ("write" if write else "read", size)
            latency += self.profile.latency("fabric_latency_cycles")
        self.stats["bytes:" + port + (":write" if write else ":read")] += size
        self.sim.job(
            request.cta, request.state, work, latency, "memory:" + port, callback, dynamic=True, fabric=fabric
        )

    def writebacks(self, request, evicted, callback):
        # LLC is the only dirty cache; lower caches write through. Bound each
        # writeback by the same window and keep its parent admission credits.
        size = sum(end - start for _, start, end in evicted)
        if size:
            self.stats["eviction_writeback_bytes"] += size
            hazard = dict(ranges=defaultdict(list), waiters=[], token=object())
            for allocation, lo, hi in evicted:
                hazard["ranges"][allocation].append((lo, hi))
            for allocation, ranges in hazard["ranges"].items():
                hazard["ranges"][allocation] = union(ranges)
            earlier = list(self.writeback_hazards)
            self.writeback_hazards.append(hazard)

            def acknowledged():
                self.writeback_hazards.remove(hazard)
                callback()
                for resume in hazard["waiters"]:
                    resume()

            def start():
                # A newer dirty version must not reach HBM before an older
                # writeback of the same bytes and then be overwritten by it.
                for previous in earlier:
                    if previous in self.writeback_hazards and any(
                        overlaps(ranges, previous["ranges"].get(allocation, ()))
                        for allocation, ranges in hazard["ranges"].items()
                    ):
                        previous["waiters"].append(start)
                        return
                self.service(request, "HBM", size, acknowledged, write=True)

            start()
        else:
            callback()

    def await_writeback(self, allocation, ranges, resume):
        for hazard in self.writeback_hazards:
            if overlaps(ranges, hazard["ranges"].get(allocation, ())):
                hazard["waiters"].append(resume)
                self.stats["writeback_hazard_waits"] += 1
                return True
        return False

    def fill_cache(self, request, level, ranges, dirty, callback):
        if self.profile.basic:
            evicted = []
            # Host-side interval batching has no service/latency or queue cost.
            for chunk in split_bytes(ranges, self.capacity[level]):
                evicted.extend(self.cache(level, request.cta.cu).fill(request.allocation, chunk, dirty))
            if evicted:
                # Unlimited eviction staging: old versions still reach HBM and
                # retain their address hazards, but unrelated new data can be used.
                self.writebacks(request, evicted, lambda: None)
            callback()
            return
        if level != "LLC":
            for chunk in split_bytes(ranges, self.capacity[level]):
                require(
                    not self.cache(level, request.cta.cu).fill(request.allocation, chunk, dirty),
                    "write-through cache unexpectedly evicted dirty data",
                )
            callback()
            return
        chunks = iter(
            split_bytes(ranges, min(self.capacity[level], self.profile.count("cache_writeback_bytes")))
        )

        def advance():
            chunk = next(chunks, None)
            if chunk is None:
                callback()
                return
            self.fill_queue.append((request, chunk, dirty, advance))
            self.pump_fills()

        advance()

    def pump_fills(self):
        if self.filling:
            return
        self.filling = True
        try:
            limit = self.profile.count("cache_writeback_bytes")
            while self.fill_queue:
                request, ranges, dirty, callback = self.fill_queue[0]
                reserve = byte_count(ranges)
                if self.writeback_reserved + reserve > limit:
                    break
                self.fill_queue.popleft()
                self.writeback_reserved += reserve
                self.stats["peak_writeback_reserved_bytes"] = max(
                    self.stats["peak_writeback_reserved_bytes"], self.writeback_reserved
                )
                evicted = self.cache("LLC", request.cta.cu).fill(request.allocation, ranges, dirty)
                require(sum(hi - lo for _, lo, hi in evicted) <= reserve, "writeback exceeded reserved bytes")

                def complete(reserve=reserve, callback=callback):
                    self.writeback_reserved -= reserve
                    callback()
                    self.pump_fills()

                self.writebacks(request, evicted, complete)
        finally:
            self.filling = False

    def read(self, request, levels, ranges, callback, repeat=1):
        if self.await_writeback(
            request.allocation, ranges, lambda: self.read(request, levels, ranges, callback, repeat)
        ):
            return
        size = byte_count(ranges)
        if not levels:
            self.service(request, "HBM", size, callback)
            return
        level, rest = levels[0], levels[1:]

        def admitted(chunk, complete):
            size = byte_count(chunk)
            missing = ByteRanges(self.cache(level, request.cta.cu).probe(request.allocation, chunk))
            self.stats[level + ":miss_bytes"] += byte_count(missing)
            self.stats[level + ":hit_bytes"] += size - byte_count(missing)

            def fetched():
                self.fill_cache(
                    request, level, chunk, False, lambda: self.service(request, level, size, complete)
                )

            if missing:
                self.read(request, rest, missing, fetched)
            else:
                self.service(request, level, size, complete)

        self.visit(request, level, ranges, admitted, callback, repeat)

    def write(self, request, levels, ranges, callback):
        if self.await_writeback(
            request.allocation, ranges, lambda: self.write(request, levels, ranges, callback)
        ):
            return
        level, rest = levels[0], levels[1:]

        def admitted(chunk, complete):
            def served():
                if rest:
                    self.write(request, rest, chunk, complete)
                    return

                def committed():
                    for (name, _), cache in self.caches.items():
                        if name != "LLC":
                            cache.invalidate(request.allocation, chunk)
                    complete()

                self.fill_cache(request, "LLC", chunk, True, committed)

            self.service(
                request, "L2_WRITE" if level == "L2" else level, byte_count(chunk), served, write=True
            )

        self.visit(request, level, ranges, admitted, callback)

    def execute(self, request):
        access = request.operation["access"]
        levels = self.levels(request)
        finished = lambda: self.finish_request(request)
        if access == "read":
            self.read(request, levels, request.chunk, finished, repeat=request.repetitions)
        elif access == "write":
            self.write(request, levels, request.chunk, finished)
        else:
            size = byte_count(request.chunk)
            self.stats["atomic_updates"] += size // 4

            def arithmetic():
                work = {"device:ATOMIC": size / 4 / self.profile.rate("atomic_elements_per_cycle")}
                self.sim.job(
                    request.cta,
                    request.state,
                    work,
                    0 if self.profile.basic else self.profile.latency("atomic_tail_cycles"),
                    "memory:atomic",
                    lambda: self.write(request, ("LLC",), request.chunk, finished),
                    dynamic=True,
                )

            self.read(request, ("LLC",), request.chunk, arithmetic)

    def finish_request(self, request):
        completed = request.repetitions if request.operation["access"] == "read" else 1
        self.stats["completed_bytes"] += byte_count(request.ranges) * completed
        request.repetitions -= completed
        if request.repetitions:
            self.execute(request)
            return
        self.locks.remove(request)
        for index in (self.allocation_locks, self.write_locks):
            owners = index.get(request.allocation)
            if owners and request in owners:
                owners.remove(request)
                if not owners:
                    del index[request.allocation]
        if hasattr(self.pending, "unlocked"):
            self.pending.unlocked(request)
        self.stats["request_lifetime_cycles"] += self.sim.time - request.started
        request.callback()
        self.pump()

    def drain(self):
        """Kernel memory-drain event, bounded independently of retired CTA state."""
        if self.profile.basic and self.writeback_hazards:
            self.writeback_hazards[0]["waiters"].append(self.drain)
            return
        require(
            not self.pending
            and not self.locks
            and not any(self.used.values())
            and not self.fill_queue
            and not self.writeback_hazards
            and not self.writeback_reserved,
            "drain before requests completed",
        )
        self.drained = True
        cache = self.caches.get(("LLC", 0))
        size = cache.dirty_bytes() if cache else 0
        if size:
            self.stats["final_writeback_bytes"] += size
            self.sim.drain_service(size)


def fabric_rates(jobs, profile):
    """Equal active CE budgets, equal ready directions, oldest flow per direction.

    Unused bandwidth is redistributed when a CE/direction hits its configured cap.
    Return progress rates in each Job's normalized service-cycle units.
    """
    queues = defaultdict(dict)
    result = dict.fromkeys(jobs, 0.0)
    for key, job in jobs.items():
        ce = job.identity["cu"] // profile.count("cus_per_local_cache")
        queues[ce].setdefault(job.fabric[0], (key, job))
    read_cap = profile.rate("local_cache_fabric_read_bytes_per_cycle")
    write_cap = float(profile.values["fabric_ce_write_bytes_per_cycle"]) or float("inf")

    def distribute(capacities, budget):
        allocated = dict.fromkeys(capacities, 0.0)
        pending = list(capacities)
        while pending and budget > 1e-12:
            share = budget / len(pending)
            limited = [k for k in pending if capacities[k] <= share]
            if not limited:
                for k in pending:
                    allocated[k] = share
                break
            for k in limited:
                allocated[k] = capacities[k]
                budget -= capacities[k]
            pending = [k for k in pending if k not in limited]
        return allocated

    caps = {
        ce: sum(read_cap if d == "read" else write_cap for d in directions)
        for ce, directions in queues.items()
    }
    budgets = distribute(caps, profile.rate("device_cache_bytes_per_cycle"))
    for ce, directions in queues.items():
        portions = distribute({d: read_cap if d == "read" else write_cap for d in directions}, budgets[ce])
        for direction, (key, job) in directions.items():
            result[key] = portions[direction] / job.fabric[1]
    return result
