"""Wake capacity/lock waiters without repeatedly scanning the pending queue.

Tickets preserve the original deque order. Capacity buckets permit a smaller
request to pass a blocked larger request, exactly as the reference scan does.
"""

from collections import defaultdict
import heapq


class ScanAdmissionQueue:
    """Simple FIFO oracle, including a repeated stage's original position."""

    def __init__(self, memory):
        self.memory = memory
        self.entries = []

    def __bool__(self):
        return bool(self.entries)

    def append(self, request):
        self.entries.append(request)

    def pump(self):
        memory = self.memory
        while True:
            index = next(
                (
                    i
                    for i, request in enumerate(self.entries)
                    if all(
                        memory.used[key] + request.credits <= memory.limits[key[0]] for key in request.keys
                    )
                    and memory.blocker(request) is None
                ),
                None,
            )
            if index is None:
                return
            request = self.entries.pop(index)
            if memory.admit_request(request):
                self.entries.insert(index, request)


class AdmissionQueue:
    def __init__(self, memory):
        self.memory = memory
        self.sequence = 0
        self.count = 0
        self.ready = []
        self.waiters = defaultdict(dict)
        self.lock_waiters = defaultdict(list)
        self.dirty = set()
        self.versions = defaultdict(int)
        self.heads = []

    def __bool__(self):
        return bool(self.count)

    def append(self, request):
        self.sequence += 1
        self.count += 1
        heapq.heappush(self.ready, (self.sequence, request))

    def changed(self, keys):
        self.dirty.update(keys)

    def unlocked(self, request):
        for item in self.lock_waiters.pop(id(request), ()):
            heapq.heappush(self.ready, item)

    def refresh(self):
        for key in self.dirty:
            self.versions[key] += 1
            buckets = self.waiters.get(key, {})
            free = self.memory.limits[key[0]] - self.memory.used[key]
            candidates = [(heap[0][0], need) for need, heap in buckets.items() if need <= free]
            if candidates:
                ticket, need = min(candidates)
                heapq.heappush(self.heads, (ticket, key, self.versions[key], need))
        self.dirty.clear()
        while self.heads and self.heads[0][2] != self.versions[self.heads[0][1]]:
            heapq.heappop(self.heads)
        if len(self.heads) > 4 * self.count + 64:
            self.heads = [h for h in self.heads if h[2] == self.versions[h[1]]]
            heapq.heapify(self.heads)

    def pump(self):
        memory = self.memory
        while True:
            self.refresh()
            if not self.ready and not self.heads:
                return
            if self.ready and (not self.heads or self.ready[0][0] < self.heads[0][0]):
                ticket, request = heapq.heappop(self.ready)
            else:
                ticket, key, _, need = heapq.heappop(self.heads)
                _, request = heapq.heappop(self.waiters[key][need])
                if not self.waiters[key][need]:
                    del self.waiters[key][need]
                if not self.waiters[key]:
                    del self.waiters[key]
                self.dirty.add(key)
            blocked = next(
                (key for key in request.keys if memory.used[key] + request.credits > memory.limits[key[0]]),
                None,
            )
            if blocked is not None:
                bucket = self.waiters[blocked].setdefault(request.credits, [])
                heapq.heappush(bucket, (ticket, request))
                self.dirty.add(blocked)
                continue
            owner = memory.blocker(request)
            if owner is not None:
                self.lock_waiters[id(owner)].append((ticket, request))
                continue
            self.count -= 1
            if memory.admit_request(request):
                # A lazy repeated stage retains its place in the original
                # order. Capacity, not cursor expansion, determines readiness.
                self.count += 1
                heapq.heappush(self.ready, (ticket, request))
