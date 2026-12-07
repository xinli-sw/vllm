# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import heapq
import itertools
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from enum import Enum

from vllm.v1.metrics.iteration_workload import QueuedWorkloadTally
from vllm.v1.request import Request


class SchedulingPolicy(Enum):
    """Enum for scheduling policies."""

    FCFS = "fcfs"
    PRIORITY = "priority"


class RequestQueue(ABC):
    """Abstract base class for request queues."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to the policy."""
        pass

    @abstractmethod
    def pop_request(self) -> Request:
        """Pop a request from the queue according to the policy."""
        pass

    @abstractmethod
    def peek_request(self) -> Request:
        """Peek at the request at the front of the queue without removing it."""
        pass

    @abstractmethod
    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        pass

    @abstractmethod
    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue."""
        pass

    @abstractmethod
    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        pass

    @abstractmethod
    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        pass

    @abstractmethod
    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        pass

    @abstractmethod
    def __len__(self) -> int:
        """Get number of requests in queue."""
        pass

    @abstractmethod
    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to the policy."""
        pass


class FCFSRequestQueue(deque[Request], RequestQueue):
    """A first-come-first-served queue that supports deque operations."""

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to FCFS policy."""
        self.append(request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to FCFS policy."""
        return self.popleft()

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self:
            raise IndexError("peek from an empty queue")
        return self[0]

    def prepend_request(self, request: Request) -> None:
        """Prepend a request to the front of the queue."""
        self.appendleft(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Prepend all requests from another queue to the front of this
        queue.

        Note: The requests will be prepended in reverse order of their
        appearance in the `requests` queue.
        """
        self.extendleft(requests)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self.remove(request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = set(requests)
        filtered_requests = [req for req in self if req not in requests_to_remove]
        # deque does not support in-place filtering, so we need to clear
        # and extend
        self.clear()
        self.extend(filtered_requests)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return len(self) > 0

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return super().__len__()

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to FCFS policy."""
        return super().__iter__()


class PriorityRequestQueue(RequestQueue):
    """A priority queue that supports heap operations.

    Respects the ordering defined in the Request class, where
    requests with a smaller value of `priority` are processed first.
    If multiple requests have the same priority, the one with the earlier
    `arrival_time` is processed first.
    """

    def __init__(self) -> None:
        self._heap: list[Request] = []

    def add_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy."""
        heapq.heappush(self._heap, request)

    def pop_request(self) -> Request:
        """Pop a request from the queue according to priority policy."""
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)

    def peek_request(self) -> Request:
        """Peek at the next request in the queue without removing it."""
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0]

    def prepend_request(self, request: Request) -> None:
        """Add a request to the queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        """Add all requests from another queue according to priority policy.

        Note: In a priority queue, there is no concept of prepending to the
        front. Requests are ordered by (priority, arrival_time)."""
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        """Remove a specific request from the queue."""
        self._heap.remove(request)
        heapq.heapify(self._heap)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        """Remove multiple specific requests from the queue."""
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        self._heap = [r for r in self._heap if r not in requests_to_remove]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        """Check if queue has any requests."""
        return bool(self._heap)

    def __len__(self) -> int:
        """Get number of requests in queue."""
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        """Iterate over the queue according to priority policy."""
        heap_copy = self._heap[:]
        while heap_copy:
            yield heapq.heappop(heap_copy)


class SUFRequestQueue(RequestQueue):
    """Shortest-uncached-first admission with linear aging (opt-in,
    VLLM_SUF_ADMISSION=1).

    A request's priority is ``uncached tokens - aging * seconds waited``, where
    the uncached tokens are what the GPU prefix cache and the KV connector's
    tier would not cover, probed once when the request first enters the queue.
    Every waiting request ages at the same rate, so the order equals that of the
    static key ``uncached + aging * t_enqueue``: a heap suffices and no key is
    ever recomputed. ``key_fn`` computes the key; it is cached on the request
    (``suf_key``), so a skipped or preempted request goes back by its old key.
    Ties break on insertion order. Prepending is adding, as in
    PriorityRequestQueue.
    """

    def __init__(self, key_fn: Callable[[Request], float]) -> None:
        self._heap: list[tuple[float, int, Request]] = []
        self._key_fn = key_fn
        self._seq = itertools.count()

    def _entry(self, request: Request) -> tuple[float, int, Request]:
        key = getattr(request, "suf_key", None)
        if key is None:
            key = self._key_fn(request)
            request.suf_key = key
        return (key, next(self._seq), request)

    def add_request(self, request: Request) -> None:
        heapq.heappush(self._heap, self._entry(request))

    def pop_request(self) -> Request:
        if not self._heap:
            raise IndexError("pop from empty heap")
        return heapq.heappop(self._heap)[2]

    def peek_request(self) -> Request:
        if not self._heap:
            raise IndexError("peek from empty heap")
        return self._heap[0][2]

    def prepend_request(self, request: Request) -> None:
        self.add_request(request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        for request in requests:
            self.add_request(request)

    def remove_request(self, request: Request) -> None:
        self._heap = [e for e in self._heap if e[2] is not request]
        heapq.heapify(self._heap)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests_to_remove = requests if isinstance(requests, set) else set(requests)
        self._heap = [e for e in self._heap if e[2] not in requests_to_remove]
        heapq.heapify(self._heap)

    def __bool__(self) -> bool:
        return bool(self._heap)

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[Request]:
        # (key, seq) is unique, so the requests themselves are never compared.
        return (e[2] for e in sorted(self._heap, key=lambda e: (e[0], e[1])))


class TalliedRequestQueue(RequestQueue):
    """A queue that reports the requests entering and leaving it to a tally."""

    def __init__(self, queue: RequestQueue, tally: QueuedWorkloadTally) -> None:
        self._queue = queue
        self._tally = tally

    def add_request(self, request: Request) -> None:
        self._queue.add_request(request)
        self._tally.add(self, request)

    def pop_request(self) -> Request:
        request = self._queue.pop_request()
        self._tally.discard(self, request)
        return request

    def peek_request(self) -> Request:
        return self._queue.peek_request()

    def prepend_request(self, request: Request) -> None:
        self._queue.prepend_request(request)
        self._tally.add(self, request)

    def prepend_requests(self, requests: Iterable[Request]) -> None:
        requests = list(requests)
        self._queue.prepend_requests(requests)
        for request in requests:
            self._tally.add(self, request)

    def remove_request(self, request: Request) -> None:
        self._queue.remove_request(request)
        self._tally.discard(self, request)

    def remove_requests(self, requests: Iterable[Request]) -> None:
        requests = set(requests)
        self._queue.remove_requests(requests)
        for request in requests:
            self._tally.discard(self, request)

    def __bool__(self) -> bool:
        return bool(self._queue)

    def __len__(self) -> int:
        return len(self._queue)

    def __iter__(self) -> Iterator[Request]:
        return iter(self._queue)


def create_request_queue(
    policy: SchedulingPolicy, tally: QueuedWorkloadTally | None = None
) -> RequestQueue:
    """Create request queue based on scheduling policy.

    With a tally, the queue reports the requests entering and leaving it.
    """
    queue: RequestQueue
    if policy == SchedulingPolicy.PRIORITY:
        queue = PriorityRequestQueue()
    elif policy == SchedulingPolicy.FCFS:
        queue = FCFSRequestQueue()
    else:
        raise ValueError(f"Unknown scheduling policy: {policy}")
    return queue if tally is None else TalliedRequestQueue(queue, tally)


def create_suf_request_queue(
    key_fn: Callable[[Request], float], tally: QueuedWorkloadTally | None = None
) -> RequestQueue:
    """Create a shortest-uncached-first queue (see SUFRequestQueue)."""
    queue = SUFRequestQueue(key_fn)
    return queue if tally is None else TalliedRequestQueue(queue, tally)
