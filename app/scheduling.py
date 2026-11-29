"""Pure shift-scheduling solver.

Everything here works on plain integer-microsecond values and immutable
dataclasses so the search can be tested without a database.

Scheduling rules
----------------
* Trial production and maintenance both happen inside a shift, on the
  five-minute grid; an occupation lasts at least ten minutes.
* A shift lasts at most eight hours and offers at most three tanks; at most
  eight trial orders are scheduled per shift.
* Occupations and maintenance of one tank never overlap; an occupation
  ending exactly when another begins is allowed (half-open intervals).
* One operator serves the whole shift.  For every order the operator must be
  present for the first and the last five minutes of the occupation; those
  windows of different orders in the same shift cannot overlap.
* An order may only use its allowed tanks and must finish inside
  ``[earliest_start, latest_finish]``.
* Started orders and registered maintenance are fixed anchors; only accepted
  (not yet started) orders may move.

Optimisation
------------
Phase one finds the maximum number of orders that keep their original tank
*and* start (memoised DFS).  Phase two fixes orders in order-number order and,
for each, tries placements in (start, tank) order, accepting the smallest one
that still permits a feasible completion holding the retention optimum.  The
result is therefore deterministic and exactly matches the rule "most retained
slots, then per order earliest start, then smallest tank id".

Why slots
~~~~~~~~~
A shift has at most 96 five-minute slots, three tanks and eight orders, so a
memoised slot-based search has a small, bounded state space instead of
enumerating continuous start times.
"""

from __future__ import annotations

from dataclasses import dataclass

GRID_US = 5 * 60 * 1_000_000
MIN_OCCUPATION_US = 10 * 60 * 1_000_000
MAX_SHIFT_US = 8 * 60 * 60 * 1_000_000
MAX_TANKS_PER_SHIFT = 3
MAX_ORDERS_PER_SHIFT = 8


class SchedulingError(ValueError):
    """Raised when the scheduling input itself is inconsistent."""


def on_grid(value_us: int) -> bool:
    return value_us % GRID_US == 0


def overlaps(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Half-open interval overlap: touching endpoints are allowed."""

    return start_a < end_b and start_b < end_a


@dataclass(frozen=True)
class Shift:
    id: str
    start_us: int
    end_us: int
    tank_ids: tuple[str, ...]


@dataclass(frozen=True)
class Anchor:
    """An immovable occupation: a started order or planned maintenance.

    Maintenance needs no operator, so ``needs_operator`` is False and
    ``duration_us`` is only meaningful for started orders.
    """

    kind: str  # 'started' | 'maintenance'
    shift_id: str
    tank_id: str
    start_us: int
    end_us: int
    duration_us: int | None = None
    needs_operator: bool = False


@dataclass(frozen=True)
class Order:
    order_no: str
    duration_us: int
    earliest_start_us: int
    latest_finish_us: int
    allowed_tank_ids: frozenset[str]
    current_tank_id: str | None = None
    current_start_us: int | None = None


def operator_windows(
    start_us: int, duration_us: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    return (
        (start_us, start_us + GRID_US),
        (start_us + duration_us - GRID_US, start_us + duration_us),
    )


def is_retained(order: Order, placement: tuple[str, str, int]) -> bool:
    _, tank_id, start_us = placement
    return (
        order.current_tank_id is not None
        and order.current_start_us is not None
        and tank_id == order.current_tank_id
        and start_us == order.current_start_us
    )


class _ShiftState:
    """Slot-booked state of one shift.

    ``tank_busy[slot][tank_index]`` marks occupied tank slots and
    ``operator_refs[slot]`` counts how many orders need the operator at that
    five-minute edge slot.  Reference counts (rather than booleans) make
    place/remove exact even when two orders touch the same edge.  ``count``
    is the number of trial orders placed in this shift, started anchors
    included.
    """

    __slots__ = (
        "shift",
        "tank_index",
        "slots",
        "tank_busy",
        "operator_refs",
        "count",
    )

    def __init__(self, shift: Shift, anchors: list[Anchor]):
        self.shift = shift
        self.tank_index = {tank: i for i, tank in enumerate(shift.tank_ids)}
        self.slots = (shift.end_us - shift.start_us) // GRID_US
        self.tank_busy = [
            [0] * len(shift.tank_ids) for _ in range(self.slots)
        ]
        self.operator_refs = [0] * self.slots
        self.count = 0
        for anchor in anchors:
            if anchor.shift_id != shift.id:
                continue
            first = (anchor.start_us - shift.start_us) // GRID_US
            span = (anchor.end_us - anchor.start_us) // GRID_US
            tank = self.tank_index[anchor.tank_id]
            for slot in range(first, first + span):
                self.tank_busy[slot][tank] = 1
            if anchor.kind == "started":
                self.count += 1
                if anchor.needs_operator:
                    # First and last five-minute slots of the occupation.
                    self._mark_operator(first, first + span)

    def _mark_operator(self, first: int, last_exclusive: int) -> None:
        self.operator_refs[first] += 1
        self.operator_refs[last_exclusive - 1] += 1

    def legal_for_order(
        self, order: Order, tank_id: str, start_us: int
    ) -> bool:
        if tank_id not in self.tank_index:
            return False
        if tank_id not in order.allowed_tank_ids:
            return False
        if start_us < max(self.shift.start_us, order.earliest_start_us):
            return False
        end_us = start_us + order.duration_us
        if end_us > min(self.shift.end_us, order.latest_finish_us):
            return False
        first = (start_us - self.shift.start_us) // GRID_US
        span = order.duration_us // GRID_US
        tank = self.tank_index[tank_id]
        for slot in range(first, first + span):
            if self.tank_busy[slot][tank]:
                return False
        # Operator edge windows.
        if self.operator_refs[first] or self.operator_refs[first + span - 1]:
            return False
        return True

    def place(self, order: Order, tank_id: str, start_us: int) -> None:
        first = (start_us - self.shift.start_us) // GRID_US
        span = order.duration_us // GRID_US
        tank = self.tank_index[tank_id]
        for slot in range(first, first + span):
            self.tank_busy[slot][tank] = 1
        self._mark_operator(first, first + span)
        self.count += 1

    def remove(self, order: Order, tank_id: str, start_us: int) -> None:
        first = (start_us - self.shift.start_us) // GRID_US
        span = order.duration_us // GRID_US
        tank = self.tank_index[tank_id]
        for slot in range(first, first + span):
            self.tank_busy[slot][tank] = 0
        self.operator_refs[first] -= 1
        self.operator_refs[first + span - 1] -= 1
        self.count -= 1

    def mask(self) -> tuple[int, ...]:
        """Bit-per-slot state: one tank mask per tank plus operator mask."""

        tank_masks: list[int] = []
        for tank in range(len(self.shift.tank_ids)):
            mask = 0
            for slot in range(self.slots):
                if self.tank_busy[slot][tank]:
                    mask |= 1 << slot
            tank_masks.append(mask)
        operator = 0
        for slot, refs in enumerate(self.operator_refs):
            if refs:
                operator |= 1 << slot
        return (self.count, *tank_masks, operator)


class _Search:
    """Backtracking search over fixed shift states.

    Two distinct problems are solved with different granularity:

    * **Feasibility** (``_feasible``): place every remaining order anywhere
      legal.  Memoised on a compact bitmask state so equivalent booking
      shapes are explored only once; MRV ordering and a Hall-style capacity
      prune keep the tree small.
    * **Retention** (``max_retention`` / ``completion``): each retainable
      order has exactly one preferred placement, its current slot.  The
      search only decides whether that fixed placement is kept or skipped,
      deferring every skipped order to a feasibility check.  With at most
      eight orders per shift there are at most 2**8 retain/skip leaves.
    """

    def __init__(
        self,
        orders: list[Order],
        anchors: list[Anchor],
        shifts: list[Shift],
    ):
        self.orders = sorted(orders, key=lambda item: item.order_no)
        self.by_no = {order.order_no: order for order in self.orders}
        self.states = {
            shift.id: _ShiftState(shift, [a for a in anchors if a.shift_id == shift.id])
            for shift in shifts
        }
        self.shifts = shifts
        self.assignment: dict[str, tuple[str, str, int]] = {}

    # ------------------------------------------------------------- placements

    def legal_placements(self, order: Order) -> list[tuple[str, str, int]]:
        placements: list[tuple[int, str, str]] = []
        span = order.duration_us // GRID_US
        for shift in self.shifts:
            state = self.states[shift.id]
            if state.count >= MAX_ORDERS_PER_SHIFT:
                continue
            first = max(0, (order.earliest_start_us - shift.start_us) // GRID_US)
            last_slot = (
                min(shift.end_us, order.latest_finish_us) - shift.start_us
            ) // GRID_US - span
            for slot in range(first, last_slot + 1):
                start_us = shift.start_us + slot * GRID_US
                for tank_id in shift.tank_ids:
                    if state.legal_for_order(order, tank_id, start_us):
                        placements.append((start_us, tank_id, shift.id))
        placements.sort()
        return [(shift_id, tank, start) for start, tank, shift_id in placements]

    def retain_placement(self, order: Order) -> tuple[str, str, int] | None:
        """The order's fixed current-slot placement, if currently legal."""

        if order.current_tank_id is None or order.current_start_us is None:
            return None
        shift = next(
            (
                candidate
                for candidate in self.shifts
                if candidate.start_us <= order.current_start_us < candidate.end_us
            ),
            None,
        )
        if shift is None:
            return None
        state = self.states[shift.id]
        if state.count >= MAX_ORDERS_PER_SHIFT:
            return None
        if not state.legal_for_order(
            order, order.current_tank_id, order.current_start_us
        ):
            return None
        return (shift.id, order.current_tank_id, order.current_start_us)

    def _state_fingerprint(self, remaining: frozenset[str]) -> tuple:
        return (
            remaining,
            tuple(self.states[shift.id].mask() for shift in self.shifts),
        )

    def _place(self, order: Order, placement: tuple[str, str, int]) -> None:
        shift_id, tank_id, start_us = placement
        self.states[shift_id].place(order, tank_id, start_us)
        self.assignment[order.order_no] = placement

    def _unplace(self, order: Order) -> None:
        shift_id, tank_id, start_us = self.assignment.pop(order.order_no)
        self.states[shift_id].remove(order, tank_id, start_us)

    # ----------------------------------------------------------- feasibility

    def is_feasible(self, remaining: frozenset[str]) -> bool:
        """Top-level feasibility check with its own negative-result memo.

        The memo is scoped to this call so failure states recorded while
        exploring one hypothetical retain set never leak into an independent
        query, even though their bitmask keys would otherwise match.
        """

        return self._feasible(remaining, set())

    def _feasible(self, remaining: frozenset[str], memo: set) -> bool:
        if not remaining:
            return True
        key = self._state_fingerprint(remaining)
        if key in memo:
            return False
        memo.add(key)
        order = self._pick_order(remaining)
        if order is None:
            return False
        for placement in self.legal_placements(order):
            self._place(order, placement)
            ok = self._feasible(remaining - {order.order_no}, memo)
            self._unplace(order)
            if ok:
                return True
        return False

    def _pick_order(self, remaining: frozenset[str]) -> Order | None:
        """MRV order with a shift-capacity (Hall) prune."""

        best_order: Order | None = None
        best_count: int | None = None
        usable_shifts: dict[str, frozenset[str]] = {}
        for order_no in remaining:
            order = self.by_no[order_no]
            placements = self.legal_placements(order)
            if not placements:
                return None
            usable_shifts[order_no] = frozenset(p[0] for p in placements)
            count = len(placements)
            if best_count is None or count < best_count or (
                count == best_count and order.order_no < best_order.order_no
            ):
                best_count = count
                best_order = order
        shift_ids = [shift.id for shift in self.shifts]
        free = {
            shift_id: MAX_ORDERS_PER_SHIFT - self.states[shift_id].count
            for shift_id in shift_ids
        }
        for mask in range(1, 1 << len(shift_ids)):
            subset = frozenset(
                shift_id
                for index, shift_id in enumerate(shift_ids)
                if mask & (1 << index)
            )
            demand = sum(1 for usable in usable_shifts.values() if usable <= subset)
            if demand > sum(free[shift_id] for shift_id in subset):
                return None
        return best_order

    # ------------------------------------------------------------- retention

    def max_retention(self) -> int | None:
        return self._best_retention(
            frozenset(order.order_no for order in self.orders)
        )

    def _retain_candidates(self, remaining: frozenset[str]) -> list[Order]:
        return [
            order
            for order in self.orders
            if order.order_no in remaining and order.current_start_us is not None
        ]

    def _best_retention(self, remaining: frozenset[str]) -> int | None:
        """Largest number of current-slot retentions that still leave every
        order placeable.  Returns None when even zero retentions is
        infeasible."""

        candidates = self._retain_candidates(remaining)
        # Largest retain set first; the first feasible one is the optimum.
        for size in range(len(candidates), -1, -1):
            if self._retain_combination(remaining, candidates, size, 0, []):
                return size
        return None

    def _retain_combination(
        self,
        remaining: frozenset[str],
        candidates: list[Order],
        size: int,
        index: int,
        chosen: list[Order],
    ) -> bool:
        if len(chosen) == size:
            return self._verify_retain_set(remaining, chosen)
        if index >= len(candidates):
            return False
        # Prune when even taking every later candidate cannot reach size.
        if len(chosen) + (len(candidates) - index) < size:
            return False
        order = candidates[index]
        fixed = self.retain_placement(order)
        if fixed is not None:
            self._place(order, fixed)
            ok = self._retain_combination(
                remaining, candidates, size, index + 1, chosen + [order]
            )
            self._unplace(order)
            if ok:
                return True
        return self._retain_combination(
            remaining, candidates, size, index + 1, chosen
        )

    def _verify_retain_set(
        self, remaining: frozenset[str], chosen: list[Order]
    ) -> bool:
        """All ``chosen`` orders are already placed on their current slots;
        every other remaining order must still be placeable somewhere."""

        placed_nos = {order.order_no for order in chosen}
        movable = frozenset(remaining - placed_nos)
        return self.is_feasible(movable)

    def completion_possible(
        self, remaining: frozenset[str], required_retained: int
    ) -> bool:
        if required_retained < 0:
            return False
        candidates = self._retain_candidates(remaining)
        if required_retained > len(candidates):
            return False
        return self._retain_combination(
            remaining, candidates, required_retained, 0, []
        )


def validate_anchors(anchors: list[Anchor]) -> None:
    """Fail loudly if persisted anchors already contradict each other."""

    tank_intervals: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for anchor in anchors:
        key = (anchor.shift_id, anchor.tank_id)
        for start, end in tank_intervals.get(key, ()):
            if overlaps(start, end, anchor.start_us, anchor.end_us):
                raise SchedulingError(
                    f"Fixed occupations of tank {anchor.tank_id!r} in shift "
                    f"{anchor.shift_id!r} overlap."
                )
        tank_intervals.setdefault(key, []).append((anchor.start_us, anchor.end_us))


def solve(
    orders: list[Order], anchors: list[Anchor], shifts: list[Shift]
) -> dict[str, tuple[str, str, int]] | None:
    """Return ``{order_no: (shift_id, tank_id, start_us)}`` or ``None``.

    Only movable (accepted, not started) orders are passed in ``orders``;
    started orders and maintenance are passed as ``anchors``.
    """

    validate_anchors(anchors)
    if not orders:
        return {}
    search = _Search(orders, anchors, shifts)
    r_max = search.max_retention()
    if r_max is None:
        return None

    # Greedy lexicographic construction in order-number order.  For each
    # order pick the smallest (start, tank, shift) placement that still lets
    # the remaining orders keep r_max retentions in total.
    remaining = frozenset(order.order_no for order in orders)
    for order in search.orders:
        chosen = None
        for placement in search.legal_placements(order):
            search._place(order, placement)
            gain = 1 if is_retained(order, placement) else 0
            needed = r_max - gain
            if search.completion_possible(
                remaining - {order.order_no}, needed
            ):
                chosen = placement
                search._unplace(order)
                break
            search._unplace(order)
        if chosen is None:
            return None  # defensive: phase one proved feasibility
        search._place(order, chosen)
        if is_retained(order, chosen):
            r_max -= 1
        remaining = remaining - {order.order_no}
    return dict(search.assignment)
