"""Tests for the pure shift-scheduling solver and its invariants."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.scheduling import (  # noqa: E402
    GRID_US,
    MAX_ORDERS_PER_SHIFT,
    Anchor,
    Order,
    SchedulingError,
    Shift,
    on_grid,
    overlaps,
    solve,
)

MIN = 60 * 1_000_000


def us(minutes: float) -> int:
    return int(minutes * MIN)


def shift(shift_id="S", start=0, length=480, tanks=("T1", "T2", "T3")) -> Shift:
    return Shift(
        id=shift_id,
        start_us=us(start),
        end_us=us(start + length),
        tank_ids=tuple(tanks),
    )


def order(
    no,
    duration=30,
    earliest=0,
    latest=480,
    tanks=("T1", "T2", "T3"),
    current_tank=None,
    current_start=None,
) -> Order:
    return Order(
        order_no=no,
        duration_us=us(duration),
        earliest_start_us=us(earliest),
        latest_finish_us=us(latest),
        allowed_tank_ids=frozenset(tanks),
        current_tank_id=current_tank,
        current_start_us=(us(current_start) if current_start is not None else None),
    )


def placement(order_obj: Order, solution, shift_id="S"):
    shift_id_, tank, start = solution[order_obj.order_no]
    return shift_id_, tank, start, start + order_obj.duration_us


# --------------------------------------------------------------------- helpers


def test_grid_and_overlap_helpers():
    assert on_grid(GRID_US * 3)
    assert not on_grid(GRID_US + 1)
    assert overlaps(us(0), us(5), us(4), us(10))
    # Touching endpoints are allowed.
    assert not overlaps(us(0), us(5), us(5), us(10))


# --------------------------------------------------------------------- basics


def test_single_order_uses_earliest_slot_and_smallest_tank():
    o = order("O1")
    result = solve([o], [], [shift()])
    assert result == {"O1": ("S", "T1", us(0))}


def test_order_must_respect_time_window():
    o = order("O1", earliest=60, latest=90)
    result = solve([o], [], [shift()])
    assert result["O1"] == ("S", "T1", us(60))


def test_order_cannot_use_disallowed_tank():
    o = order("O1", tanks=("T3",))
    result = solve([o], [], [shift()])
    assert result["O1"][1] == "T3"


def test_infeasible_when_window_too_tight():
    o = order("O1", duration=60, earliest=0, latest=30)
    assert solve([o], [], [shift()]) is None


def test_infeasible_when_no_shift_capacity_left():
    # Eight orders already started in the shift: the ninth cannot fit.
    anchors = [
        Anchor(
            kind="started",
            shift_id="S",
            tank_id="T1",
            start_us=us(i * 30),
            end_us=us(i * 30 + 30),
            duration_us=us(30),
            needs_operator=True,
        )
        for i in range(8)
    ]
    movable = order("M1")
    assert solve([movable], anchors, [shift()]) is None


def test_eighth_order_fits_but_ninth_does_not():
    orders = [order(f"O{i:02d}", duration=30, latest=480) for i in range(9)]
    result = solve(orders, [], [shift()])
    assert result is None
    result8 = solve(orders[:8], [], [shift()])
    assert len(result8) == 8


def test_tank_occupations_touch_but_never_overlap():
    a = order("A", duration=30)
    b = order("B", duration=30, tanks=("T1",))
    result = solve([a, b], [], [shift()])
    assert result["A"] == ("S", "T1", us(0))
    # B can start exactly when A ends on the same tank.
    assert result["B"] == ("S", "T1", us(30))


def test_maintenance_blocks_tank_but_not_others():
    anchors = [
        Anchor(
            kind="maintenance",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(60),
        )
    ]
    o = order("O1", tanks=("T1", "T2"))
    result = solve([o], anchors, [shift()])
    assert result["O1"] == ("S", "T2", us(0))

    only_t1 = order("O2", tanks=("T1",))
    result2 = solve([only_t1], anchors, [shift()])
    assert result2["O2"] == ("S", "T1", us(60))


def test_maintenance_needs_no_operator_window():
    # Maintenance on T1 and an order on T2 may run fully in parallel: only
    # started orders consume operator presence.
    anchors = [
        Anchor(
            kind="maintenance",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(60),
        )
    ]
    o = order("O1", tanks=("T2",))
    result = solve([o], anchors, [shift()])
    assert result["O1"] == ("S", "T2", us(0))


# ------------------------------------------------------------- operator rules


def test_operator_first_and_last_five_minutes_cannot_overlap():
    # A 30-minute order on T2 and a 30-minute order on T1 starting at minute
    # 25: the last five minutes of the first and first five of the second
    # collide (25-30), so the second must start at 30 or later.
    a = order("A", duration=30, tanks=("T2",))
    b = order("B", duration=30, earliest=25, tanks=("T1",))
    result = solve([a, b], [], [shift()])
    assert result["A"] == ("S", "T2", us(0))
    assert result["B"][2] >= us(30)


def test_short_ten_minute_orders_share_operator_windows_touch():
    # Two 10-minute orders: operator windows cover the whole occupation.
    # Back-to-back placement is allowed (windows touch at the boundary).
    a = order("A", duration=10, tanks=("T1",))
    b = order("B", duration=10, tanks=("T2",))
    result = solve([a, b], [], [shift()])
    assert result["A"][2] == us(0)
    assert result["B"][2] == us(10)


def test_parallel_orders_on_different_tanks_allowed_when_operator_free():
    # Long orders: the middle stretch needs no operator, so another order can
    # run in parallel on another tank as long as its own edge windows avoid
    # both edge windows of the first.
    a = order("A", duration=60, tanks=("T1",))
    b = order("B", duration=10, tanks=("T2",))
    result = solve([a, b], [], [shift()])
    b_start = result["B"][2]
    # B's [start, start+5] window must avoid A's [0,5] and [55,60].
    assert b_start == us(5)


def test_started_order_anchor_occupies_operator_and_tank():
    anchors = [
        Anchor(
            kind="started",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(30),
            duration_us=us(30),
            needs_operator=True,
        )
    ]
    movable = order("M1", tanks=("T2",), earliest=0)
    result = solve([movable], anchors, [shift()])
    # Operator busy 0-5, so the earliest legal start is minute 5.
    assert result["M1"][2] == us(5)


# ------------------------------------------------------------- optimisation


def test_maximum_original_slots_are_retained():
    # Existing schedule: A and B back-to-back on T1 at 0 and 30.
    a = order("A", tanks=("T1",), current_tank="T1", current_start=0)
    b = order("B", tanks=("T1", "T2"), current_tank="T1", current_start=30)
    anchors = [
        Anchor(
            kind="maintenance",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(30),
        )
    ]
    result = solve([a, b], anchors, [shift()])
    # A must move (T1 blocked 0-30). B's original slot (T1 @30) is still free
    # and must be retained even though moving B to T2 @0 looks "earlier".
    assert result["B"] == ("S", "T1", us(30))
    assert result["A"][1] != "T1" or result["A"][2] != us(0)


def test_tie_break_lexicographic_by_order_then_start_then_tank():
    # A keeps its original slot T2@0.  B cannot also start at 0: the
    # operator's first five minutes would collide.  The smallest legal
    # (start, tank) for B is T1@5 (start outranks the tank id).
    a = order(
        "A",
        duration=30,
        tanks=("T1", "T2"),
        current_tank="T2",
        current_start=0,
    )
    b = order("B", duration=30, tanks=("T1", "T2"))
    result = solve([a, b], [], [shift(tanks=("T1", "T2"))])
    assert result["A"] == ("S", "T2", us(0))  # retained
    assert result["B"] == ("S", "T1", us(5))  # lex-min legal slot


def test_tie_break_prefers_earlier_start_over_tank_id():
    # T2 offers an earlier start than the smallest tank T1.
    anchors = [
        Anchor(
            kind="maintenance",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(30),
        )
    ]
    o = order("O1", tanks=("T1", "T2"))
    result = solve([o], anchors, [shift()])
    # T2@0 (earlier) wins over T1@30 (smaller tank id).
    assert result["O1"] == ("S", "T2", us(0))


def test_retention_outranks_earliness():
    # B could get an earlier-looking slot by moving, but keeping its original
    # slot wins.  A then takes the smallest legal slot that does not touch
    # B's operator windows (B is on T2@0, so A starts at minute 5 on T1).
    a = order("A", tanks=("T1",), duration=30)
    b = order(
        "B",
        tanks=("T1", "T2"),
        duration=30,
        current_tank="T2",
        current_start=0,
    )
    result = solve([a, b], [], [shift(tanks=("T1", "T2"))])
    assert result["B"] == ("S", "T2", us(0))
    assert result["A"] == ("S", "T1", us(5))


def test_cross_shift_scheduling():
    s1 = shift("S1", start=0, length=240, tanks=("T1",))
    s2 = shift("S2", start=300, length=240, tanks=("T1",))
    o = order("O1", tanks=("T1",), earliest=250, latest=500)
    result = solve([o], [], [s1, s2])
    assert result["O1"] == ("S2", "T1", us(300))


def test_contradictory_anchors_raise():
    anchors = [
        Anchor("started", "S", "T1", us(0), us(30)),
        Anchor("maintenance", "S", "T1", us(15), us(45)),
    ]
    try:
        solve([], anchors, [shift()])
    except SchedulingError:
        return
    raise AssertionError("expected SchedulingError")


def test_no_movable_orders_is_feasible():
    anchors = [
        Anchor(
            kind="started",
            shift_id="S",
            tank_id="T1",
            start_us=us(0),
            end_us=us(30),
            duration_us=us(30),
            needs_operator=True,
        )
    ]
    assert solve([], anchors, [shift()]) == {}


def test_shift_capacity_limit_constant():
    assert MAX_ORDERS_PER_SHIFT == 8


# ------------------------------------------------- brute-force property checks


def _brute_force_optimum(orders, anchors, one_shift):
    """Exhaustive reference for tiny single-shift problems."""

    import itertools

    tank_block: dict[tuple[str, str], set[int]] = {}
    operator_block: list[int] = []
    span_total = (one_shift.end_us - one_shift.start_us) // GRID_US
    for anchor in anchors:
        first = (anchor.start_us - one_shift.start_us) // GRID_US
        span = (anchor.end_us - anchor.start_us) // GRID_US
        for slot in range(first, first + span):
            tank_block.setdefault((anchor.shift_id, anchor.tank_id), set()).add(slot)
        if anchor.kind == "started":
            operator_block.extend((first, first + span - 1))

    domains = []
    for order_obj in orders:
        placements = []
        span = order_obj.duration_us // GRID_US
        for slot in range(span_total - span + 1):
            for tank in one_shift.tank_ids:
                if tank not in order_obj.allowed_tank_ids:
                    continue
                start_us = one_shift.start_us + slot * GRID_US
                if start_us < order_obj.earliest_start_us:
                    continue
                if start_us + order_obj.duration_us > order_obj.latest_finish_us:
                    continue
                if any(
                    slot + k in tank_block.get((one_shift.id, tank), ())
                    for k in range(span)
                ):
                    continue
                placements.append((one_shift.id, tank, start_us))
        domains.append(placements)

    best = None
    for combo in itertools.product(*domains):
        tank_occ = {key: set(slots) for key, slots in tank_block.items()}
        operator_slots = list(operator_block)
        ok = True
        retained = 0
        for order_obj, (sid, tank, start_us) in zip(orders, combo):
            first = (start_us - one_shift.start_us) // GRID_US
            span = order_obj.duration_us // GRID_US
            for k in range(span):
                if first + k in tank_occ.get((sid, tank), ()):
                    ok = False
            tank_occ.setdefault((sid, tank), set()).update(range(first, first + span))
            for edge in (first, first + span - 1):
                if edge in operator_slots:
                    ok = False
                operator_slots.append(edge)
            if (
                order_obj.current_tank_id == tank
                and order_obj.current_start_us == start_us
            ):
                retained += 1
        if not ok:
            continue
        vector = tuple((placement[2], placement[1]) for placement in combo)
        candidate = (retained, vector)
        if best is None or candidate[0] > best[0] or (
            candidate[0] == best[0] and candidate[1] < best[1]
        ):
            best = candidate
            best_combo = combo
    if best is None:
        return None
    return {
        order_obj.order_no: placement
        for order_obj, placement in zip(orders, best_combo)
    }


def test_matches_brute_force_on_random_small_problems():
    import random

    rng = random.Random(20260803)
    for _ in range(120):
        n = rng.randint(1, 3)
        slot_count = rng.randint(8, 14)
        one_shift = shift(length=slot_count * 5, tanks=("T1", "T2"))
        orders = []
        anchors = []
        for i in range(n):
            span = rng.choice((2, 3, 4))
            tanks = tuple(
                sorted(rng.sample(("T1", "T2"), rng.randint(1, 2)))
            )
            current = rng.randrange(0, slot_count - span + 1) * 5
            orders.append(
                order(
                    f"O{i}",
                    duration=span * 5,
                    latest=slot_count * 5,
                    tanks=tanks,
                    current_tank=rng.choice(tanks),
                    current_start=current,
                )
            )
        if rng.random() < 0.3:
            tank = rng.choice(one_shift.tank_ids)
            first = rng.randrange(0, slot_count - 3)
            anchors.append(
                Anchor(
                    "maintenance",
                    one_shift.id,
                    tank,
                    us(first * 5),
                    us((first + rng.randint(2, 3)) * 5),
                )
            )
        assert solve(orders, anchors, [one_shift]) == _brute_force_optimum(
            orders, anchors, one_shift
        )


def test_multi_shift_decomposition_respects_windows():
    s1 = shift("S1", start=0, length=120, tanks=("T1",))
    s2 = shift("S2", start=240, length=120, tanks=("T1",))
    # Window only intersects the second shift.
    o = order(
        "LATE",
        duration=30,
        earliest=200,
        latest=330,
        tanks=("T1",),
    )
    result = solve([o], [], [s1, s2])
    assert result["LATE"][0] == "S2"
    assert result["LATE"][2] == us(240)


def test_eight_orders_per_shift_is_the_hard_cap():
    eight = [
        order(f"O{i:02d}", duration=30, latest=480) for i in range(8)
    ]
    assert len(solve(eight, [], [shift()])) == 8
    nine = eight + [order("O9", duration=30, latest=480)]
    assert solve(nine, [], [shift()]) is None
