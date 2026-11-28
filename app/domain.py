"""Temperature qualification rules.

The workshop supplies the QC parameters; this module only applies them. It
never recommends pasteurisation, sanitation or process settings.

Core rules implemented here
--------------------------
* Temperature records belong to a device and are identified by observation
  time.  A correction creates a higher revision for the same (device, time);
  the highest revision is effective.
* Between two consecutive effective records whose gap is at most the allowed
  sampling interval, the conservative temperature of the whole interval is
  the lower of the two endpoint values.
* An interval is usable only when both endpoint records exist, its gap is
  within the allowance, and its conservative temperature is at least the
  threshold.  Gaps over the allowance, below-threshold intervals and
  unsampled stretches (including half-open stretches at the ends of the
  window) are never guessed or filled in.
* Qualification is evaluated inside
      [latest refill/lid-open at or after tank open, segment start].
  The period must be *completed* by the segment start, so an interval is
  only usable when both of its endpoint records are at or before the start
  (an interval that extends past the start is not yet complete then and its
  remainder is not guessed).  Usable intervals are clipped to the window
  start and merged only when consecutive; disjoint runs are never summed.
  The segment is qualified when at least one merged run reaches the required
  duration.  (A correction may remove one run while another run still
  supports the same segment; that is why every run is retained rather than
  only the one touching the segment start.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .timeutil import format_us


@dataclass(frozen=True)
class QcProfile:
    id: str
    name: str
    threshold_c: float
    required_us: int
    max_gap_us: int


@dataclass(frozen=True)
class EffectiveEvent:
    id: str
    root_event_id: str
    event_type: str
    occurred_us: int
    revision: int
    created_at: str


@dataclass(frozen=True)
class Sample:
    observed_us: int
    celsius: float
    revision: int


@dataclass
class QualifiedRun:
    start_us: int
    end_us: int
    interval_count: int = 0
    first_sample_us: int = 0
    last_sample_us: int = 0

    @property
    def duration_us(self) -> int:
        return self.end_us - self.start_us

    def merge(self, start_us: int, end_us: int, s1: int, s2: int) -> None:
        self.end_us = end_us
        self.interval_count += 1
        self.first_sample_us = min(self.first_sample_us or s1, s1)
        self.last_sample_us = max(self.last_sample_us, s2)


@dataclass
class Evaluation:
    qualified: bool
    reason: str
    detail: str
    anchor: EffectiveEvent | None
    window_start_us: int
    window_end_us: int
    sample_count: int
    first_sample_us: int | None
    last_sample_us: int | None
    runs: list[QualifiedRun] = field(default_factory=list)
    selected_run: QualifiedRun | None = None
    gap_exceeded_intervals: int = 0
    below_threshold_intervals: int = 0
    required_us: int = 0

    @property
    def best_duration_us(self) -> int:
        return self.selected_run.duration_us if self.selected_run else 0

    def to_dict(self) -> dict:
        best = self.selected_run
        return {
            "qualified": self.qualified,
            "reason": self.reason,
            "detail": self.detail,
            "anchor": (
                {
                    "event_id": self.anchor.id,
                    "root_event_id": self.anchor.root_event_id,
                    "event_type": self.anchor.event_type,
                    "occurred_at": format_us(self.anchor.occurred_us),
                    "revision": self.anchor.revision,
                }
                if self.anchor
                else None
            ),
            "window": {
                "started_at": format_us(self.window_start_us),
                "ended_at": format_us(self.window_end_us),
                "duration_seconds": _seconds(
                    max(0, self.window_end_us - self.window_start_us)
                ),
            },
            "samples": {
                "count": self.sample_count,
                "first_at": (
                    format_us(self.first_sample_us) if self.first_sample_us is not None else None
                ),
                "last_at": (
                    format_us(self.last_sample_us) if self.last_sample_us is not None else None
                ),
            },
            "required_seconds": _seconds(self.required_us),
            "qualified_seconds": _seconds(self.best_duration_us),
            "shortfall_seconds": _seconds(
                max(0, self.required_us - self.best_duration_us)
            ),
            "selected_run": (
                {
                    "started_at": format_us(best.start_us),
                    "ended_at": format_us(best.end_us),
                    "duration_seconds": _seconds(best.duration_us),
                    "merged_interval_count": best.interval_count,
                    "first_supporting_sample_at": format_us(best.first_sample_us),
                    "last_supporting_sample_at": format_us(best.last_sample_us),
                }
                if best
                else None
            ),
            "qualified_runs": [
                {
                    "started_at": format_us(run.start_us),
                    "ended_at": format_us(run.end_us),
                    "duration_seconds": _seconds(run.duration_us),
                    "merged_interval_count": run.interval_count,
                    "first_supporting_sample_at": format_us(run.first_sample_us),
                    "last_supporting_sample_at": format_us(run.last_sample_us),
                }
                for run in self.runs
            ],
            "excluded_interval_counts": {
                "gap_exceeds_max_sampling_interval": self.gap_exceeded_intervals,
                "conservative_temperature_below_threshold": self.below_threshold_intervals,
            },
        }


def _seconds(us: int) -> float:
    return round(us / 1_000_000, 6)


def select_anchor(
    events: list[EffectiveEvent], open_us: int, segment_start_us: int
) -> EffectiveEvent | None:
    """Latest effective refill/lid-open (tank open included) in the window."""

    if open_us > segment_start_us:
        return None
    candidates = [
        event
        for event in events
        if open_us <= event.occurred_us <= segment_start_us
        and event.event_type in {"open", "refill", "lid_open"}
    ]
    if not candidates:
        return None
    return max(
        candidates,
        key=lambda event: (event.occurred_us, event.created_at, event.root_event_id),
    )


def evaluate(
    events: list[EffectiveEvent],
    samples: list[Sample],
    profile: QcProfile,
    segment_start_us: int,
) -> Evaluation:
    """Evaluate one segment start against effective events and temperatures."""

    open_event = next((e for e in events if e.event_type == "open"), None)
    if open_event is None:
        return Evaluation(
            qualified=False,
            reason="tank_open_missing",
            detail="The tank run has no effective open event.",
            anchor=None,
            window_start_us=segment_start_us,
            window_end_us=segment_start_us,
            sample_count=0,
            first_sample_us=None,
            last_sample_us=None,
            required_us=profile.required_us,
        )

    anchor = select_anchor(events, open_event.occurred_us, segment_start_us)
    if anchor is None:
        return Evaluation(
            qualified=False,
            reason="anchor_missing",
            detail=(
                "No tank open, refill or lid-open event exists at or before the "
                "segment start."
            ),
            anchor=None,
            window_start_us=segment_start_us,
            window_end_us=segment_start_us,
            sample_count=0,
            first_sample_us=None,
            last_sample_us=None,
            required_us=profile.required_us,
        )

    window_start = anchor.occurred_us
    window_end = segment_start_us

    ordered = sorted(samples, key=lambda sample: sample.observed_us)

    # The qualified period must already be complete when the discharge starts,
    # so both endpoints of every usable interval must be at or before the
    # segment start.  At most the last record at or before the window start is
    # needed to bound a straddling interval, plus every record inside the
    # window.  A record after the start cannot complete an interval in time and
    # is therefore not used to extend the period.
    left_neighbours = [s for s in ordered if s.observed_us <= window_start]
    inside = [s for s in ordered if window_start < s.observed_us <= window_end]
    selected: list[Sample] = []
    if left_neighbours:
        selected.append(left_neighbours[-1])
    selected.extend(inside)

    if not ordered:
        return Evaluation(
            qualified=False,
            reason="no_temperature_records",
            detail=(
                "The run's temperature device has no effective records, so no "
                "sampled interval can be established."
            ),
            anchor=anchor,
            window_start_us=window_start,
            window_end_us=window_end,
            sample_count=0,
            first_sample_us=None,
            last_sample_us=None,
            required_us=profile.required_us,
        )

    gap_exceeded = 0
    below_threshold = 0
    runs: list[QualifiedRun] = []

    for left, right in zip(selected, selected[1:]):
        t1, t2 = left.observed_us, right.observed_us
        if t2 <= window_start or t1 >= window_end:
            continue
        gap = t2 - t1
        conservative = min(left.celsius, right.celsius)
        if gap > profile.max_gap_us:
            gap_exceeded += 1
            continue
        if conservative < profile.threshold_c:
            below_threshold += 1
            continue

        clipped_start = max(t1, window_start)
        clipped_end = min(t2, window_end)
        if clipped_start >= clipped_end:
            continue

        if runs and runs[-1].end_us >= clipped_start:
            # Adjacent intervals share the sample that joins them; only such
            # contiguous intervals may be merged.
            runs[-1].merge(clipped_start, clipped_end, t1, t2)
        else:
            run = QualifiedRun(start_us=clipped_start, end_us=clipped_end)
            run.merge(clipped_start, clipped_end, t1, t2)
            runs.append(run)

    if not runs:
        if not selected or len(selected) < 2:
            reason = "no_sampled_interval_in_window"
            detail = (
                "No two temperature records bound an interval at or before the "
                "segment start; the unsampled stretch is not guessed."
            )
        elif gap_exceeded and not below_threshold:
            reason = "no_completed_qualified_period"
            detail = (
                "The sampled intervals in the window are broken by gaps longer "
                "than the allowed sampling interval; those gaps are not filled in."
            )
        elif below_threshold and not gap_exceeded:
            reason = "no_completed_qualified_period"
            detail = (
                "The sampled intervals in the window have a conservative "
                "(lower endpoint) temperature below the threshold."
            )
        else:
            reason = "no_completed_qualified_period"
            detail = (
                "No continuous qualified period is supported by two-sided "
                "temperature records inside the qualification window."
            )
        return Evaluation(
            qualified=False,
            reason=reason,
            detail=detail,
            anchor=anchor,
            window_start_us=window_start,
            window_end_us=window_end,
            sample_count=len(selected),
            first_sample_us=selected[0].observed_us if selected else None,
            last_sample_us=selected[-1].observed_us if selected else None,
            runs=[],
            selected_run=None,
            gap_exceeded_intervals=gap_exceeded,
            below_threshold_intervals=below_threshold,
            required_us=profile.required_us,
        )

    # Longest run wins; ties go to the run closest to the segment start.
    selected_run = max(runs, key=lambda run: (run.duration_us, run.end_us))
    qualified = selected_run.duration_us >= profile.required_us
    if qualified:
        reason = "qualified"
        detail = (
            "A continuous qualified period supported by two-sided temperature "
            "records reaches the required duration."
        )
    else:
        reason = "qualified_period_too_short"
        detail = (
            "The longest continuous qualified period supported by two-sided "
            "temperature records is shorter than the required duration."
        )

    return Evaluation(
        qualified=qualified,
        reason=reason,
        detail=detail,
        anchor=anchor,
        window_start_us=window_start,
        window_end_us=window_end,
        sample_count=len(selected),
        first_sample_us=selected[0].observed_us if selected else None,
        last_sample_us=selected[-1].observed_us if selected else None,
        runs=runs,
        selected_run=selected_run,
        gap_exceeded_intervals=gap_exceeded,
        below_threshold_intervals=below_threshold,
        required_us=profile.required_us,
    )
