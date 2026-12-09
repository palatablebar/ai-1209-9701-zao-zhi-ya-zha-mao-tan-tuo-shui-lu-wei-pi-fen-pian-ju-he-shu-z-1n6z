"""Contracts for multi-nip sensor ingestion, time-window guards, and micro-batch slicing."""

from dataclasses import dataclass


class BatchWindowError(ValueError):
    """Raised when batch window parameters or micro-batch slice sizes are invalid."""


@dataclass(frozen=True)
class TimeWindowSpec:
    """Causal ingestion time window bounds in epoch milliseconds."""

    window_id: str
    start_ms: int
    end_ms: int
    allow_late_ms: int = 0

    def validate(self) -> None:
        if not self.window_id:
            raise BatchWindowError("window_id must be non-empty")
        if self.end_ms < self.start_ms:
            raise BatchWindowError(f"end_ms ({self.end_ms}) must be >= start_ms ({self.start_ms})")
        if self.allow_late_ms < 0:
            raise BatchWindowError("allow_late_ms must be >= 0")


@dataclass(frozen=True)
class RawSensorReading:
    """Single press-section vacuum dewatering telemetry reading or padding slot."""

    sample_id: str
    batch_id: str
    shard_id: str
    nip_id: int
    sensor_id: str
    timestamp_ms: int
    sample_seq: int
    vacuum_kpa: float | None
    machine_speed_mpm: float | None
    nip_load_knm: float | None
    moisture_in_pct: float | None
    felt_perm_cfm: float | None
    dewater_rate_pct: float | None
    sample_weight: float = 1.0
    is_padding: bool = False

    def feature_tuple(self) -> tuple[float | None, ...]:
        return (
            self.vacuum_kpa,
            self.machine_speed_mpm,
            self.nip_load_knm,
            self.moisture_in_pct,
            self.felt_perm_cfm,
        )


@dataclass(frozen=True)
class MicroBatchSlice:
    """Fixed-size or sharded micro-batch slice with explicit padding tags."""

    batch_id: str
    slice_index: int
    shard_id: str
    window_id: str
    readings: tuple[RawSensorReading, ...]
    valid_count: int
    padding_count: int
    rejected_future_count: int


@dataclass(frozen=True)
class IngestionReport:
    """Summary of ingested readings, window rejections, and emitted micro-batch slices."""

    batch_id: str
    window_id: str
    total_received: int
    accepted_valid: int
    padding_slots: int
    rejected_future: int
    rejected_expired: int
    slices: tuple[MicroBatchSlice, ...]
    rejected_sample_ids: tuple[str, ...]
    nip_distribution: dict[int, int]
