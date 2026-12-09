"""Unit tests for nip_batch_loader ingestion, window guards, and micro-batch slicing."""

import unittest

from felt_dewater_align.nip_batch_loader.contracts import BatchWindowError, TimeWindowSpec
from felt_dewater_align.nip_batch_loader.service import NipBatchLoaderService


def _raw_payload(idx: int, ts: int, nip_id: int = 1, is_padding: bool = False) -> dict[str, object]:
    return {
        "sample_id": f"s-{idx}",
        "batch_id": "b-1",
        "shard_id": f"nip-{nip_id}",
        "nip_id": nip_id,
        "sensor_id": f"UHLE-{nip_id}A",
        "timestamp_ms": ts,
        "sample_seq": idx,
        "vacuum_kpa": 58.0 + idx,
        "machine_speed_mpm": 1220.0,
        "nip_load_knm": 82.0,
        "moisture_in_pct": 62.0,
        "felt_perm_cfm": 48.0,
        "dewater_rate_pct": 20.1,
        "sample_weight": 1.5,
        "is_padding": is_padding,
    }


class TestNipBatchLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = NipBatchLoaderService()

    def test_parse_and_pad_to_multiple(self) -> None:
        readings = self.loader.parse_batch([_raw_payload(i, 1000 + i * 10) for i in range(5)], "b-1")
        report = self.loader.slice_micro_batches(readings, micro_batch_size=4, pad_to_multiple=True)
        self.assertEqual(report.accepted_valid, 5)
        self.assertEqual(report.padding_slots, 3)
        self.assertEqual(len(report.slices), 2)
        self.assertEqual(report.slices[1].padding_count, 3)
        for item in report.slices[1].readings:
            if item.is_padding:
                self.assertEqual(item.sample_weight, 0.0)

    def test_future_window_leakage_is_blocked(self) -> None:
        readings = self.loader.parse_batch(
            [_raw_payload(1, 1000), _raw_payload(2, 1500), _raw_payload(3, 2501)],
            "b-1",
        )
        win = TimeWindowSpec(window_id="w-causal", start_ms=1000, end_ms=2000, allow_late_ms=100)
        report = self.loader.slice_micro_batches(readings, micro_batch_size=4, window=win)
        self.assertEqual(report.accepted_valid, 2)
        self.assertEqual(report.rejected_future, 1)
        self.assertIn("s-3", report.rejected_sample_ids)

    def test_expired_late_sample_rejected(self) -> None:
        readings = self.loader.parse_batch(
            [_raw_payload(1, 700), _raw_payload(2, 950), _raw_payload(3, 1200)],
            "b-1",
        )
        win = TimeWindowSpec(window_id="w-late", start_ms=1000, end_ms=2000, allow_late_ms=100)
        report = self.loader.slice_micro_batches(readings, micro_batch_size=3, window=win)
        self.assertEqual(report.rejected_expired, 1)
        self.assertEqual(report.accepted_valid, 2)
        self.assertIn("s-1", report.rejected_sample_ids)

    def test_shard_by_key_partitions_nips(self) -> None:
        readings = self.loader.parse_batch(
            [_raw_payload(i, 1000 + i, nip_id=(i % 3) + 1) for i in range(9)],
            "b-1",
        )
        report = self.loader.slice_micro_batches(readings, micro_batch_size=2, shard_by_key=True)
        self.assertEqual(report.accepted_valid, 9)
        self.assertEqual(report.nip_distribution, {1: 3, 2: 3, 3: 3})
        self.assertEqual(len(report.slices), 6)

    def test_padding_tag_forces_zero_weight(self) -> None:
        reading = self.loader.parse_reading(_raw_payload(0, 1000, nip_id=0, is_padding=True), "b-1")
        self.assertTrue(reading.is_padding)
        self.assertEqual(reading.sample_weight, 0.0)

    def test_invalid_slice_size_and_window_raise(self) -> None:
        readings = self.loader.parse_batch([_raw_payload(1, 1000)], "b-1")
        with self.assertRaises(BatchWindowError):
            self.loader.slice_micro_batches(readings, micro_batch_size=0)
        with self.assertRaises(BatchWindowError):
            TimeWindowSpec(window_id="bad", start_ms=2000, end_ms=1000).validate()


if __name__ == "__main__":
    unittest.main()
