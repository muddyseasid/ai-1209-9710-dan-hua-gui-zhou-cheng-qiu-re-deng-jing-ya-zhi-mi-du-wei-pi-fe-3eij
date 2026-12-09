"""Command-line interface for HIP sintering demo, benchmark, fault replay, and HTTP server."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from typing import Optional, Sequence

from hip_ball_density.ball_parity_bench import BallParityVerifier
from hip_ball_density.coordinator import HipDensityCoordinator
from hip_ball_density.http_api import create_server
from hip_ball_density.sinter_batch_feed import WindowSpec


def _shadow_batch_payload(seed: int, furnace_run_id: str, pressure_offset: float = 0.0,
                          porosity_shift: float = 0.0) -> tuple[dict, list]:
    """Build a furnace batch payload with distinct furnace ids and optional pressure/drift shifts."""
    base_ts = 1_700_000_000_000
    lot = BallParityVerifier.build_synthetic_lot(
        24, base_ts_ms=base_ts, seed=seed, pressure_offset=pressure_offset,
    )
    if porosity_shift:
        lot = [
            record.__class__(
                sample_id=record.sample_id, furnace_run_id=furnace_run_id, basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms, pressure_mpa=record.pressure_mpa, temp_c=record.temp_c,
                green_density_pct=record.green_density_pct, n2_dwell_min=record.n2_dwell_min,
                target_density_pct=record.target_density_pct + porosity_shift,
                is_padding=record.is_padding, sentinel_tag=record.sentinel_tag,
            )
            for record in lot
        ]
    else:
        lot = [
            record.__class__(
                sample_id=record.sample_id, furnace_run_id=furnace_run_id, basket_id=record.basket_id,
                soak_ts_ms=record.soak_ts_ms, pressure_mpa=record.pressure_mpa, temp_c=record.temp_c,
                green_density_pct=record.green_density_pct, n2_dwell_min=record.n2_dwell_min,
                target_density_pct=record.target_density_pct,
                is_padding=record.is_padding, sentinel_tag=record.sentinel_tag,
            )
            for record in lot
        ]
    window = WindowSpec(base_ts, base_ts + 20_000, grace_late_ms=2_000, micro_batch_size=12, pad_to_multiple=True)
    payload = {
        "window": {
            "window_start_ms": base_ts, "window_end_ms": base_ts + 20_000,
            "grace_late_ms": 2_000, "micro_batch_size": 12, "pad_to_multiple": True,
        },
        "records": [
            {
                "sample_id": r.sample_id, "furnace_run_id": r.furnace_run_id, "basket_id": r.basket_id,
                "soak_ts_ms": r.soak_ts_ms, "pressure_mpa": r.pressure_mpa, "temp_c": r.temp_c,
                "green_density_pct": r.green_density_pct, "n2_dwell_min": r.n2_dwell_min,
                "target_density_pct": r.target_density_pct,
            }
            for r in lot
        ],
    }
    return payload, lot


def run_shadow_demo(db_path: Optional[str] = None) -> dict:
    """Exercise the full shadow trial lifecycle against an in-process coordinator."""
    coord = HipDensityCoordinator(db_path=db_path)
    timeline: list[dict] = []
    try:
        start = coord.start_shadow_trial(
            {
                "trial_id": "shadow-demo-v2",
                "candidate_policy_version": "hip-sinter-v2-shadow",
                "min_evaluated_furnaces": 3,
                "guard_observation_batches": 2,
                "policy_overrides": {"porosity_drift_limit": 0.30, "l2_reg": 0.0008},
            }
        )
        timeline.append({"step": "trial_started", "detail": start})

        # Same furnaces dual-run under incumbent and candidate; production weights are untouched.
        production_before = coord.get_state_snapshot()["weights"]
        for idx in range(3):
            payload, lot = _shadow_batch_payload(seed=700 + idx, furnace_run_id=f"HIP-FURNACE-{idx:02d}")
            shadow_out = coord.evaluate_shadow_batch(
                {**payload, "furnace_run_id": f"HIP-FURNACE-{idx:02d}"}
            )
            timeline.append({"step": f"shadow_batch_{idx}", "detail": shadow_out})
        production_after = coord.get_state_snapshot()["weights"]
        timeline.append({
            "step": "production_weights_unchanged_during_dual_run",
            "detail": {"equal": production_before == production_after},
        })

        trial = coord.get_shadow_trial()["trial"]
        timeline.append({"step": "auto_promotion_decision", "detail": trial})

        # A late replay of an already evaluated batch must never trigger another switch.
        replay_payload, _ = _shadow_batch_payload(seed=700, furnace_run_id="HIP-FURNACE-00")
        replay = coord.evaluate_shadow_batch(
            {**replay_payload, "furnace_run_id": "HIP-FURNACE-00", "batch_digest": "replay-digest-00"}
        )
        timeline.append({"step": "replay_after_promotion_rejected", "detail": replay})

        # Guard window: a drifted furnace forces automatic rollback to the incumbent version.
        active_version = coord.get_state_snapshot()["policy_version"]
        drift_payload, _ = _shadow_batch_payload(
            seed=810, furnace_run_id="HIP-FURNACE-DRIFT", porosity_shift=-3.5,
        )
        drift_payload["policy_version"] = active_version
        drift_payload["expected_revision"] = coord.get_state_snapshot()["revision"]
        drift_payload["idempotency_key"] = "guard-drift-batch-01"
        drift_resp = coord.process_batch_payload(drift_payload)
        timeline.append({"step": "guard_window_underburn_auto_rollback", "detail": drift_resp})

        timeline.append({
            "step": "final_state",
            "detail": {
                "state": coord.get_state_snapshot(),
                "trial": coord.get_shadow_trial()["trial"],
                "underburn_warnings": coord.get_shadow_trial()["underburn_warnings"],
            },
        })
        return {"timeline": timeline}
    finally:
        coord.close()


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve."""
    parser = argparse.ArgumentParser(
        prog="hip_ball_density",
        description="Silicon nitride bearing ball HIP sintering aggregation and parity service",
    )
    parser.add_argument("--db-path", default=None, help="SQLite WAL ledger path (default env or :memory:)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run end-to-end HIP sintering demo and 5-way parity check")

    bench_p = sub.add_parser("bench", help="Run linear throughput and tracemalloc peak memory benchmark")
    bench_p.add_argument("--items", type=int, default=1500, help="Number of ball telemetry items")
    bench_p.add_argument("--batch-size", type=int, default=50, help="Micro-batch size")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Replay large-offset, dead-thermocouple, padding, and WAL rollback faults",
    )

    sub.add_parser(
        "shadow-demo",
        help="Run dual-run shadow canary trial: promote, auto-rollback, and stale-result rejection",
    )

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute CLI subcommand and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        coord = HipDensityCoordinator(db_path=args.db_path)
        try:
            result = coord.run_demo_diagnostic()
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["five_way_parity"]["passed"] else 1
        finally:
            coord.close()

    if args.command == "bench":
        verifier = BallParityVerifier()
        report = verifier.run_linear_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0

    if args.command in {"fault-replay", "fuzz"}:
        verifier = BallParityVerifier()
        report = verifier.run_fault_replay()
        print(json.dumps(dataclasses.asdict(report), ensure_ascii=False, indent=2))
        return 0 if report.all_passed else 1

    if args.command == "shadow-demo":
        result = run_shadow_demo(db_path=args.db_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "serve":
        coord = HipDensityCoordinator(db_path=args.db_path)
        server, _ = create_server(host=args.host, port=args.port, coordinator=coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
