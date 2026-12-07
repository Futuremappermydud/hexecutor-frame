#!/usr/bin/env python3
"""Replay a raw FRNIR001 pair stream at its recorded pace, restamped with the current CLOCK_MONOTONIC_RAW.

This feeds the frame_nir_hands SteamVR driver without the capture helper (no sudo), so tracking and display timing can
be measured in the headset; run the viewer alongside with FRAME_NIR_SOURCE=none scripts/run_nir_hand_viewer.sh:

    zstd -dc REC.raw.zst | pace_nir_pairs.py [--delay-ms 1] > /tmp/frame-nir-hands/pairs.fifo

Each pair is written when its recorded time comes up and stamped as if its readout ended --delay-ms earlier (the
capture helper's poll and copy). The driver therefore takes live head poses, not the recording's. The timing of
everything after the pipe is real; the camera readout and the helper are simulated by the stamp.
"""
import argparse
import math
import struct
import sys
import time

W, H = 1056, 1024
HEADER = struct.Struct("<8sqqII")


def now_raw() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC_RAW)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--delay-ms", type=float, default=1.0, help="stamp this long before the write (default 1)")
    p.add_argument("--skip", type=int, default=0, help="pairs to drop from the start of the recording")
    p.add_argument("--max-pairs", type=int, default=0, help="stop after this many written pairs (0: all)")
    p.add_argument("--rate-hz", type=float, default=0.0,
                   help="pace at a fixed pair rate for throughput tests (0: recorded timing)")
    a = p.parse_args()
    if not math.isfinite(a.rate_hz) or a.rate_hz < 0:
        p.error("--rate-hz must be finite and nonnegative")
    src, dst = sys.stdin.buffer, sys.stdout.buffer
    pixels = 2 * W * H
    delay = int(a.delay_ms * 1e6)
    t0_rec = t0_now = None
    read = written = late = 0
    try:
        while not a.max_pairs or written < a.max_pairs:
            header = src.read(HEADER.size)
            if len(header) < HEADER.size:
                break
            magic, left, right, left_seq, right_seq = HEADER.unpack(header)
            if magic != b"FRNIR001":
                sys.exit("expected raw FRNIR001 pairs")
            image = src.read(pixels)
            if len(image) < pixels:
                break
            read += 1
            if read <= a.skip:
                continue
            if t0_rec is None:
                t0_rec, t0_now = left, now_raw()
            due = t0_now + (round(written * 1e9 / a.rate_hz) if a.rate_hz else left - t0_rec)
            while True:
                remaining = due - now_raw()
                if remaining <= 0:
                    break
                time.sleep(min(remaining, 2_000_000) * 1e-9 if remaining > 300_000 else 0)
            if -remaining > 5_000_000:
                late += 1  # decoding fell behind the recording
            stamp = now_raw() - delay
            dst.write(HEADER.pack(magic, stamp, stamp + (right - left), left_seq, right_seq))
            dst.write(image)
            dst.flush()
            written += 1
    except BrokenPipeError:
        pass
    print(f"pace_nir_pairs: wrote {written} pairs, {late} more than 5 ms late", file=sys.stderr)


if __name__ == "__main__":
    main()
