#!/usr/bin/env python3
"""Record I/Q from a KiwiSDR to a WAV file, now or at a set time.

Usage (from the project root):

    .venv/bin/python tools/record.py --host kiwisdr.local --freq 3580.5 --minutes 10
    .venv/bin/python tools/record.py --host kiwisdr.local --freq 3580.5 --at 20:58 --minutes 92 --name w1aw

`--freq` is the dial frequency in kHz, the centre of the recording. Put the
station of interest a kilohertz or so away from it. `--at` is a time of day
in UTC; one that has passed today means tomorrow. The file goes to captures/
with the start time and dial frequency in its name, which is where the
decoder reads the dial frequency from. AGC is off; the level is printed
once a minute so that clipping shows.

On a Mac the computer is kept from going to sleep while the program waits
and records (closing the lid still puts it to sleep).
"""
import argparse
import datetime
import os
import shutil
import signal
import subprocess
import sys
import time
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cwdecoder.kiwi import KiwiSource  # noqa: E402

FULL_SCALE = 32767.0


def wait_until(hhmm):
    now = datetime.datetime.now(datetime.timezone.utc)
    h, m = (int(v) for v in hhmm.split(":"))
    at = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if at <= now:
        at += datetime.timedelta(days=1)
    print("waiting until %s" % at.strftime("%Y-%m-%d %H:%M UTC"), flush=True)
    while True:
        left = (at - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        if left <= 0:
            return
        time.sleep(min(left, 30))


def stay_awake():
    """Keep a Mac from idle sleep for as long as this program runs: asleep, it records nothing."""
    tool = shutil.which("caffeinate") if sys.platform == "darwin" else None
    if tool:
        subprocess.Popen([tool, "-i", "-w", str(os.getpid())], stdin=subprocess.DEVNULL)   # ends when we do


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="KiwiSDR host name")
    ap.add_argument("--port", type=int, default=8073)
    ap.add_argument("--password", default="")
    ap.add_argument("--freq", type=float, required=True, help="dial frequency in kHz")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--at", metavar="HH:MM", help="start at this time of day, UTC")
    ap.add_argument("--gain", type=int, default=70, help="manual gain in dB")
    ap.add_argument("--name", default="rec", help="first part of the file name")
    ap.add_argument("--out", default="captures", help="directory to write to")
    args = ap.parse_args()

    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    stay_awake()
    if args.at:
        wait_until(args.at)
    source = KiwiSource(args.host, args.freq, args.port, args.password, gain=args.gain, name="cwdecoder-rec")
    fs = source.probe()
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H_%M_%SZ")
    path = os.path.join(args.out, "%s_%s_%.2f_iq.wav" % (args.name, stamp, args.freq))
    want = int(args.minutes * 60 * fs)
    written = clipped = 0
    peak, rssi, next_report, started = 0.0, -200.0, 60 * fs, time.time()
    out = wave.open(path, "wb")
    out.setnchannels(2)
    out.setsampwidth(2)
    out.setframerate(fs)
    print("recording %s, %d samples per second, gain %d dB" % (path, fs, args.gain), flush=True)
    try:
        while written < want:
            try:
                for block in source.blocks():
                    block = block[:want - written]
                    iq = np.empty(2 * len(block), dtype="<i2")
                    iq[0::2], iq[1::2] = block.real, block.imag
                    out.writeframesraw(iq.tobytes())
                    written += len(block)
                    top = float(max(np.abs(block.real).max(), np.abs(block.imag).max())) if len(block) else 0.0
                    peak, rssi = max(peak, top), max(rssi, source.rssi or -200.0)
                    clipped += top >= FULL_SCALE - 1
                    if written >= next_report or written >= want:
                        print("%5.1f min  peak %5.1f dB below full scale  strongest %4.0f dBm%s" % (
                            written / fs / 60, -20 * np.log10(max(peak, 1.0) / FULL_SCALE), rssi,
                            "  CLIPPED in %d blocks" % clipped if clipped else ""), flush=True)
                        peak, rssi, clipped, next_report = 0.0, -200.0, 0, next_report + 60 * fs
                    if written >= want:
                        break
            except KeyboardInterrupt:
                raise
            except Exception as e:
                # The file has no gap where the connection dropped: times after this point run early.
                print("%5.1f min  connection lost (%s); %.0f s of wall time so far; reconnecting" % (
                    written / fs / 60, e, time.time() - started), flush=True)
                time.sleep(3)
    except KeyboardInterrupt:
        print("stopped", flush=True)
    finally:
        out.close()
    print("wrote %s, %.1f minutes" % (path, written / fs / 60), flush=True)


if __name__ == "__main__":
    main()
