"""Minimal KiwiSDR client: one receiver channel, I/Q samples.

Speaks the same WebSocket protocol as the open-source kiwiclient
(github.com/jks-prv/kiwiclient), reduced to what a live I/Q feed needs.
"""
import os
import struct
import time

import numpy as np
import websocket


class KiwiError(Exception):
    pass


_BADP = {
    "1": "bad password, or every channel that needs no password is busy",
    "2": "the receiver is still starting up; try again in a moment",
    "5": "the receiver does not allow several connections from one address",
    "6": "the receiver is updating its database; try again in a minute",
}


NOMINAL_RATES = (12000, 20250)


def nominal_rate(exact):
    """The receiver's nominal sample rate.

    It reports the rate its clock actually gives (11999.02, say). The
    difference from the nominal figure is a few parts in 100 000, far less
    than anything here resolves, and round numbers keep the layout the same
    from one receiver to the next.
    """
    near = min(NOMINAL_RATES, key=lambda r: abs(r - exact))
    return near if abs(near - exact) < 0.01 * near else int(round(exact))


class KiwiSource:
    """I/Q stream from a KiwiSDR.

    Iterate over `blocks()` to get complex64 arrays. `fs` holds the nominal
    sample rate once the receiver has reported it: 12000, or 20250 on a
    receiver set up for three wide channels. Unless given, the passband is
    5/6 of that rate (10 kHz of 12), centred on the dial frequency.
    """

    def __init__(self, host, freq_khz, port=8073, password="", low_cut=None, high_cut=None,
                 agc=False, gain=70, name="cwdecoder", timeout=10.0):
        self.host, self.port, self.freq_khz = host, port, freq_khz
        self.password, self.low_cut, self.high_cut = password, low_cut, high_cut
        self.agc, self.gain, self.name, self.timeout = agc, gain, name, timeout
        self.fs = None
        self.exact_fs = None
        self.rssi = None           # dBm, from the receiver's S-meter
        self.expected_fs = None    # set by probe(); a stream at another rate is refused
        self._ws = None
        self._kept = None          # connection left open by probe(keep=True) for blocks() to carry on with
        self.description = "KiwiSDR %s:%d" % (host, port)

    def _send(self, ws, msg):
        ws.send(msg)

    def _connect(self):
        # The number names the session. Two programs that connect within the
        # same second must not pick the same one, or the second gets no answer.
        session = (int(time.time()) + 7919 * os.getpid()) & 0x7FFFFFFF
        url = "ws://%s:%d/%d/SND" % (self.host, self.port, session)
        ws = websocket.create_connection(url, timeout=self.timeout)
        self._send(ws, "SET auth t=kiwi p=%s" % self.password)
        return ws

    def probe(self, keep=False):
        """Connect just long enough to learn the receiver's sample rate, and return it.

        With `keep` the connection stays open and the next `blocks()` uses
        it: a receiver that belongs to someone else is then asked once, not
        twice in a row, which some of them refuse.
        """
        ws = self._connect()
        done = False
        try:
            deadline = time.time() + self.timeout
            while time.time() < deadline:
                frame = ws.recv()
                if isinstance(frame, str):
                    frame = frame.encode("latin-1")
                if frame[:3] == b"MSG":
                    self._on_message(ws, frame[4:].decode("utf-8", "replace"), configure=False)
                    if self.fs:
                        self.expected_fs = self.fs
                        if keep:
                            self._kept, done = ws, True
                        return self.fs
            raise KiwiError("the receiver did not report its sample rate")
        finally:
            if not done:
                ws.close()

    def blocks(self):
        ws, self._kept = self._kept, None
        try:
            if ws is None:
                ws = self._connect()
            else:
                self._configure(ws)
        except Exception:
            if ws is not None:
                ws.close()
            raise
        self._ws = ws
        try:
            last_keepalive = 0
            while True:
                frame = ws.recv()
                if isinstance(frame, str):
                    frame = frame.encode("latin-1")
                tag, body = frame[:3], frame[3:]
                if tag == b"MSG":
                    self._on_message(ws, body[1:].decode("utf-8", "replace"))
                elif tag == b"SND":
                    flags, seq = struct.unpack_from("<BI", body, 0)
                    smeter, = struct.unpack_from(">H", body, 5)
                    self.rssi = 0.1 * smeter - 127
                    data = body[7 + 10:]                  # skip the 10-byte GPS timestamp of I/Q frames
                    s = np.frombuffer(data, dtype=">i2", count=len(data) // 2).astype(np.float32)
                    if self.fs and len(s) >= 2:
                        yield (s[0::2] + 1j * s[1::2]).astype(np.complex64)
                    now = int(time.time())
                    if now != last_keepalive:            # the receiver drops silent clients
                        self._send(ws, "SET keepalive")
                        last_keepalive = now
        finally:
            self._ws = None
            ws.close()

    def close(self):
        """Drop the connection. `blocks()`, running in another thread, then ends with an error."""
        for ws in (self._ws, self._kept):
            if ws is None:
                continue
            try:
                ws.close()
            except Exception:
                pass

    def retune(self, freq_khz):
        """Move the dial. Safe to call from another thread while `blocks()` runs."""
        self.freq_khz = freq_khz
        ws = self._ws
        if ws is not None and self.fs:
            try:
                self._set_freq(ws)
            except Exception:
                pass                # the connection is going down; the next one starts on the new frequency

    def set_gain(self, gain):
        """Change the manual gain, in dB. Safe to call from another thread while `blocks()` runs."""
        self.gain = gain
        ws = self._ws
        if ws is not None and self.fs:
            try:
                self._set_gain(ws)
            except Exception:
                pass                # the next connection starts with the new gain

    def _set_gain(self, ws):
        self._send(ws, "SET agc=%d hang=0 thresh=-100 slope=6 decay=1000 manGain=%d" % (self.agc, self.gain))

    def _set_freq(self, ws):
        half = int(self.fs * 5 / 12)
        low = -half if self.low_cut is None else self.low_cut
        high = half if self.high_cut is None else self.high_cut
        self._send(ws, "SET mod=iq low_cut=%d high_cut=%d freq=%.3f" % (low, high, self.freq_khz))

    def _on_message(self, ws, text, configure=True):
        for item in text.split(" "):
            name, _, value = item.partition("=")
            if name == "too_busy":
                raise KiwiError("all %s receiver channels are in use" % value)
            if name == "down":
                raise KiwiError("the receiver is down")
            if name == "badp" and value != "0":
                raise KiwiError(_BADP.get(value, "connection refused (badp=%s)" % value))
            if name == "audio_rate":
                self._send(ws, "SET AR OK in=%d out=44100" % int(value))
            elif name == "sample_rate":
                self.exact_fs = float(value)
                self.fs = nominal_rate(self.exact_fs)
                if not configure:
                    return
                if self.expected_fs and self.fs != self.expected_fs:
                    raise KiwiError("the receiver now runs at %d samples per second, not %d: restart the decoder"
                                    % (self.fs, self.expected_fs))
                self._configure(ws)

    def _configure(self, ws):
        self._send(ws, "SET squelch=0 max=0")
        self._send(ws, "SET genattn=0")
        self._send(ws, "SET gen=0 mix=-1")
        self._set_freq(ws)
        self._set_gain(ws)
        self._send(ws, "SET compression=0")
        self._send(ws, "SET ident_user=%s" % self.name)
        self._send(ws, "SET keepalive")
