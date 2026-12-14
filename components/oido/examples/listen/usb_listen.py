#!/usr/bin/env python3
"""Talk to the listen example built with the USB audio source: the computer's microphone (or WAV files) streamed to the chip, text back.
  pip install pyserial numpy sounddevice
  python usb_listen.py PORT                 live microphone (speak after LISTENING)
  python usb_listen.py PORT a.wav b.wav     WAV files at real-time pace (16-bit; 16 kHz, or resampled), one utterance each
PORT: COM5 on Windows, /dev/ttyACM0 on Linux, /dev/cu.usbmodem101 on a Mac (the ESP32-S3's own USB port).
Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor). SPDX-License-Identifier: GPL-3.0-or-later"""
import base64, statistics, sys, threading, time, wave
import numpy as np, serial
port, files = sys.argv[1], sys.argv[2:]
s = serial.Serial(); s.port, s.baudrate, s.timeout = port, 115200, 0.05; s.dtr = False; s.rts = False; s.open()
lock = threading.Lock(); listening = threading.Event(); texts = []; t_text = []
def reader():
    buf = b""
    while True:
        buf += s.read(4096)
        while b"\n" in buf:
            l, buf = buf.split(b"\n", 1); l = l.decode("utf-8", "replace").rstrip("\r")
            if l.startswith("LISTENING"): listening.set()
            if l.startswith(("TEXT", "INFO", "READY", "ERROR", "SOURCE")): print(l, flush=True)
            if l.startswith("TEXT"): texts.append(l[7:]); t_text.append(time.time())
threading.Thread(target=reader, daemon=True).start()
def send(pcm16):
    with lock: s.write(b"A " + base64.b64encode(pcm16.astype("<i2").tobytes()) + b"\n")
def pace(x):
    t = time.time()
    for i in range(0, len(x), 320):
        send(x[i:i + 320]); t += 0.02; time.sleep(max(0, t - time.time()))
listening.wait(5)   # (the board may have printed LISTENING before this script opened the port)
t0 = time.time()
while not texts and time.time() - t0 < 0.5: pass
if files:
    delays = []
    for f in files:
        w = wave.open(f); sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).reshape(-1, ch).mean(1)
        if sr != 16000: x = np.interp(np.arange(int(len(x) * 16000 / sr)) * sr / 16000, np.arange(len(x)), x)
        n0 = len(texts); listening.clear()
        pace(np.zeros(8000)); pace(x.astype(np.int16))
        t = time.time(); t_end = t   # the end of the recording (its last word, plus whatever silence the file has)
        while len(texts) == n0 and time.time() - t < 6: pace(np.zeros(320))
        if len(texts) > n0: delays.append(t_text[-1] - t_end)
        print(f"{f}\t{texts[-1] if len(texts) > n0 else '(nothing)'}" + (f"\t[{1000 * delays[-1]:.0f} ms after the end of the file]" if len(texts) > n0 else ""), flush=True)
        listening.wait(5)
    if delays: print(f"text after the end of the recording: median {1000 * statistics.median(delays):.0f} ms, longest {1000 * max(delays):.0f} ms over {len(delays)} files")
else:
    import sounddevice as sd
    print("speak; Ctrl-C to stop")
    with sd.InputStream(samplerate=16000, channels=1, dtype="int16", blocksize=320, callback=lambda i, n, t, st: send(i[:, 0].copy())):
        try:
            while True: time.sleep(0.5)
        except KeyboardInterrupt: pass
