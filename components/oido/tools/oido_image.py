#!/usr/bin/env python3
"""Wrap an Oído model file for a flash partition: [u32 little-endian size][12 zero bytes][file].
  python oido_image.py oido_v2b.tnm oido_model.bin
  python -m esptool --chip esp32s3 write_flash <partition offset> oido_model.bin
oido_map_partition() (include/oido_esp.h) reads this layout.
SPDX-License-Identifier: GPL-3.0-or-later. The model files themselves are CC BY-NC-SA 4.0 (non-commercial); see README.md."""
import struct, sys

src, dst = sys.argv[1], sys.argv[2]
data = open(src, "rb").read()
with open(dst, "wb") as f:
    f.write(struct.pack("<I", len(data)) + b"\0" * 12 + data)
print(f"{dst}: {len(data)} bytes of {src}")
