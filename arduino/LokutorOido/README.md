# LokutorOido (Arduino)

Offline English speech recognition on an ESP32-S3 with Arduino: microphone in, text out, on the chip, with no network and
no command list. It is the Oído engine ([github.com/lokutor-ai/oido](https://github.com/lokutor-ai/oido)), the same code as
the ESP-IDF component in `components/oido`, packaged for arduino-esp32 3.x.

**License, in short:** the code is GPLv3. The model files are **not** included and are licensed for
**non-commercial use only** (CC BY-NC-SA 4.0). A product needs a commercial license from Lokutor. See
[Licensing](#licensing).

## You need

- An ESP32-S3 board with **8 MB of PSRAM** (octal) and **8 MB of flash** or more, e.g. ESP32-S3-DevKitC-1 N8R8 or N16R8.
- arduino-esp32 **3.x** (Boards Manager: "esp32" by Espressif).
- An I2S MEMS microphone (INMP441 or similar): SCK -> GPIO 4, WS -> GPIO 5, SD -> GPIO 6, L/R -> GND.
- Python with `esptool` (`pip install esptool`) to write the model files once.

## Install

Copy the `LokutorOido` folder into your Arduino `libraries` folder (or zip it and use *Sketch > Include Library > Add .ZIP Library*).

## Write the model files (once)

The model files are not part of the library. By downloading them you accept their license (CC BY-NC-SA 4.0, non-commercial)
and [Lokutor's terms of use](https://github.com/lokutor-ai/oido/blob/main/models/TERMS.md).

```bash
base=https://raw.githubusercontent.com/lokutor-ai/oido/c8d60325ba8bffd4bad65a9ac63c713ee64d1aae/models
curl -LO $base/oido_v2b.tnm      # acoustic model, 5.9 MB, SHA-256 9e8b4091...35066
curl -LO $base/oido_v2.tlm       # language model, 1.3 MB, SHA-256 8329a4c9...91283
python tools/oido_image.py oido_v2b.tnm oido_model.bin
python tools/oido_image.py oido_v2.tlm oido_lm.bin
python -m esptool --chip esp32s3 -p PORT write_flash 0x110000 oido_model.bin 0x6C0000 oido_lm.bin
```

The offsets are those of `examples/Listen/partitions.csv`. Uploading a sketch does not erase them.

## Run the example

*File > Examples > LokutorOido > Listen*. Tools menu: Board **ESP32S3 Dev Module**, PSRAM **OPI PSRAM**, Flash Size **8MB**
(or your board's size). The sketch folder's `partitions.csv` is used automatically. Open the serial monitor at 115200:

```
READY | model 5792 KB, language model 1258 KB, ... KB allocated
LISTENING
TEXT | turn on the kitchen light
INFO | 1.92 s of speech, recognizer ... ms (... x real time), voice level ...
```

If the voice level of a near voice is far below 1,000, raise `GAIN` in the sketch.

## API

The C API (`oido.h`, `oido_esp.h`) is described in the ESP-IDF component's
[README](https://github.com/lokutor-ai/oido/tree/main/components/oido): `oido_create`, `oido_start`, `oido_feed`
(16 kHz mono 16-bit), `oido_text`, `oido_set_keywords` (keyword boosting), `oido_stats`, `oido_destroy`.
`oido_feed()` computes while it is called, so capture audio in a separate task into a ring buffer, as the example does.

## Memory and speed

Measured with ESP-IDF on an ESP32-S3-WROOM-1-N16R8 (240 MHz, one core used); see the component's README for the details
and conditions. Flash: 5.9 MB + 1.3 MB, read in place. RAM: about 2.2 MB of PSRAM and about 210 KB of internal RAM.
Streaming real-time factor 0.54 with beam 2 / top 3. LibriSpeech test-clean / test-other word errors with the language
model: 9.74 / 21.28 % (beam 4, top 6). English only.

**Not measured with Arduino.** The library compiles the engine with the same optimization options as ESP-IDF (a pragma at
the top of each file), but the Arduino build itself has not been benchmarked.

## Licensing

- **Code** (this library): **GNU GPL v3 or later** ([LICENSE](LICENSE)). A sketch that includes it is a work based on it:
  if you distribute the firmware, you must do so under the GPL, with its source code.
- **Model files** (`oido_v2b.tnm`, `oido_v2.tlm`): **CC BY-NC-SA 4.0** plus
  [Lokutor's terms of use](https://github.com/lokutor-ai/oido/blob/main/models/TERMS.md). **Not for commercial use**:
  products and devices, paid services and internal business use need a written license from Lokutor.

**Products need a commercial license** from [Lokutor](https://lokutor.com) (models, and the code without the GPL's
obligations if you prefer): a **free 60-day evaluation** for internal testing, a **maker license** for small companies and
small production runs, and **product licenses** for brands and manufacturers.

Research, education, personal and hobby projects are welcome under the non-commercial terms. Questions, small companies,
schools: **contact@lokutor.com**.

The models are adapted from NVIDIA's `stt_en_conformer_ctc_small` (CC-BY-4.0); attributions are in
[NOTICE](https://github.com/lokutor-ai/oido/blob/main/NOTICE).

Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor), Madrid.
