# Oído for ESP-IDF (`lokutor/oido`)

Offline English speech recognition on an ESP32-S3: 16 kHz audio in, text out, on the chip, with no network, no
command list and no neural accelerator. Any sentence, not only fixed commands. This component is the Oído engine
from [github.com/lokutor-ai/oido](https://github.com/lokutor-ai/oido) with a five-function API (`oido.h`), an end-of-utterance
detector, keyword boosting, and an example.

**License, in short:** the code is GPLv3. The model files are **not** included and are licensed for
**non-commercial use only** (CC BY-NC-SA 4.0). A product needs a commercial license from Lokutor. See
[Licensing](#licensing).

## Requirements

- ESP32-S3 with **8 MB of PSRAM** (octal, e.g. ESP32-S3-WROOM-1 N8R8 / N16R8) and **8 MB of flash** or more.
- ESP-IDF 5.3 or later (built with 5.5.1).
- A model in a flash partition: `oido_v2b.tnm` (5.9 MB) and, optionally, the language model `oido_v2.tlm` (1.3 MB). Both are
  read in place from flash, not copied to RAM.

## Quick start

```bash
cd examples/listen          # or, once the component is in the ESP Component Registry: idf.py create-project-from-example "lokutor/oido:listen"
# The model files are non-commercial (CC BY-NC-SA 4.0). This line downloads them and makes `idf.py flash` write them:
idf.py -D SDKCONFIG_DEFAULTS="sdkconfig.defaults;sdkconfig.models" set-target esp32s3
idf.py menuconfig          # "Oído listen example": audio source (USB from a computer, or an I2S microphone), pins, gain
idf.py -p PORT flash monitor
```

The example has two audio sources (`idf.py menuconfig` → *Oído listen example* → *Audio source*):

- **USB (default, no microphone needed):** a computer streams audio to the board over the ESP32-S3's own USB port.
  `python usb_listen.py PORT` (in the example's folder) sends your computer's microphone; `python usb_listen.py PORT a.wav b.wav`
  sends recordings.
- **I2S microphone** (INMP441 or similar; default pins BCLK 4, WS 5, SD 6; L/R to GND).

It prints one line per utterance:

```
TEXT | turn on the kitchen light
INFO | 1.92 s of speech, recognizer ... ms (... x real time), text ready ... ms after the last audio it needed, voice level ...
```

## In your firmware

```c
#include "oido.h"
#include "oido_esp.h"

oido_esp_alloc_init(48 * 1024);                     // hot buffers in internal RAM while 48 KB stay free, the rest in PSRAM
size_t mn, ln;
oido_cfg_t c; oido_default_cfg(&c);
c.model = oido_map_partition("oido_model", &mn); c.model_len = mn;
c.lm    = oido_map_partition("oido_lm", &ln);    c.lm_len = c.lm ? ln : 0;
c.wait_for_voice = 0;                               // after a wake word: speech is expected at once
oido_t *o = oido_create(&c);

oido_start(o);                                      // e.g. when your wake word fires
while (oido_feed(o, pcm, n) != OIDO_DONE)           // 16 kHz mono 16-bit; pass everything that has arrived since the last call
    n = read_more_audio(pcm);
printf("%s\n", oido_text(o));
```

`oido_feed()` computes while it is called, so capture audio in a separate, higher-priority task into a ring buffer of at
least 2 s, and pass it everything that has arrived (the example does this). Do not feed the device's own speaker output:
pause recognition while it plays. Partitions: see `examples/listen/partitions.csv` (an 8 MB layout); the model partition
needs 0x5B0000 bytes and the language-model partition 0x140000.

### Keyword boosting

Names and product words that the general model rarely hears can be preferred during the beam search:

```c
c.keywords = "lokutor, turn on the lamp";   // comma-separated words or phrases
c.keyword_weight = 8;                       // default
// or at run time, between utterances:
oido_set_keywords(o, "kitchen, living room", 8);
```

A keyword earns its credit only as it is recognized, and keeps it only when the whole word or phrase is completed, so
partial matches do not pull other words towards it. It needs the language model (beam search). We have not published
measurements of it; test it on your own recordings and words.

## Memory and speed

Measured on an ESP32-S3-WROOM-1-N16R8 (240 MHz, one core used), with `oido_v2b.tnm` and `oido_v2.tlm`; the figures come
from the Oído repository ([README, "Real time (v2)"](https://github.com/lokutor-ai/oido#real-time-v2)) unless stated.

| | |
|---|---|
| Flash | model 5.9 MB + language model 1.3 MB, read in place; the listen example's app is about 0.3 MB |
| RAM | about 2.2 MB of PSRAM (recognizer state, beam search, early finish) and about 210 KB of internal RAM in the listen example; `oido_memory()` and the example's `READY` line report it |
| CPU | one core while listening, nothing between utterances. Streaming real-time factor 0.54 (beam 2, top 3: set `c.beam = 2; c.topk = 3`). The default beam 4 / top 6 is more accurate and slower; its speed with this model was not published separately |
| Delay | final text 259 ms (159-391) after the end of speech as the engine receives it, audio at real-time speed, beam 2 / top 3, 8 clips; with `oido.h` the end-of-utterance detector decides when speech has ended (`end_ms`, 520 ms of silence by default; the text is completed early, after `early_ms` = 160 ms, and redone if the speaker goes on). With the listen example (USB audio, beam 4 / top 6, 100 test recordings) the text was ready a median of 0.69 s (longest 0.94 s) after the end of each recording, including that 520 ms wait |
| Accuracy | LibriSpeech test-clean / test-other word error rate, streaming 0.64 s chunks, with the language model: 9.74 / 21.28 % (beam 4, top 6) and 10.63 / 22.42 % (beam 2, top 3); greedy (no language model) 13.43 / 26.10 % |

Streaming costs accuracy: noisy ("other") speech stays above 10 % word errors. English only. Not measured: far-field
microphones, noisy rooms, your device's audio path, children's voices.

## Models

The model files are not in this component. Two ways to get them onto the chip:

1. **At build time** (`CONFIG_OIDO_FLASH_MODELS`, off by default; `sdkconfig.models` in the example turns it on): the
   build downloads `oido_v2b.tnm` and `oido_v2.tlm` from [github.com/lokutor-ai/oido](https://github.com/lokutor-ai/oido/tree/main/models)
   at a fixed commit, checks their SHA-256, and `idf.py flash` writes them to the partitions `oido_model` and `oido_lm`
   (names configurable).
2. **By hand:** download the files from the same place, then
   `python tools/oido_image.py oido_v2b.tnm oido_model.bin` and
   `python -m esptool --chip esp32s3 write_flash 0x110000 oido_model.bin` (use your partition's offset; the same for the language model).

By downloading or using the model files you accept their license and Lokutor's
[terms of use](https://github.com/lokutor-ai/oido/blob/main/models/TERMS.md).

## Licensing

Oído has two parts, under two licenses.

- **Code** (this component: engine, `oido.h`, example, tools): **GNU GPL v3 or later** ([LICENSE](LICENSE)). You may use,
  modify and ship it under those terms; firmware that includes it must be distributed under the GPL with its
  corresponding source code (and, for consumer devices, the information needed to install modified firmware).
- **Model files** (`oido_v2b.tnm`, `oido_v2.tlm` and the other Oído models): **CC BY-NC-SA 4.0** plus
  [Lokutor's terms of use](https://github.com/lokutor-ai/oido/blob/main/models/TERMS.md). **Not for commercial use.**
  Commercial use includes products and devices, paid services and APIs, and internal business use. Files derived from the
  models (fine-tuned, quantized, converted) stay under the same license.

**Products need a commercial license** from [Lokutor](https://lokutor.com), which covers the models and, if you prefer,
the code without the GPL's obligations:

- a **free 60-day evaluation** for internal testing on your hardware;
- a **maker license** for small companies and small production runs;
- **product licenses** for brands and manufacturers, per unit or as an annual plan.

Research, education, personal and hobby projects are welcome under the non-commercial terms. If you are a small company,
a startup, a school or a research group, write to us: **contact@lokutor.com**.

The models are adapted from NVIDIA's `stt_en_conformer_ctc_small` (CC-BY-4.0); attributions and training data are listed in
[NOTICE](https://github.com/lokutor-ai/oido/blob/main/NOTICE) and
[models/LICENSE-WEIGHTS](https://github.com/lokutor-ai/oido/blob/main/models/LICENSE-WEIGHTS).

Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor), Madrid.
