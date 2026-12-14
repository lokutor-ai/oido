/* Listen: speech in from an I2S MEMS microphone, text out on the serial monitor. ESP32-S3 with 8 MB PSRAM, arduino-esp32 3.x.
 *
 * Tools menu: Board "ESP32S3 Dev Module", PSRAM "OPI PSRAM", Flash Size "8MB" or more. The partitions.csv in this folder
 * is used automatically; it has two data partitions for the model files, which you write once with esptool (see README.md).
 * Microphone: INMP441 or similar, SCK -> GPIO 4, WS -> GPIO 5, SD -> GPIO 6, L/R -> GND, VDD -> 3.3 V.
 *
 * The model files are CC BY-NC-SA 4.0 (non-commercial use only); a product needs a license from Lokutor (lokutor.com).
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor). SPDX-License-Identifier: GPL-3.0-or-later */
#include <ESP_I2S.h>
#include <LokutorOido.h>
#include <esp_heap_caps.h>
#include <freertos/stream_buffer.h>

const int PIN_BCLK = 4, PIN_WS = 5, PIN_DIN = 6;
const float GAIN = 1.0f;             // a near voice should reach an RMS of 1,000-3,000 (printed after each utterance)
const char *KEYWORDS = NULL;         // e.g. "lokutor, turn on the lamp": words the recognizer should prefer

I2SClass i2s;
static StreamBufferHandle_t ring;    // 4 s of audio: speech keeps arriving while the recognizer works
static oido_t *recognizer;

// Microphone -> ring buffer, 20 ms at a time. 32-bit slots with 24-bit samples -> 16-bit, DC removed. A full ring drops audio.
static void captureTask(void *)
{
    static int32_t raw[320];
    static int16_t pcm[320];
    float dc = 0.f;
    for (;;) {
        const size_t got = i2s.readBytes((char *)raw, sizeof raw);
        const int n = got / 4;
        for (int i = 0; i < n; i++) {
            const float x = (float)(raw[i] >> 8) / 256.0f;
            dc += 0.001f * (x - dc);
            const float y = x - dc;
            pcm[i] = (int16_t)(y > 32767.f ? 32767.f : (y < -32768.f ? -32768.f : y));
        }
        xStreamBufferSend(ring, pcm, n * 2, 0);
    }
}

// Ring buffer -> recognizer: everything that has arrived, then the text of each utterance.
static void listenTask(void *)
{
    static int16_t buf[16000];
    for (;;) {
        oido_start(recognizer);
        Serial.println("LISTENING");
        oido_state_t s = OIDO_WAITING;
        while (s != OIDO_DONE) {
            const size_t got = xStreamBufferReceive(ring, buf, sizeof buf, pdMS_TO_TICKS(500));
            if (got) s = oido_feed(recognizer, buf, got / 2);
        }
        oido_stats_t st;
        oido_stats(recognizer, &st);
        Serial.printf("TEXT | %s\n", oido_text(recognizer));
        Serial.printf("INFO | %.2f s of speech, recognizer %.0f ms (%.2f x real time), voice level %.0f\n", st.audio_s, st.compute_ms,
                      st.audio_s > 0 ? st.compute_ms / 1000 / st.audio_s : 0, st.voice_level);
    }
}

void setup()
{
    Serial.begin(115200);
    delay(500);
    if (!psramFound()) { Serial.println("ERROR | no PSRAM: choose an ESP32-S3 with 8 MB PSRAM and enable it in the Tools menu"); return; }
    oido_esp_alloc_init(48 * 1024);
    size_t mn = 0, ln = 0;
    const void *model = oido_map_partition("oido_model", &mn), *lm = oido_map_partition("oido_lm", &ln);
    if (!model) { Serial.println("ERROR | no model in partition oido_model: write it with esptool (README.md)"); return; }
    oido_cfg_t c;
    oido_default_cfg(&c);
    c.model = model; c.model_len = mn;
    c.lm = lm; c.lm_len = lm ? ln : 0;
    c.gain = GAIN;
    c.keywords = KEYWORDS;
    recognizer = oido_create(&c);
    if (!recognizer) { Serial.println("ERROR | the recognizer could not be created (model file or memory)"); return; }
    Serial.printf("READY | model %u KB, language model %u KB, %u KB allocated\n", (unsigned)(mn >> 10), (unsigned)(ln >> 10),
                  (unsigned)(oido_memory(recognizer) >> 10));

    i2s.setPins(PIN_BCLK, PIN_WS, -1, PIN_DIN);
    if (!i2s.begin(I2S_MODE_STD, 16000, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO, I2S_STD_SLOT_LEFT)) {
        Serial.println("ERROR | I2S microphone");
        return;
    }
    ring = xStreamBufferCreateWithCaps(16000 * 2 * 4, 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    xTaskCreatePinnedToCore(captureTask, "mic", 4096, NULL, configMAX_PRIORITIES - 1, NULL, 0);
    xTaskCreatePinnedToCore(listenTask, "listen", 16384, NULL, 5, NULL, 1);
}

void loop() { vTaskDelay(portMAX_DELAY); }
