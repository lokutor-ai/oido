/* Oído listen example: speech in, text out, on one ESP32-S3.
 *
 * The audio comes from an I2S MEMS microphone, or from a computer over USB (usb_listen.py, no microphone needed). A capture task
 * fills a ring buffer; the recognition task gives oido_feed() everything that has arrived and prints the text of each utterance.
 * In your firmware, call oido_start() after your wake word (cfg.wait_for_voice = 0) and use the text however you like.
 * The model files are CC BY-NC-SA 4.0 (non-commercial); a product needs a license from Lokutor (see the component's README).
 *
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor)
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <stdio.h>
#include <string.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/stream_buffer.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "sdkconfig.h"
#include "oido.h"
#include "oido_esp.h"
#if CONFIG_OIDO_SOURCE_I2S
#include "driver/i2s_std.h"
#else
#include "driver/usb_serial_jtag.h"
#endif

#define RING_BYTES (16000 * 2 * 4)   /* 4 s of audio: speech keeps arriving while the recognizer works */
static StreamBufferHandle_t s_ring;

#if CONFIG_OIDO_SOURCE_I2S
static void capture_task(void *arg)
{
    i2s_chan_handle_t rx = arg;
    static int32_t raw[320]; static int16_t pcm[320];
    float dc = 0.f;
    for (;;) {
        size_t got = 0;
        i2s_channel_read(rx, raw, sizeof raw, &got, portMAX_DELAY);
        const int n = (int)(got / 4);
        for (int i = 0; i < n; i++) {   /* 24-bit left-justified -> 16-bit, DC removed */
            const float x = (float)(raw[i] >> 8) / 256.0f;
            dc += 0.001f * (x - dc);
            const float y = x - dc;
            pcm[i] = (int16_t)(y > 32767.f ? 32767.f : (y < -32768.f ? -32768.f : y));
        }
        xStreamBufferSend(s_ring, pcm, n * 2, 0);   /* full ring: audio is dropped, never blocks the microphone */
    }
}
static void source_start(void)
{
    i2s_chan_handle_t rx;
    i2s_chan_config_t cc = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    cc.dma_desc_num = 8; cc.dma_frame_num = 320;
    ESP_ERROR_CHECK(i2s_new_channel(&cc, NULL, &rx));
    i2s_std_config_t sc = {
        .clk_cfg = I2S_STD_CLK_DEFAULT_CONFIG(16000),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_MONO),
        .gpio_cfg = { .mclk = I2S_GPIO_UNUSED, .bclk = CONFIG_OIDO_I2S_BCLK, .ws = CONFIG_OIDO_I2S_WS, .dout = I2S_GPIO_UNUSED, .din = CONFIG_OIDO_I2S_DIN },
    };
    sc.slot_cfg.slot_mask = I2S_STD_SLOT_LEFT;
    ESP_ERROR_CHECK(i2s_channel_init_std_mode(rx, &sc));
    ESP_ERROR_CHECK(i2s_channel_enable(rx));
    xTaskCreatePinnedToCore(capture_task, "mic", 4096, rx, configMAX_PRIORITIES - 1, NULL, 0);
    printf("SOURCE | I2S microphone: BCLK %d, WS %d, DIN %d\n", CONFIG_OIDO_I2S_BCLK, CONFIG_OIDO_I2S_WS, CONFIG_OIDO_I2S_DIN);
}
#else
/* the computer sends lines "A <base64 of 16-bit 16 kHz mono PCM>" (usb_listen.py) */
static int b64v(int c) { return c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1; }
static void usb_task(void *arg)
{
    (void)arg;
    static char line[4096]; int n = 0; static uint8_t buf[512]; static uint8_t pcm[3072];
    for (;;) {
        const int got = usb_serial_jtag_read_bytes(buf, sizeof buf, portMAX_DELAY);
        for (int i = 0; i < got; i++) {
            const char ch = (char)buf[i];
            if (ch != '\n') { if (n < (int)sizeof line - 1) line[n++] = ch; continue; }
            line[n] = 0;
            if (n > 2 && line[0] == 'A' && line[1] == ' ') {
                int o = 0; uint32_t acc = 0; int bits = 0;
                for (int k = 2; k < n && o < (int)sizeof pcm; k++) {
                    const int v = b64v((unsigned char)line[k]); if (v < 0) continue;
                    acc = acc << 6 | (uint32_t)v; bits += 6;
                    if (bits >= 8) { bits -= 8; pcm[o++] = (uint8_t)(acc >> bits); }
                }
                xStreamBufferSend(s_ring, pcm, o & ~1, 0);
            }
            n = 0;
        }
    }
}
static void source_start(void)
{
    usb_serial_jtag_driver_config_t uj = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    uj.rx_buffer_size = 8192; uj.tx_buffer_size = 4096;
    usb_serial_jtag_driver_install(&uj);
    xTaskCreatePinnedToCore(usb_task, "usb_in", 6144, NULL, configMAX_PRIORITIES - 2, NULL, 0);
    printf("SOURCE | audio from the computer over USB (usb_listen.py)\n");
}
#endif

static void listen_task(void *arg)
{
    oido_t *o = arg;
    static int16_t buf[16000];   /* up to 1 s per call: whatever has arrived */
    for (;;) {
        oido_start(o);
        printf("LISTENING\n");
        oido_state_t s = OIDO_WAITING;
        int64_t t_last = 0;
        while (s != OIDO_DONE) {
            size_t got = xStreamBufferReceive(s_ring, buf, sizeof buf, pdMS_TO_TICKS(500));
            if (!got) continue;
            t_last = esp_timer_get_time() - (int64_t)xStreamBufferBytesAvailable(s_ring) * 1000000 / 32000;   /* when that audio had arrived */
            s = oido_feed(o, buf, (int)(got / 2));
        }
        oido_stats_t st; oido_stats(o, &st);
        printf("TEXT | %s\n", oido_text(o));
        printf("INFO | %.2f s of speech, recognizer %.0f ms (%.2f x real time), text ready %.0f ms after the last audio it needed, voice level %.0f%s\n",
               st.audio_s, st.compute_ms, st.audio_s > 0 ? st.compute_ms / 1000 / st.audio_s : 0, (esp_timer_get_time() - t_last) / 1000.0, st.voice_level,
               st.early ? ", finished early" : "");
    }
}

void app_main(void)
{
    printf("\n==== Oído listen example ====\n");
    oido_esp_alloc_init(48 * 1024);   /* small hot buffers in internal RAM while more than 48 KB of it stay free, the rest in PSRAM */
    size_t mn = 0, ln = 0;
    const void *model = oido_map_partition("oido_model", &mn), *lm = oido_map_partition("oido_lm", &ln);
    if (!model) { printf("ERROR | no model in partition oido_model: see the README (CONFIG_OIDO_FLASH_MODELS or tools/oido_image.py)\n"); return; }
    oido_cfg_t c; oido_default_cfg(&c);
    c.model = model; c.model_len = mn; c.lm = lm; c.lm_len = lm ? ln : 0;
    c.gain = CONFIG_OIDO_GAIN_X10 / 10.f;
    c.keywords = CONFIG_OIDO_KEYWORDS;
#if !CONFIG_OIDO_EARLY
    c.early_ms = 0;
#endif
    const size_t f0 = heap_caps_get_free_size(MALLOC_CAP_SPIRAM), i0 = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    const int64_t t0 = esp_timer_get_time();
    oido_t *o = oido_create(&c);
    if (!o) { printf("ERROR | the recognizer could not be created (model file or memory)\n"); return; }
    printf("READY | model %u KB, language model %u KB (both read from flash), %u KB of PSRAM and %u KB of internal RAM used, %.0f ms\n",
           (unsigned)(mn >> 10), (unsigned)(ln >> 10), (unsigned)((f0 - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) >> 10),
           (unsigned)((i0 - heap_caps_get_free_size(MALLOC_CAP_INTERNAL)) >> 10), (esp_timer_get_time() - t0) / 1000.0);
    s_ring = xStreamBufferCreateWithCaps(RING_BYTES, 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    source_start();
    xTaskCreatePinnedToCoreWithCaps(listen_task, "listen", 16384, o, 5, NULL, 1, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
}
