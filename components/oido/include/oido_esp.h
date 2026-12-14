/* Oído on ESP-IDF: model files in flash partitions, and where the recognizer's memory goes.
 *
 *   oido_esp_alloc_init(48 * 1024);                      // before oido_create()
 *   size_t mn, ln;
 *   const void *model = oido_map_partition("oido_model", &mn), *lm = oido_map_partition("oido_lm", &ln);
 *
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor)
 * SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef OIDO_ESP_H
#define OIDO_ESP_H
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* Memory-maps a data partition written by tools/oido_image.py (or by `idf.py flash` with CONFIG_OIDO_FLASH_MODELS):
 * [u32 size][12 zero bytes][file]. Returns the file (16-byte aligned) and its size, or NULL if the partition is missing or empty.
 * The mapping stays for the life of the program. */
const void *oido_map_partition(const char *label, size_t *len);

/* The recognizer's small, frequently used buffers go to internal RAM while more than keep_internal bytes of it stay free;
 * everything else goes to PSRAM. Call before oido_create(). Without it, the engine uses malloc(). */
void oido_esp_alloc_init(size_t keep_internal);

#ifdef __cplusplus
}
#endif
#endif
