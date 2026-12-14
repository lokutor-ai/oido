#pragma GCC optimize ("O2", "fp-contract=off")   /* added by arduino/sync_from_component.sh */
#include "sdkconfig.h"                             /* CONFIG_IDF_TARGET_ESP32S3: the SIMD kernels */
/* See oido_esp.h.
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor)
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <string.h>
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "oido_esp.h"
#include "tinyasr.h"

const void *oido_map_partition(const char *label, size_t *len)
{
    const esp_partition_t *p = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, label);
    uint32_t sz = 0;
    if (!p || p->size < 16 || esp_partition_read(p, 0, &sz, 4) != ESP_OK || sz == 0 || sz > p->size - 16) return NULL;
    const void *m = NULL;
    esp_partition_mmap_handle_t h;
    if (esp_partition_mmap(p, 0, (sz + 16 + 0xFFFF) & ~0xFFFFu, ESP_PARTITION_MMAP_DATA, &m, &h) != ESP_OK) return NULL;
    if (len) *len = sz;
    return (const uint8_t *)m + 16;
}

static size_t s_keep_internal;
static void *esp_alloc16(size_t n, int kind)
{
    void *p = NULL;
    if (kind == 1 && heap_caps_get_free_size(MALLOC_CAP_INTERNAL) > n + s_keep_internal)
        p = heap_caps_aligned_alloc(16, n ? n : 16, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_aligned_alloc(16, n ? n : 16, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (!p) p = heap_caps_aligned_alloc(16, n ? n : 16, MALLOC_CAP_8BIT);
    if (p) memset(p, 0, n);
    return p;
}
static void esp_free16(void *p) { heap_caps_free(p); }

void oido_esp_alloc_init(size_t keep_internal)
{
    s_keep_internal = keep_internal;
    tasr_alloc = esp_alloc16;
    tasr_free = esp_free16;
}
