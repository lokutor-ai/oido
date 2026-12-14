#pragma GCC optimize ("O2", "fp-contract=off")   /* added by arduino/sync_from_component.sh */
#include "sdkconfig.h"                             /* CONFIG_IDF_TARGET_ESP32S3: the SIMD kernels */
/* See oido.h.
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor)
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "oido.h"
#include "tinyasr.h"
#include "tasr_nemo.h"
#include "tinyasr_lm.h"
#ifdef ESP_PLATFORM
#include "esp_timer.h"
static double now_ms(void) { return esp_timer_get_time() / 1000.0; }
#else
#include <time.h>
static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec / 1e6; }
#endif

#define F OIDO_FRAME

struct oido {
    oido_cfg_t c;
    tasr_nemo_t *m;
    tasr_lm_t *lm;
    tasr_decoder_t *dec;
    tasr_nemo_stream_t *st;
    uint8_t *snap;                       /* the recognizer's saved state (early finish) */
    int16_t (*pre)[F]; int npre_cap, npre, pw;   /* audio before the onset */
    int16_t (*held)[F]; int held_cap, nheld;     /* quiet frames held back after the tail */
    int16_t part[F]; int npart;          /* a frame being assembled */
    oido_state_t state;
    int onset, quiet, voiced, frames, waited, early, undone;
    double vsum;
    float noise, end_thr;
    double compute_ms, finish_ms;
    char text[1024];
    size_t mem;
};

static size_t g_count;
static void *(*g_alloc0)(size_t, int);
static void *count_alloc(size_t n, int kind) { g_count += n; return g_alloc0(n, kind); }

void oido_default_cfg(oido_cfg_t *c)
{
    memset(c, 0, sizeof *c);
    c->beam = 4; c->topk = 6; c->lm_weight = -1.f; c->lm_bonus = -1.f; c->left_frames = 64; c->wait_for_voice = 1;
    c->onset_ms = 60; c->preroll_ms = 400; c->end_ms = 520; c->early_ms = 160; c->tail_ms = 160; c->max_ms = 12000; c->no_speech_ms = 5000;
    c->min_level = 120.f; c->gain = 1.f; c->keyword_weight = 8.f;
}

static int ms2f(int ms) { return (ms + F / 16 - 1) / (F / 16); }   /* 20 ms frames, rounded up */

oido_t *oido_create(const oido_cfg_t *c)
{
    if (!c || !c->model) return NULL;
    g_alloc0 = tasr_alloc; g_count = 0; tasr_alloc = count_alloc;
    oido_t *o = (oido_t *)tasr_alloc(sizeof *o, 0);
    if (!o) { tasr_alloc = g_alloc0; return NULL; }
    memset(o, 0, sizeof *o);
    o->c = *c;
    o->m = tasr_nemo_load((const uint8_t *)c->model, c->model_len);
    if (!o->m || !tasr_nemo_stream_supported(o->m)) goto fail;
    if (c->lm) {
        tasr_lm_max_nodes = 4096;   /* spoken turns are short: a 4096-node prefix tree is ample */
        o->lm = tasr_lm_load((const uint8_t *)c->lm, c->lm_len);
        if (!o->lm) goto fail;
        o->dec = tasr_decoder_create(o->lm, 1025, c->beam > 0 ? c->beam : 4, c->topk > 0 ? c->topk : 6,
                                     c->lm_weight >= 0 ? c->lm_weight : tasr_lm_weight(o->lm, 0.5f), c->lm_bonus >= 0 ? c->lm_bonus : tasr_lm_bonus(o->lm, 1.0f));
        if (!o->dec) goto fail;
        if (c->keywords && c->keywords[0]) oido_set_keywords(o, c->keywords, c->keyword_weight);
    }
    o->st = tasr_nemo_stream_new(o->m, 0, c->left_frames > 0 ? c->left_frames : 64, o->dec);
    if (!o->st) goto fail;
    if (c->early_ms > 0) o->snap = (uint8_t *)tasr_alloc(tasr_nemo_stream_state_bytes(o->st), 0);   /* no memory: early finish off */
    o->npre_cap = ms2f(c->preroll_ms) + ms2f(c->onset_ms) + 1;
    o->held_cap = ms2f(c->end_ms) + 1;
    o->pre = tasr_alloc(sizeof(*o->pre) * o->npre_cap, 0);
    o->held = tasr_alloc(sizeof(*o->held) * o->held_cap, 0);
    if (!o->pre || !o->held) goto fail;
    o->noise = 40.f;
    o->mem = g_count;
    tasr_alloc = g_alloc0;
    oido_start(o);
    return o;
fail:
    tasr_alloc = g_alloc0;
    oido_destroy(o);
    return NULL;
}

void oido_start(oido_t *o)
{
    o->state = OIDO_WAITING; o->onset = o->quiet = o->voiced = o->frames = o->waited = o->early = o->undone = 0;
    o->npre = o->pw = o->nheld = o->npart = 0; o->vsum = 0; o->compute_ms = o->finish_ms = 0; o->text[0] = 0;
}

static void feed1(oido_t *o, const int16_t *f)
{
    const double t = now_ms();
    tasr_nemo_stream_feed(o->st, f, F);
    o->compute_ms += now_ms() - t;
    o->frames++;
}
static void tidy(char *s)   /* the model writes some compounds as two words: "to day" -> "today" */
{
    static const char *const J[][2] = { { " to morrow ", " tomorrow " }, { " to day ", " today " }, { " to night ", " tonight " } };
    char b[1100]; snprintf(b, sizeof b, " %s ", s);
    for (int k = 0; k < 3; k++)
        for (char *p; (p = strstr(b, J[k][0])) != NULL; ) {
            const size_t lf = strlen(J[k][0]), lt = strlen(J[k][1]);
            memmove(p + lt, p + lf, strlen(p + lf) + 1); memcpy(p, J[k][1], lt);
        }
    size_t n = strlen(b); while (n && b[n - 1] == ' ') b[--n] = 0;
    const char *q = b[0] == ' ' ? b + 1 : b; const size_t l = strlen(q) < 1023 ? strlen(q) : 1023; memmove(s, q, l); s[l] = 0;
}
static void finish(oido_t *o)
{
    const double t = now_ms();
    tasr_nemo_stream_finish(o->st, o->text, sizeof o->text);
    tidy(o->text);
    const double d = now_ms() - t;
    o->compute_ms += d; o->finish_ms = d;
}
static float rms(const int16_t *x)
{
    double e = 0; for (int i = 0; i < F; i++) e += (double)x[i] * x[i];
    return (float)sqrt(e / F);
}
static void begin_utterance(oido_t *o)
{
    tasr_nemo_stream_reset(o->st);
    o->state = OIDO_SPEAKING; o->quiet = 0; o->voiced = 1; o->nheld = 0;
    o->end_thr = fmaxf(o->noise * 2.f, o->c.min_level * 0.8f);
    for (int i = 0; i < o->npre; i++) feed1(o, o->pre[(o->pw - o->npre + i + o->npre_cap) % o->npre_cap]);
    o->npre = 0;
}

static void frame(oido_t *o, const int16_t *f)
{
    const float r = rms(f);
    if (o->state == OIDO_WAITING) {
        memcpy(o->pre[o->pw], f, sizeof o->pre[0]); o->pw = (o->pw + 1) % o->npre_cap; if (o->npre < o->npre_cap) o->npre++;
        const float thr = fmaxf(o->noise * 3.f, o->c.min_level);
        if (r < thr) {   /* the floor falls fast and rises slowly, within limits */
            o->onset = 0;
            o->noise += (r < o->noise ? 0.1f : 0.005f) * (r - o->noise);
            o->noise = fminf(60.f, fmaxf(15.f, o->noise));
            if (!o->c.wait_for_voice && ++o->waited >= ms2f(o->c.no_speech_ms)) { o->text[0] = 0; o->state = OIDO_DONE; }
            return;
        }
        if (++o->onset >= ms2f(o->c.onset_ms)) begin_utterance(o);
        return;
    }
    if (o->state != OIDO_SPEAKING) return;
    const int tail = ms2f(o->c.tail_ms), early = o->c.early_ms > 0 ? ms2f(o->c.early_ms) : 0, end = ms2f(o->c.end_ms);
    if (r >= o->end_thr) {
        if (o->early) { tasr_nemo_stream_restore(o->st, o->snap); o->early = 0; o->undone++; }
        for (int i = 0; i < o->nheld; i++) feed1(o, o->held[i]);   /* the quiet frames held back, then this one */
        o->nheld = 0; o->quiet = 0; o->voiced++; o->vsum += r;
        feed1(o, f);
    } else {
        o->quiet++;
        if (o->quiet <= tail) feed1(o, f);
        else if (o->nheld < o->held_cap) memcpy(o->held[o->nheld++], f, sizeof o->held[0]);
        if (early && o->snap && o->quiet == early && !o->early) {   /* finish now; the rest of the silence is only watched */
            tasr_nemo_stream_save(o->st, o->snap);
            finish(o);
            o->early = 1;
        }
    }
    if (o->quiet >= end || o->frames + o->nheld >= ms2f(o->c.max_ms)) {
        if (!o->early) finish(o);
        o->state = OIDO_DONE;
    }
}

oido_state_t oido_feed(oido_t *o, const int16_t *pcm, int n)
{
    if (!o) return OIDO_ERROR;
    while (n > 0 && o->state != OIDO_DONE) {
        const int k = F - o->npart < n ? F - o->npart : n;
        memcpy(o->part + o->npart, pcm, sizeof(int16_t) * k);
        o->npart += k; pcm += k; n -= k;
        if (o->npart == F) {
            o->npart = 0;
            if (o->c.gain != 1.f && o->c.gain > 0) for (int i = 0; i < F; i++) { const float v = o->part[i] * o->c.gain; o->part[i] = (int16_t)(v > 32767.f ? 32767 : v < -32768.f ? -32768 : v); }
            frame(o, o->part);
        }
    }
    return o->state;
}

const char *oido_text(oido_t *o)
{
    if (o->state == OIDO_SPEAKING && !o->early) tasr_nemo_stream_text(o->st, o->text, sizeof o->text);
    return o->text;
}

void oido_stats(const oido_t *o, oido_stats_t *s)
{
    memset(s, 0, sizeof *s);
    s->audio_s = o->frames * (F / 16000.f); s->compute_ms = (float)o->compute_ms; s->finish_ms = (float)o->finish_ms;
    s->early = o->early; s->undone = o->undone; s->noise = o->noise; s->end_threshold = o->end_thr;
    s->voice_level = o->voiced > 1 ? (float)(o->vsum / (o->voiced - 1)) : 0.f;
}

int oido_set_keywords(oido_t *o, const char *keywords, float weight)
{
    if (!o || !o->dec) return -1;
    const char *const *piece; const uint8_t *piece_len;
    tasr_nemo_pieces(o->m, &piece, &piece_len);
    return tasr_decoder_boost(o->dec, piece, piece_len, keywords, weight);
}

size_t oido_memory(const oido_t *o) { return o ? o->mem : 0; }

void oido_destroy(oido_t *o)
{
    if (!o) return;
    if (o->st) tasr_nemo_stream_free(o->st);
    if (o->dec) tasr_decoder_free(o->dec);
    if (o->snap) tasr_free(o->snap);
    if (o->pre) tasr_free(o->pre);
    if (o->held) tasr_free(o->held);
    if (o->lm) tasr_lm_free(o->lm);
    if (o->m) tasr_nemo_free(o->m);
    tasr_free(o);
}
