/* Oído: streaming English speech recognition on the ESP32-S3, as one small API.
 *
 *   oido_cfg_t c; oido_default_cfg(&c);
 *   c.model = <oido_v2b.tnm>; c.lm = <oido_v2.tlm>;                  (both can stay memory-mapped in flash)
 *   oido_t *o = oido_create(&c);
 *   oido_start(o);                                  e.g. right after your wake word
 *   while (oido_feed(o, pcm, n) != OIDO_DONE) ...   16 kHz mono 16-bit, any n; pass everything that has arrived since the last call
 *   printf("%s\n", oido_text(o));
 *
 * oido_feed() also finds the end of the utterance (energy, with an adaptive noise floor) and finishes the transcript early: after
 * early_ms of quiet the recognizer's state is saved and the text completed while the rest of the end-of-utterance silence is only
 * watched; if the speaker goes on, the state is restored bit for bit. The recognizer always receives the same samples whatever the
 * size of the pieces you pass.
 *
 * Copyright (C) 2026 Hashing Works, S.L.L. (Lokutor)
 * SPDX-License-Identifier: GPL-3.0-or-later
 *
 * This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is
 * distributed WITHOUT ANY WARRANTY; see the GNU General Public License (LICENSE) for details. Commercial licenses without the GPL's
 * obligations, and licenses for the model files (which are CC BY-NC-SA 4.0, non-commercial), are available from Lokutor:
 * https://lokutor.com, contact@lokutor.com. */
#ifndef OIDO_H
#define OIDO_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define OIDO_RATE 16000
#define OIDO_FRAME 320                  /* 20 ms: the unit of the end-of-utterance detector */

typedef enum { OIDO_WAITING = 0, OIDO_SPEAKING = 1, OIDO_DONE = 2, OIDO_ERROR = -1 } oido_state_t;

typedef struct {
    const void *model; size_t model_len;   /* acoustic model (.tnm, 16-byte aligned) */
    const void *lm; size_t lm_len;         /* language model (.tlm) or NULL: greedy decoding (faster, less accurate) */
    int beam, topk;                        /* beam search: 4 and 6 */
    float lm_weight, lm_bonus;             /* < 0: the values stored in the .tlm file */
    int left_frames;                       /* recognizer's left context in 80 ms frames: 64 (5 s) */
    int wait_for_voice;                    /* 1: oido_start() waits for speech (energy onset); 0: speech is assumed to start at once
                                              (after a wake word); the utterance still ends on silence */
    int onset_ms;                          /* voice needed to start an utterance: 60 */
    int preroll_ms;                        /* audio kept before the onset: 400 */
    int end_ms;                            /* silence that ends an utterance: 520 */
    int early_ms;                          /* silence after which the transcript is finished early: 160 (0 = off) */
    int tail_ms;                           /* silence after the last word given to the recognizer: 160 */
    int max_ms;                            /* longest utterance: 12000 */
    int no_speech_ms;                      /* wait_for_voice = 0: give up (empty text) if nobody speaks within this: 5000 */
    float min_level;                       /* the softest voice, RMS of 16-bit samples after the gain: 120 */
    float gain;                            /* applied to the input (with saturation): 1. A near voice should reach an RMS of
                                              roughly 1,000-3,000 (oido_stats reports the level); a quiet microphone needs more */
    const char *keywords;                  /* keyword boosting: comma-separated words or phrases the recognizer should prefer
                                              ("lokutor, turn on the lamp"), or NULL. Needs the language model (lm). Copied at
                                              oido_create(); the string need not outlive the call */
    float keyword_weight;                  /* how strongly (log-probability units, earned as the word is recognized): 8 */
} oido_cfg_t;

typedef struct {
    float audio_s;          /* audio given to the recognizer in this utterance */
    float compute_ms;       /* time spent in the recognizer (feeding + finishing) */
    float finish_ms;        /* of which the final step */
    int early;              /* 1: the text was finished early */
    int undone;             /* early finishes undone because the speaker went on */
    float noise, end_threshold;
    float voice_level;      /* average RMS of the voiced frames, after the gain */
} oido_stats_t;

typedef struct oido oido_t;

void oido_default_cfg(oido_cfg_t *c);
oido_t *oido_create(const oido_cfg_t *c);          /* NULL: bad model or out of memory */
void oido_start(oido_t *o);                        /* a new utterance */
oido_state_t oido_feed(oido_t *o, const int16_t *pcm, int n);
const char *oido_text(oido_t *o);                  /* final after OIDO_DONE, partial before (may change) */
int oido_set_keywords(oido_t *o, const char *keywords, float weight);   /* between utterances; NULL or weight 0 = off.
                                                                           Returns the number of keywords, -1 without a language model */
void oido_stats(const oido_t *o, oido_stats_t *s);
size_t oido_memory(const oido_t *o);               /* bytes allocated (recognizer state, decoder, buffers) */
void oido_destroy(oido_t *o);

#ifdef __cplusplus
}
#endif
#endif
