#pragma once
#include <stddef.h>
#include <stdint.h>
#include "tinyasr.h"

typedef struct tasr_lm tasr_lm_t;
typedef struct tasr_decoder tasr_decoder_t;

tasr_lm_t *tasr_lm_load(const uint8_t *blob, size_t size);
void tasr_lm_free(tasr_lm_t *lm);
// beam-search weights recommended by the LM file (tuned on its own language); fallback if the file has none
float tasr_lm_weight(const tasr_lm_t *lm, float fallback);
float tasr_lm_bonus(const tasr_lm_t *lm, float fallback);
// copy LM weight matrices into tasr_alloc(kind 0) memory (PSRAM on ESP32); returns bytes moved
size_t tasr_lm_to_ram(tasr_lm_t *lm);
// lm may be NULL (plain CTC prefix beam search)
extern int tasr_lm_max_nodes;   // default 16384
tasr_decoder_t *tasr_decoder_create(const tasr_lm_t *lm, int V1, int beam, int topk, float lm_weight, float token_bonus);
void tasr_decoder_free(tasr_decoder_t *d);
void tasr_decoder_reset(tasr_decoder_t *d);
size_t tasr_decoder_state_bytes(const tasr_decoder_t *d);          // snapshot of the search (early finish with a way back)
void tasr_decoder_save(const tasr_decoder_t *d, void *buf);
void tasr_decoder_restore(tasr_decoder_t *d, const void *buf);
void tasr_decoder_step(tasr_decoder_t *d, const float *logp);
int tasr_decoder_best(tasr_decoder_t *d, int *toks, int max);
// keyword boosting: comma-separated words or phrases ("lokutor, turn on the lamp") get up to `weight` (log-prob units) when recognized whole;
// piece / piece_len = the recognizer's piece texts (" word" style, leading space at a word start). words NULL or weight 0 = off. Returns the keyword count.
int tasr_decoder_boost(tasr_decoder_t *d, const char *const *piece, const uint8_t *piece_len, const char *words, float weight);
