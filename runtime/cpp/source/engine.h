#ifndef DINOV2_ENGINE_H
#define DINOV2_ENGINE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct dinov3_engine dinov3_engine;

dinov3_engine *dinov3_open(const char *metadata);
int dinov3_infer(dinov3_engine *engine, const uint16_t *input,
                 uint16_t *cls, uint16_t *patch, double *run_wait_ms);
const char *dinov3_error(void);
void dinov3_close(dinov3_engine *engine);

#ifdef __cplusplus
}
#endif
#endif
