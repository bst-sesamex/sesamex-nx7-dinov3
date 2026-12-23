#define _POSIX_C_SOURCE 200809L
#include "engine.h"

#include <bsnn/bsnn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define INPUT_BYTES (3u * 256u * 256u * 2u)
#define CLS_BYTES (384u * 2u)
#define PATCH_BYTES (256u * 384u * 2u)

typedef struct dinov3_engine {
    BSNN_CTX ctx;
    BSNN_DATAUNIT dataunit;
    int task_count;
    int cls_index;
    int patch_index;
    bsnn_tensor_attr input_attr[1];
    bsnn_tensor_attr output_attr[2];
    BSNN_MEM bound_input;
    BSNN_MEM bound_output[2];
    bsnn_memory input_mem;
    bsnn_memory output_mem[2];
} dinov3_engine;

static char last_error[256];

static double monotonic_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

#define SET_ERROR(...) do { \
    snprintf(last_error, sizeof(last_error), __VA_ARGS__); \
} while (0)

#define CHECK_BSNN(call) do { \
    BSNN_RET status__ = (call); \
    if (status__ != BSNN_SUCCESS) { \
        SET_ERROR("%s failed: %d", #call, (int)status__); \
        goto fail; \
    } \
} while (0)

const char *dinov3_error(void)
{
    return last_error;
}

void dinov3_close(dinov3_engine *engine)
{
    if (!engine) return;
    if (engine->ctx) {
        if (engine->dataunit) {
            bsnn_put_dataunit(engine->ctx, engine->dataunit);
            engine->dataunit = NULL;
        }
        if (engine->bound_input) {
            bsnn_mem_destroy(engine->ctx, engine->bound_input);
            engine->bound_input = NULL;
        }
        for (int i = 0; i < 2; ++i) {
            if (engine->bound_output[i]) {
                bsnn_mem_destroy(engine->ctx, engine->bound_output[i]);
                engine->bound_output[i] = NULL;
            }
        }
        bsnn_deinit(engine->ctx);
    }
    free(engine);
}

dinov3_engine *dinov3_open(const char *metadata)
{
    int inputs = 0;
    int outputs = 0;
    dinov3_engine *engine = (dinov3_engine *)calloc(1, sizeof(*engine));
    last_error[0] = '\0';
    if (!engine) {
        SET_ERROR("out of memory");
        return NULL;
    }

    /* DINOv3 was validated with flags=0 on both A2000 runtime variants.
     * BSNN_FLAG_DEFAULT (0x0800 quick mode) is not needed for this model and
     * can change the dataunit setup on older v1.5.x board runtimes. */
    CHECK_BSNN(bsnn_init(&engine->ctx, metadata, 0, 0, BSNN_CORE_MASK_AUTO));
    fprintf(stderr, "[dinov3] bsnn_init ok\n");
    CHECK_BSNN(bsnn_query(engine->ctx, BSNN_QUERY_MODEL_INPUTS_NUMS,
                          &inputs, sizeof(inputs)));
    fprintf(stderr, "[dinov3] input count=%d\n", inputs);
    CHECK_BSNN(bsnn_query(engine->ctx, BSNN_QUERY_MODEL_OUTPUTS_NUMS,
                          &outputs, sizeof(outputs)));
    fprintf(stderr, "[dinov3] output count=%d\n", outputs);
    if (inputs != 1 || outputs != 2) {
        SET_ERROR("expected 1 input/2 outputs, got %d/%d", inputs, outputs);
        goto fail;
    }

    engine->task_count = 1;
    bsnn_query(engine->ctx, BSNN_QUERY_TASK_COUNT,
               &engine->task_count, sizeof(engine->task_count));
    if (engine->task_count <= 0) engine->task_count = 1;

    CHECK_BSNN(bsnn_query(engine->ctx, BSNN_QUERY_MODEL_INPUTS_ATTR,
                          engine->input_attr, sizeof(engine->input_attr)));
    fprintf(stderr, "[dinov3] input attrs ok\n");
    CHECK_BSNN(bsnn_query(engine->ctx, BSNN_QUERY_MODEL_OUTPUTS_ATTR,
                          engine->output_attr, sizeof(engine->output_attr)));
    fprintf(stderr, "[dinov3] output attrs ok\n");

    /* The compiled model's stable output order is verified by model_info.json
     * and sambench: index 0=cls_token, index 1=patch_tokens. Do not strcmp
     * runtime-owned name pointers here; older v1.5.x runtimes may expose them
     * as transient descriptors. */
    engine->cls_index = 0;
    engine->patch_index = 1;
    if (
        engine->input_attr[0].size != INPUT_BYTES ||
        engine->output_attr[engine->cls_index].size != CLS_BYTES ||
        engine->output_attr[engine->patch_index].size != PATCH_BYTES ||
        engine->input_attr[0].dtype != BSNN_TENSOR_FP16 ||
        engine->output_attr[engine->cls_index].dtype != BSNN_TENSOR_FP16 ||
        engine->output_attr[engine->patch_index].dtype != BSNN_TENSOR_FP16 ||
        engine->input_attr[0].dorder != BSNN_TENSOR_NCHW) {
        SET_ERROR("model tensor contract mismatch");
        goto fail;
    }

    /* Current DINOv3 board runtime requires bound input/output memory before
     * bsnn_get_dataunit(). These BSNN_MEM objects are owned by this wrapper and
     * are destroyed after put_dataunit in dinov3_close(). */
    size_t input_size = engine->input_attr[0].batch_alignment *
                        (size_t)engine->input_attr[0].batch_size;
    if (input_size < engine->input_attr[0].size)
        input_size = engine->input_attr[0].size;
    engine->bound_input = bsnn_mem_create(engine->ctx, input_size);
    if (!engine->bound_input) {
        SET_ERROR("create bound input memory failed");
        goto fail;
    }
    CHECK_BSNN(bsnn_set_input_mem(engine->ctx, engine->input_attr[0].index,
                                  0, engine->bound_input));
    for (int i = 0; i < 2; ++i) {
        size_t output_size = engine->output_attr[i].batch_alignment *
                             (size_t)engine->output_attr[i].batch_size;
        if (output_size < engine->output_attr[i].size)
            output_size = engine->output_attr[i].size;
        engine->bound_output[i] = bsnn_mem_create(engine->ctx, output_size);
        if (!engine->bound_output[i]) {
            SET_ERROR("create bound output[%d] memory failed", i);
            goto fail;
        }
        CHECK_BSNN(bsnn_set_output_mem(engine->ctx, engine->output_attr[i].index,
                                       0, engine->bound_output[i]));
    }

    /* The dataunit is model-lifetime state. Do not get/put it per frame. */
    engine->dataunit = bsnn_get_dataunit(engine->ctx);
    if (!engine->dataunit) {
        SET_ERROR("bsnn_get_dataunit failed");
        goto fail;
    }
    return engine;

fail:
    dinov3_close(engine);
    return NULL;
}

int dinov3_infer(dinov3_engine *engine, const uint16_t *input,
                 uint16_t *cls, uint16_t *patch, double *run_wait_ms)
{
    BSNN_MEM input_mem;
    BSNN_MEM output_mem[2];
    bsnn_infer infer;
    int result = -1;

    if (!engine || !input || !cls || !patch || !run_wait_ms) {
        SET_ERROR("invalid inference argument");
        return -1;
    }

    /* acquire_cpu_memory returns a shared descriptor; copy it immediately. */
    input_mem = bsnn_acquire_cpu_memory(engine->ctx, engine->dataunit,
                                        &engine->input_attr[0], true);
    if (!input_mem || !input_mem->va || input_mem->size < INPUT_BYTES) {
        SET_ERROR("acquire input memory failed");
        return -1;
    }
    memcpy(input_mem->va, input, INPUT_BYTES);
    engine->input_mem = *input_mem;
    if (bsnn_mem_sync(engine->ctx, input_mem, BSNN_MEM_SYNC_TO_DEVICE) != BSNN_SUCCESS) {
        SET_ERROR("input sync failed");
        return -1;
    }

    /* Acquire output descriptors before preprocess/run and copy them immediately;
     * the runtime returns a shared descriptor handle. */
    for (int i = 0; i < 2; ++i) {
        output_mem[i] = bsnn_acquire_cpu_memory(engine->ctx, engine->dataunit,
                                                &engine->output_attr[i], false);
        if (!output_mem[i] || !output_mem[i]->va) {
            SET_ERROR("acquire output[%d] memory failed", i);
            return -1;
        }
        engine->output_mem[i] = *output_mem[i];
    }

    for (int i = 0; i < 1; ++i) {
        if (bsnn_preprocess_enqueue(engine->ctx, &engine->input_attr[i]) != BSNN_SUCCESS) {
            SET_ERROR("preprocess_enqueue input[%d] failed", i);
            return -1;
        }
    }
    if (bsnn_preprocess_execute(engine->ctx, engine->dataunit) != BSNN_SUCCESS) {
        SET_ERROR("preprocess_execute failed");
        return -1;
    }

    memset(&infer, 0, sizeof(infer));
    infer.non_block = 0;
    infer.timeout_ms = 10000;
    infer.dataunit = engine->dataunit;
    double start = monotonic_ms();
    for (int task = 0; task < engine->task_count; ++task) {
        infer.task_id = task;
        if (bsnn_run(engine->ctx, &infer) != BSNN_SUCCESS) {
            SET_ERROR("bsnn_run task=%d failed", task);
            return -1;
        }
        if (bsnn_wait(engine->ctx, &infer) != BSNN_SUCCESS) {
            SET_ERROR("bsnn_wait task=%d failed", task);
            return -1;
        }
    }
    *run_wait_ms = monotonic_ms() - start;

    /* Keep the DINOv3 board-proven ordering: invalidate output CPU memory
     * before postprocess, then re-acquire and invalidate again after merge. */
    for (int i = 0; i < 2; ++i) {
        if (bsnn_mem_sync(engine->ctx, output_mem[i], BSNN_MEM_SYNC_FROM_DEVICE) != BSNN_SUCCESS) {
            SET_ERROR("pre-postprocess output sync[%d] failed", i);
            return -1;
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (bsnn_postprocess_enqueue(engine->ctx, &engine->output_attr[i]) != BSNN_SUCCESS) {
            SET_ERROR("postprocess_enqueue output[%d] failed", i);
            return -1;
        }
    }
    if (bsnn_postprocess_execute(engine->ctx, engine->dataunit) != BSNN_SUCCESS) {
        SET_ERROR("postprocess_execute failed");
        return -1;
    }

    /* Re-acquire after postprocess; merge may return different CPU memory. */
    for (int i = 0; i < 2; ++i) {
        output_mem[i] = bsnn_acquire_cpu_memory(engine->ctx, engine->dataunit,
                                                &engine->output_attr[i], false);
        if (!output_mem[i] || !output_mem[i]->va ||
            output_mem[i]->size < engine->output_attr[i].size) {
            SET_ERROR("re-acquire output[%d] after postprocess failed", i);
            return -1;
        }
        engine->output_mem[i] = *output_mem[i];
        if (bsnn_mem_sync(engine->ctx, output_mem[i], BSNN_MEM_SYNC_FROM_DEVICE) != BSNN_SUCCESS) {
            SET_ERROR("output sync[%d] failed", i);
            return -1;
        }
    }
    memcpy(cls, engine->output_mem[engine->cls_index].va, CLS_BYTES);
    memcpy(patch, engine->output_mem[engine->patch_index].va, PATCH_BYTES);
    result = 0;
    return result;
}
