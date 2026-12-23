#!/usr/bin/env python3
"""BSNN A2000 runtime ctypes binding used by the DINOv2 demo.

The binding follows the reference runtime example:
  bsnn_init -> query -> get_dataunit -> acquire_cpu_memory
  -> preprocess -> run/wait -> postprocess
  -> reacquire outputs -> put_dataunit -> deinit.

The board runtime owns the acquired memory. The descriptor returned by
bsnn_acquire_cpu_memory is shared and must be copied immediately before the
next acquire call overwrites it.
"""
import ctypes
import os
import time

BSNN_TENSOR_INT8, BSNN_TENSOR_INT16, BSNN_TENSOR_FP16, BSNN_TENSOR_UINT8 = 0, 1, 2, 3
BSNN_TENSOR_UINT16, BSNN_TENSOR_INT32, BSNN_TENSOR_UINT32, BSNN_TENSOR_FP32 = 4, 5, 6, 7
BSNN_TENSOR_DEFAULT = 0
BSNN_TENSOR_NCHW, BSNN_TENSOR_NHWC = 0, 1
# DINOv2 is validated with flags=0 on A2000 v1.5.x boards. The reference
# demos use BSNN_FLAG_DEFAULT for generic models, but 0x0800 quick mode is not
# needed here and can change dataunit setup on older board runtimes.
BSNN_FLAG_DEFAULT = 0x0800
BSNN_INIT_FLAGS = 0
BSNN_QUERY_MODEL_INPUTS_NUMS = 0x02
BSNN_QUERY_MODEL_OUTPUTS_NUMS = 0x03
BSNN_QUERY_MODEL_INPUTS_ATTR = 0x04
BSNN_QUERY_MODEL_OUTPUTS_ATTR = 0x05
BSNN_QUERY_TASK_COUNT = 0x0E
BSNN_SUCCESS = 0
BSNN_MEM_SYNC_TO_DEVICE = 1
BSNN_MEM_SYNC_FROM_DEVICE = 2
BSNN_TENSOR_MAX_DIMENSIONS = 5

DTYPE_NAMES = {
    BSNN_TENSOR_INT8: "INT8", BSNN_TENSOR_INT16: "INT16",
    BSNN_TENSOR_FP16: "FP16", BSNN_TENSOR_UINT8: "UINT8",
    BSNN_TENSOR_UINT16: "UINT16", BSNN_TENSOR_INT32: "INT32",
    BSNN_TENSOR_UINT32: "UINT32", BSNN_TENSOR_FP32: "FP32",
}


class BsnnMemory(ctypes.Structure):
    _fields_ = [
        ("va", ctypes.c_void_p),
        ("attr", ctypes.c_int),
        ("flag", ctypes.c_int),
        ("size", ctypes.c_uint64),
        ("offset", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
    ]


class BsnnTensorAttr(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("tensor_name", ctypes.c_char_p),
        ("size", ctypes.c_size_t),
        ("batch_alignment", ctypes.c_size_t),
        ("batch_size", ctypes.c_int),
        ("task", ctypes.c_int),
        ("id", ctypes.c_int),
        ("index", ctypes.c_int),
        ("ctype", ctypes.c_int),
        ("dtype", ctypes.c_int),
        ("dorder", ctypes.c_int),
        ("dims_size", ctypes.c_int),
        ("activation_offset", ctypes.c_int64),
        ("dims", ctypes.c_uint32 * BSNN_TENSOR_MAX_DIMENSIONS),
        ("pitches", ctypes.c_uint32 * BSNN_TENSOR_MAX_DIMENSIONS),
        ("quant", ctypes.c_void_p),
        ("tile", ctypes.c_void_p),
        ("transform", ctypes.c_void_p),
        ("is_input", ctypes.c_bool),
        ("reserved", ctypes.c_int * 4),
    ]


class BsnnInfer(ctypes.Structure):
    _fields_ = [
        ("frame_id", ctypes.c_uint64),
        ("non_block", ctypes.c_int),
        ("timeout_ms", ctypes.c_int),
        ("fence_fd", ctypes.c_int),
        ("task_id", ctypes.c_int),
        ("timestamp_start", ctypes.c_uint64),
        ("timestamp_finish", ctypes.c_uint64),
        ("dataunit", ctypes.c_void_p),
        ("effective_core", ctypes.c_int),
        ("task_staging", ctypes.c_int),
    ]


class AttrView:
    def __init__(self, attr):
        self.name = attr.name.decode() if attr.name else "?"
        self.size = int(attr.size)
        self.index = int(attr.index)
        self.ctype = int(attr.ctype)
        self.dtype = int(attr.dtype)
        self.dorder = int(attr.dorder)
        self.dims = [int(attr.dims[i]) for i in range(int(attr.dims_size))]

    def __repr__(self):
        dtype = DTYPE_NAMES.get(self.dtype, str(self.dtype))
        return f"AttrView(name={self.name} dims={self.dims} dtype={dtype})"


def _find_libbsnnrt():
    for path in (
        "/usr/lib/libbsnnrt.so",
        "/usr/lib/aarch64-linux-gnu/libbsnnrt.so",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "../c/libbsnnrt.so"),
    ):
        if os.path.exists(path):
            return path
    return "libbsnnrt.so"


class BSNNModel:
    """One compiled BSNN model with one long-lived dataunit."""

    def __init__(self, model_path):
        if os.path.isdir(model_path):
            meta = os.path.join(model_path, "metadata.bin")
        else:
            meta = model_path
        if not os.path.exists(meta):
            raise FileNotFoundError(f"metadata not found: {meta}")

        self.lib = ctypes.CDLL(_find_libbsnnrt())
        self._bind()
        self.ctx = ctypes.c_void_p()
        ret = self.lib.bsnn_init(ctypes.byref(self.ctx), meta.encode(),
                                 BSNN_INIT_FLAGS, 0, 0)
        if ret != BSNN_SUCCESS or not self.ctx:
            raise RuntimeError(f"bsnn_init({meta}) failed: {ret}")

        self.in_attrs = []
        self.out_attrs = []
        self._query_attrs()
        self.task_count = self._query_task_count()
        self.bound_input = None
        self.bound_outputs = []
        self._bind_model_memory()
        self.dataunit = self.lib.bsnn_get_dataunit(self.ctx)
        if not self.dataunit:
            raise RuntimeError("bsnn_get_dataunit failed")
        self.in_mems = []
        self.out_mems = []
        self._acquire_in()
        self._acquire_out()
        self.last_infer_ms = 0.0

    def _bind(self):
        lib = self.lib
        lib.bsnn_init.restype = ctypes.c_int
        lib.bsnn_init.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int]
        lib.bsnn_deinit.restype = ctypes.c_int
        lib.bsnn_deinit.argtypes = [ctypes.c_void_p]
        lib.bsnn_query.restype = ctypes.c_int
        lib.bsnn_query.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                   ctypes.c_void_p, ctypes.c_size_t]
        lib.bsnn_get_dataunit.restype = ctypes.c_void_p
        lib.bsnn_get_dataunit.argtypes = [ctypes.c_void_p]
        lib.bsnn_put_dataunit.restype = ctypes.c_int
        lib.bsnn_put_dataunit.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_mem_create.restype = ctypes.c_void_p
        lib.bsnn_mem_create.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.bsnn_mem_destroy.restype = ctypes.c_int
        lib.bsnn_mem_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_set_input_mem.restype = ctypes.c_int
        lib.bsnn_set_input_mem.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                           ctypes.c_int, ctypes.c_void_p]
        lib.bsnn_set_output_mem.restype = ctypes.c_int
        lib.bsnn_set_output_mem.argtypes = [ctypes.c_void_p, ctypes.c_int,
                                            ctypes.c_int, ctypes.c_void_p]
        lib.bsnn_mem_sync.restype = ctypes.c_int
        lib.bsnn_mem_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.bsnn_acquire_cpu_memory.restype = ctypes.POINTER(BsnnMemory)
        lib.bsnn_acquire_cpu_memory.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.POINTER(BsnnTensorAttr),
                                                ctypes.c_bool]
        lib.bsnn_preprocess_enqueue.restype = ctypes.c_int
        lib.bsnn_preprocess_enqueue.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnTensorAttr)]
        lib.bsnn_preprocess_execute.restype = ctypes.c_int
        lib.bsnn_preprocess_execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_postprocess_enqueue.restype = ctypes.c_int
        lib.bsnn_postprocess_enqueue.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnTensorAttr)]
        lib.bsnn_postprocess_execute.restype = ctypes.c_int
        lib.bsnn_postprocess_execute.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.bsnn_run.restype = ctypes.c_int
        lib.bsnn_run.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnInfer)]
        lib.bsnn_wait.restype = ctypes.c_int
        lib.bsnn_wait.argtypes = [ctypes.c_void_p, ctypes.POINTER(BsnnInfer)]

    def _query_attrs(self):
        nin, nout = ctypes.c_int(), ctypes.c_int()
        if (self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_INPUTS_NUMS,
                                ctypes.byref(nin), 4) != BSNN_SUCCESS or
                self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_OUTPUTS_NUMS,
                                    ctypes.byref(nout), 4) != BSNN_SUCCESS):
            raise RuntimeError("bsnn_query io counts failed")

        # bsnn_tensor_attr is 156 bytes with pragma pack(4) on AArch64.
        # The ctypes mirror has natural alignment, so query into raw strides.
        self._attr_stride = 156
        raw_in = (ctypes.c_ubyte * (self._attr_stride * nin.value))()
        raw_out = (ctypes.c_ubyte * (self._attr_stride * nout.value))()
        if (self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_INPUTS_ATTR,
                                raw_in, ctypes.sizeof(raw_in)) != BSNN_SUCCESS or
                self.lib.bsnn_query(self.ctx, BSNN_QUERY_MODEL_OUTPUTS_ATTR,
                                    raw_out, ctypes.sizeof(raw_out)) != BSNN_SUCCESS):
            raise RuntimeError("bsnn_query tensor attrs failed")
        self._c_in_attrs, self._c_out_attrs = raw_in, raw_out
        self.n_inputs, self.n_outputs = nin.value, nout.value
        self.in_attrs = [AttrView(self._attr_ref(raw_in, i)) for i in range(self.n_inputs)]
        self.out_attrs = [AttrView(self._attr_ref(raw_out, i)) for i in range(self.n_outputs)]

    def _attr_ref(self, raw_attrs, index):
        return ctypes.cast(ctypes.byref(raw_attrs, index * self._attr_stride),
                           ctypes.POINTER(BsnnTensorAttr))[0]

    def _attr_ptr(self, raw_attrs, index):
        return ctypes.cast(ctypes.byref(raw_attrs, index * self._attr_stride),
                           ctypes.POINTER(BsnnTensorAttr))

    def _bind_model_memory(self):
        # This DINOv2 model/runtime needs explicit input/output bindings before
        # bsnn_get_dataunit(). These objects are destroyed after put_dataunit.
        attr = self._attr_ref(self._c_in_attrs, 0)
        size = max(int(attr.size), int(attr.batch_alignment) * int(attr.batch_size))
        self.bound_input = self.lib.bsnn_mem_create(self.ctx, size)
        if not self.bound_input:
            raise RuntimeError("create bound input memory failed")
        ret = self.lib.bsnn_set_input_mem(self.ctx, attr.index, 0, self.bound_input)
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"set input memory failed: {ret}")
        for i in range(self.n_outputs):
            attr = self._attr_ref(self._c_out_attrs, i)
            size = max(int(attr.size), int(attr.batch_alignment) * int(attr.batch_size))
            mem = self.lib.bsnn_mem_create(self.ctx, size)
            if not mem:
                raise RuntimeError(f"create bound output[{i}] memory failed")
            ret = self.lib.bsnn_set_output_mem(self.ctx, attr.index, 0, mem)
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"set output[{i}] memory failed: {ret}")
            self.bound_outputs.append(mem)

    def _acquire_in(self):
        self.in_mems = []
        for i in range(self.n_inputs):
            mem = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_in_attrs, i), True)
            if not mem or not mem[0].va:
                raise RuntimeError(f"acquire input memory failed at [{i}]")
            self.in_mems.append((int(mem[0].va), int(mem[0].size)))

    def _acquire_out(self):
        self.out_mems = []
        for i in range(self.n_outputs):
            mem = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_out_attrs, i), False)
            if not mem or not mem[0].va:
                raise RuntimeError(f"acquire output memory failed at [{i}]")
            self.out_mems.append((int(mem[0].va), int(mem[0].size)))

    def output_bytes(self, index):
        va, size = self.out_mems[index]
        return ctypes.string_at(va, size)

    def inference(self, input_bytes_list):
        if len(input_bytes_list) != self.n_inputs:
            raise ValueError(f"expected {self.n_inputs} input tensors, got {len(input_bytes_list)}")
        self._acquire_in()
        for i, data in enumerate(input_bytes_list):
            va, size = self.in_mems[i]
            if len(data) != size:
                raise ValueError(f"input {i}: got {len(data)} bytes, model wants {size}")
            ctypes.memmove(va, data, size)
            mem = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_in_attrs, i), True)
            if not mem or self.lib.bsnn_mem_sync(
                    self.ctx, mem, BSNN_MEM_SYNC_TO_DEVICE) != BSNN_SUCCESS:
                raise RuntimeError(f"input sync failed at [{i}]")

        for i in range(self.n_inputs):
            ret = self.lib.bsnn_preprocess_enqueue(
                self.ctx, self._attr_ptr(self._c_in_attrs, i))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"preprocess_enqueue: {ret}")
        ret = self.lib.bsnn_preprocess_execute(self.ctx, self.dataunit)
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"preprocess_execute: {ret}")

        infer = BsnnInfer()
        infer.non_block = 0
        infer.timeout_ms = 10000
        infer.dataunit = self.dataunit
        start = time.perf_counter()
        for task in range(self.task_count):
            infer.task_id = task
            ret = self.lib.bsnn_run(self.ctx, ctypes.byref(infer))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"bsnn_run task={task}: {ret}")
            ret = self.lib.bsnn_wait(self.ctx, ctypes.byref(infer))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"bsnn_wait task={task}: {ret}")
        self.last_infer_ms = (time.perf_counter() - start) * 1000.0

        for i in range(self.n_outputs):
            mem = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_out_attrs, i), False)
            if not mem or self.lib.bsnn_mem_sync(
                    self.ctx, mem, BSNN_MEM_SYNC_FROM_DEVICE) != BSNN_SUCCESS:
                raise RuntimeError(f"pre-postprocess output sync failed at [{i}]")

        for i in range(self.n_outputs):
            ret = self.lib.bsnn_postprocess_enqueue(
                self.ctx, self._attr_ptr(self._c_out_attrs, i))
            if ret != BSNN_SUCCESS:
                raise RuntimeError(f"postprocess_enqueue: {ret}")
        ret = self.lib.bsnn_postprocess_execute(self.ctx, self.dataunit)
        if ret != BSNN_SUCCESS:
            raise RuntimeError(f"postprocess_execute: {ret}")

        self._acquire_out()
        for i in range(self.n_outputs):
            mem = self.lib.bsnn_acquire_cpu_memory(
                self.ctx, self.dataunit, self._attr_ptr(self._c_out_attrs, i), False)
            if not mem or self.lib.bsnn_mem_sync(
                    self.ctx, mem, BSNN_MEM_SYNC_FROM_DEVICE) != BSNN_SUCCESS:
                raise RuntimeError(f"postprocess output sync failed at [{i}]")
        return [self.output_bytes(i) for i in range(self.n_outputs)]

    def _query_task_count(self):
        value = ctypes.c_int(1)
        if self.lib.bsnn_query(self.ctx, BSNN_QUERY_TASK_COUNT,
                               ctypes.byref(value), ctypes.sizeof(value)) != BSNN_SUCCESS:
            return 1
        return max(1, value.value)

    def close(self):
        if getattr(self, "ctx", None):
            if getattr(self, "dataunit", None):
                self.lib.bsnn_put_dataunit(self.ctx, self.dataunit)
                self.dataunit = None
            for mem in getattr(self, "bound_outputs", []):
                self.lib.bsnn_mem_destroy(self.ctx, mem)
            self.bound_outputs = []
            if getattr(self, "bound_input", None):
                self.lib.bsnn_mem_destroy(self.ctx, self.bound_input)
                self.bound_input = None
            self.lib.bsnn_deinit(self.ctx)
            self.ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
