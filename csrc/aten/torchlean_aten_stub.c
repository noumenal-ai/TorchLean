#include <lean/lean.h>

#include "torchlean_size_common.h"

#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
  size_t rows;
  size_t cols;
  size_t d0;
  size_t d1;
  size_t d2;
  size_t d3;
  uint32_t ndim;
  size_t size;
  double* data;
} torchlean_aten_tensor;

static void torchlean_aten_tensor_finalize(void* ptr) {
  torchlean_aten_tensor* t = (torchlean_aten_tensor*)ptr;
  if (!t) {
    return;
  }
  free(t->data);
  free(t);
}

static void torchlean_aten_tensor_foreach(void* ptr, b_lean_obj_arg fn) {
  (void)ptr;
  (void)fn;
}

static lean_external_class* torchlean_aten_tensor_class = NULL;

static lean_external_class* torchlean_aten_tensor_get_class(void) {
  if (!torchlean_aten_tensor_class) {
    torchlean_aten_tensor_class =
        lean_register_external_class(torchlean_aten_tensor_finalize, torchlean_aten_tensor_foreach);
  }
  return torchlean_aten_tensor_class;
}

static torchlean_aten_tensor* torchlean_aten_tensor_alloc(size_t rows, size_t cols) {
  size_t n = checked_mul_size(rows, cols, "torchlean_aten_tensor_stub: size overflow");
  torchlean_aten_tensor* t = (torchlean_aten_tensor*)malloc(sizeof(torchlean_aten_tensor));
  if (!t) {
    lean_internal_panic("torchlean_aten_tensor_stub: allocation failed");
  }
  t->rows = rows;
  t->cols = cols;
  t->d0 = rows;
  t->d1 = cols;
  t->d2 = 1;
  t->d3 = 1;
  t->ndim = 2;
  t->size = n;
  t->data = n == 0 ? NULL : (double*)calloc(n, sizeof(double));
  if (n != 0 && !t->data) {
    free(t);
    lean_internal_panic("torchlean_aten_tensor_stub: data allocation failed");
  }
  return t;
}

static torchlean_aten_tensor* torchlean_aten_tensor_alloc4d(size_t d0, size_t d1, size_t d2, size_t d3) {
  size_t n01 = checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 4d d0*d1 overflow");
  size_t n23 = checked_mul_size(d2, d3, "torchlean_aten_tensor_stub: 4d d2*d3 overflow");
  size_t n = checked_mul_size(n01, n23, "torchlean_aten_tensor_stub: 4d size overflow");
  torchlean_aten_tensor* t = torchlean_aten_tensor_alloc(n01, n23);
  t->d0 = d0;
  t->d1 = d1;
  t->d2 = d2;
  t->d3 = d3;
  t->ndim = 4;
  t->size = n;
  return t;
}

static size_t torchlean_aten_numel_nd(uint32_t ndim, size_t d0, size_t d1, size_t d2, size_t d3) {
  switch (ndim) {
    case 0:
      return 1;
    case 1:
      return d0;
    case 2:
      return checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 2d size overflow");
    case 3:
      return checked_mul_size(checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 3d d0*d1 overflow"),
                              d2, "torchlean_aten_tensor_stub: 3d size overflow");
    case 4:
      return checked_mul_size(checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 4d d0*d1 overflow"),
                              checked_mul_size(d2, d3, "torchlean_aten_tensor_stub: 4d d2*d3 overflow"),
                              "torchlean_aten_tensor_stub: 4d size overflow");
    default:
      lean_internal_panic("torchlean_aten_tensor_stub: rank must be <= 4");
      return 0;
  }
}

static torchlean_aten_tensor* torchlean_aten_tensor_alloc_nd(uint32_t ndim, size_t d0, size_t d1,
                                                            size_t d2, size_t d3) {
  size_t n = torchlean_aten_numel_nd(ndim, d0, d1, d2, d3);
  size_t rows = 1;
  size_t cols = n;
  if (ndim == 2) {
    rows = d0;
    cols = d1;
  } else if (ndim == 4) {
    rows = checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 4d rows overflow");
    cols = checked_mul_size(d2, d3, "torchlean_aten_tensor_stub: 4d cols overflow");
  } else if (ndim == 1) {
    rows = d0;
    cols = 1;
  } else if (ndim == 3) {
    rows = checked_mul_size(d0, d1, "torchlean_aten_tensor_stub: 3d rows overflow");
    cols = d2;
  }
  torchlean_aten_tensor* t = torchlean_aten_tensor_alloc(rows, cols);
  t->d0 = d0;
  t->d1 = d1;
  t->d2 = d2;
  t->d3 = d3;
  t->ndim = ndim;
  t->size = n;
  return t;
}

static void torchlean_aten_copy_shape(torchlean_aten_tensor* out, torchlean_aten_tensor* src) {
  out->d0 = src->d0;
  out->d1 = src->d1;
  out->d2 = src->d2;
  out->d3 = src->d3;
  out->ndim = src->ndim;
}

static lean_obj_res torchlean_aten_tensor_box(torchlean_aten_tensor* t) {
  return lean_alloc_external(torchlean_aten_tensor_get_class(), t);
}

static torchlean_aten_tensor* torchlean_aten_tensor_unbox(b_lean_obj_arg obj) {
  lean_object* o = (lean_object*)obj;
  if (!lean_is_external(o)) {
    lean_internal_panic("torchlean_aten_tensor_stub: expected external object");
  }
  return (torchlean_aten_tensor*)lean_get_external_data(o);
}

static void torchlean_aten_require_same_size(torchlean_aten_tensor* a, torchlean_aten_tensor* b,
                                             const char* ctx) {
  if (a->size != b->size) {
    lean_internal_panic(ctx);
  }
}

static torchlean_aten_tensor* torchlean_aten_unary_like(torchlean_aten_tensor* t) {
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(t->rows, t->cols);
  torchlean_aten_copy_shape(out, t);
  return out;
}

static torchlean_aten_tensor* torchlean_aten_binary_like(torchlean_aten_tensor* a,
                                                        torchlean_aten_tensor* b,
                                                        const char* ctx) {
  torchlean_aten_require_same_size(a, b, ctx);
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(a->rows, a->cols);
  torchlean_aten_copy_shape(out, a);
  return out;
}

static void torchlean_aten_dims(torchlean_aten_tensor* t, size_t dims[4]) {
  dims[0] = t->d0;
  dims[1] = t->d1;
  dims[2] = t->d2;
  dims[3] = t->d3;
}

static size_t torchlean_aten_ravel(uint32_t ndim, const size_t dims[4], const size_t coords[4]) {
  size_t out = 0;
  for (uint32_t i = 0; i < ndim; ++i) {
    out = out * dims[i] + coords[i];
  }
  return out;
}

static void torchlean_aten_unravel(size_t idx, uint32_t ndim, const size_t dims[4],
                                   size_t coords[4]) {
  for (uint32_t i = ndim; i > 0; --i) {
    uint32_t j = i - 1;
    size_t d = dims[j] == 0 ? 1 : dims[j];
    coords[j] = idx % d;
    idx /= d;
  }
}

static torchlean_aten_tensor* torchlean_aten_reduce_axis(torchlean_aten_tensor* t, uint32_t axis,
                                                        int mean) {
  if (axis >= t->ndim || t->ndim == 0) {
    lean_internal_panic("torchlean_aten_tensor_reduce_axis_stub: invalid axis");
  }
  size_t dims[4] = {1, 1, 1, 1};
  size_t outDims[4] = {1, 1, 1, 1};
  torchlean_aten_dims(t, dims);
  uint32_t outRank = t->ndim - 1;
  for (uint32_t i = 0, j = 0; i < t->ndim; ++i) {
    if (i != axis) {
      outDims[j++] = dims[i];
    }
  }
  torchlean_aten_tensor* out =
      torchlean_aten_tensor_alloc_nd(outRank, outDims[0], outDims[1], outDims[2], outDims[3]);
  for (size_t i = 0; i < out->size; ++i) {
    out->data[i] = 0.0;
  }
  size_t coords[4] = {0, 0, 0, 0};
  size_t outCoords[4] = {0, 0, 0, 0};
  for (size_t idx = 0; idx < t->size; ++idx) {
    torchlean_aten_unravel(idx, t->ndim, dims, coords);
    for (uint32_t i = 0, j = 0; i < t->ndim; ++i) {
      if (i != axis) {
        outCoords[j++] = coords[i];
      }
    }
    size_t outIdx = torchlean_aten_ravel(outRank, outDims, outCoords);
    out->data[outIdx] += t->data[idx];
  }
  if (mean) {
    double denom = (double)dims[axis];
    for (size_t i = 0; i < out->size; ++i) {
      out->data[i] /= denom;
    }
  }
  return out;
}

LEAN_EXPORT uint32_t torchlean_aten_available(uint32_t unit) {
  (void)unit;
  return 0;
}

LEAN_EXPORT uint32_t torchlean_aten_cuda_available(uint32_t unit) {
  (void)unit;
  return 0;
}

LEAN_EXPORT lean_obj_res torchlean_aten_relu_float_array(b_lean_obj_arg AObj) {
  lean_object* A = (lean_object*)AObj;
  size_t n = lean_sarray_size(A);
  const double* a = lean_float_array_cptr(A);

  lean_object* out = lean_mk_empty_float_array(lean_box(n));
  double* y = lean_float_array_cptr(out);
  for (size_t i = 0; i < n; ++i) {
    y[i] = fmax(a[i], 0.0);
  }
  lean_sarray_set_size(out, n);
  return out;
}

LEAN_EXPORT lean_obj_res torchlean_aten_dgemm_float_array(b_lean_obj_arg AObj, b_lean_obj_arg BObj,
                                                          uint32_t m, uint32_t n, uint32_t p) {
  size_t M = (size_t)m, N = (size_t)n, P = (size_t)p;
  size_t aSz = checked_mul_size(M, N, "torchlean_aten_dgemm_float_array_stub: A size overflow");
  size_t bSz = checked_mul_size(N, P, "torchlean_aten_dgemm_float_array_stub: B size overflow");
  size_t cSz = checked_mul_size(M, P, "torchlean_aten_dgemm_float_array_stub: C size overflow");

  lean_object* A = (lean_object*)AObj;
  lean_object* B = (lean_object*)BObj;
  if (lean_sarray_size(A) != aSz) {
    lean_internal_panic("torchlean_aten_dgemm_float_array_stub: A.size mismatch");
  }
  if (lean_sarray_size(B) != bSz) {
    lean_internal_panic("torchlean_aten_dgemm_float_array_stub: B.size mismatch");
  }

  const double* a = lean_float_array_cptr(A);
  const double* b = lean_float_array_cptr(B);
  lean_object* out = lean_mk_empty_float_array(lean_box(cSz));
  double* c = lean_float_array_cptr(out);

  for (size_t i = 0; i < M; ++i) {
    for (size_t k = 0; k < P; ++k) {
      double acc = 0.0;
      for (size_t j = 0; j < N; ++j) {
        acc += a[i * N + j] * b[j * P + k];
      }
      c[i * P + k] = acc;
    }
  }
  lean_sarray_set_size(out, cSz);
  return out;
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array(
    b_lean_obj_arg AObj, uint32_t rows, uint32_t cols, uint32_t deviceTag) {
  (void)deviceTag;
  size_t n = checked_mul_size((size_t)rows, (size_t)cols,
                              "torchlean_aten_tensor_from_float_array_stub: size overflow");
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != n) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array_stub: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc((size_t)rows, (size_t)cols);
  for (size_t i = 0; i < n; ++i) {
    out->data[i] = a[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array4d(
    b_lean_obj_arg AObj, uint32_t n, uint32_t c, uint32_t h, uint32_t w, uint32_t deviceTag) {
  (void)deviceTag;
  size_t nc = checked_mul_size((size_t)n, (size_t)c,
                               "torchlean_aten_tensor_from_float_array4d_stub: NC overflow");
  size_t hw = checked_mul_size((size_t)h, (size_t)w,
                               "torchlean_aten_tensor_from_float_array4d_stub: HW overflow");
  size_t size = checked_mul_size(nc, hw,
                                 "torchlean_aten_tensor_from_float_array4d_stub: size overflow");
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != size) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array4d_stub: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  torchlean_aten_tensor* out =
      torchlean_aten_tensor_alloc4d((size_t)n, (size_t)c, (size_t)h, (size_t)w);
  for (size_t i = 0; i < size; ++i) {
    out->data[i] = a[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array_nd(
    b_lean_obj_arg AObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t deviceTag) {
  (void)deviceTag;
  size_t size = torchlean_aten_numel_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != size) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array_nd_stub: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  torchlean_aten_tensor* out =
      torchlean_aten_tensor_alloc_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  for (size_t i = 0; i < size; ++i) {
    out->data[i] = a[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_to_float_array(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  lean_object* out = lean_mk_empty_float_array(lean_box(t->size));
  double* dst = lean_float_array_cptr(out);
  for (size_t i = 0; i < t->size; ++i) {
    dst[i] = t->data[i];
  }
  lean_sarray_set_size(out, t->size);
  return out;
}

LEAN_EXPORT uint32_t torchlean_aten_tensor_device(b_lean_obj_arg TObj) {
  (void)TObj;
  return 0;
}

LEAN_EXPORT uint64_t torchlean_aten_tensor_numel(b_lean_obj_arg TObj) {
  return (uint64_t)torchlean_aten_tensor_unbox(TObj)->size;
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_to_device(b_lean_obj_arg TObj, uint32_t deviceTag) {
  (void)deviceTag;
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc_nd(t->ndim, t->d0, t->d1, t->d2, t->d3);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = t->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_reshape_nd(
    b_lean_obj_arg TObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  size_t size = torchlean_aten_numel_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  if (size != t->size) {
    lean_internal_panic("torchlean_aten_tensor_reshape_nd_stub: size mismatch");
  }
  torchlean_aten_tensor* out =
      torchlean_aten_tensor_alloc_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  for (size_t i = 0; i < size; ++i) {
    out->data[i] = t->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_broadcast_to_nd(
    b_lean_obj_arg TObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  size_t outSize = torchlean_aten_numel_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  torchlean_aten_tensor* out =
      torchlean_aten_tensor_alloc_nd(rank, (size_t)d0, (size_t)d1, (size_t)d2, (size_t)d3);
  if (t->size == outSize) {
    for (size_t i = 0; i < outSize; ++i) {
      out->data[i] = t->data[i];
    }
  } else if (t->size != 0 && outSize % t->size == 0) {
    for (size_t i = 0; i < outSize; ++i) {
      out->data[i] = t->data[i % t->size];
    }
  } else {
    lean_internal_panic("torchlean_aten_tensor_broadcast_to_nd_stub: unsupported broadcast");
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_relu(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = fmax(t->data[i], 0.0);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sigmoid(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = 1.0 / (1.0 + exp(-t->data[i]));
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_tanh(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = tanh(t->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_gelu(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  const double inv_sqrt2 = 0.70710678118654752440;
  for (size_t i = 0; i < t->size; ++i) {
    double x = t->data[i];
    out->data[i] = 0.5 * x * (1.0 + erf(x * inv_sqrt2));
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_add(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  torchlean_aten_tensor* out = torchlean_aten_binary_like(a, b, "torchlean_aten_tensor_add_stub: size mismatch");
  for (size_t i = 0; i < a->size; ++i) {
    out->data[i] = a->data[i] + b->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sub(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  torchlean_aten_tensor* out = torchlean_aten_binary_like(a, b, "torchlean_aten_tensor_sub_stub: size mismatch");
  for (size_t i = 0; i < a->size; ++i) {
    out->data[i] = a->data[i] - b->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_mul(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  torchlean_aten_tensor* out = torchlean_aten_binary_like(a, b, "torchlean_aten_tensor_mul_stub: size mismatch");
  for (size_t i = 0; i < a->size; ++i) {
    out->data[i] = a->data[i] * b->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_maximum(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  torchlean_aten_tensor* out = torchlean_aten_binary_like(a, b, "torchlean_aten_tensor_maximum_stub: size mismatch");
  for (size_t i = 0; i < a->size; ++i) {
    out->data[i] = fmax(a->data[i], b->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_minimum(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  torchlean_aten_tensor* out = torchlean_aten_binary_like(a, b, "torchlean_aten_tensor_minimum_stub: size mismatch");
  for (size_t i = 0; i < a->size; ++i) {
    out->data[i] = fmin(a->data[i], b->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_scale(b_lean_obj_arg TObj, double c) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = t->data[i] * c;
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_abs(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = fabs(t->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sqrt(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = sqrt(t->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_clamp(b_lean_obj_arg TObj, double lo, double hi) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = fmin(fmax(t->data[i], lo), hi);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_exp(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = exp(t->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_log(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = log(t->data[i]);
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_inv(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    out->data[i] = 1.0 / t->data[i];
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_softplus(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t i = 0; i < t->size; ++i) {
    double x = t->data[i];
    out->data[i] = x > 20.0 ? x : log1p(exp(x));
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_matmul(b_lean_obj_arg AObj, b_lean_obj_arg BObj) {
  torchlean_aten_tensor* a = torchlean_aten_tensor_unbox(AObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BObj);
  if (a->cols != b->rows) {
    lean_internal_panic("torchlean_aten_tensor_matmul_stub: shape mismatch");
  }
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(a->rows, b->cols);
  for (size_t i = 0; i < a->rows; ++i) {
    for (size_t k = 0; k < b->cols; ++k) {
      double acc = 0.0;
      for (size_t j = 0; j < a->cols; ++j) {
        acc += a->data[i * a->cols + j] * b->data[j * b->cols + k];
      }
      out->data[i * b->cols + k] = acc;
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_transpose2d(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(t->cols, t->rows);
  for (size_t i = 0; i < t->rows; ++i) {
    for (size_t j = 0; j < t->cols; ++j) {
      out->data[j * t->rows + i] = t->data[i * t->cols + j];
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sum_all(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(1, 1);
  double acc = 0.0;
  for (size_t i = 0; i < t->size; ++i) {
    acc += t->data[i];
  }
  out->data[0] = acc;
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sum_axis(b_lean_obj_arg TObj, uint32_t axis) {
  return torchlean_aten_tensor_box(torchlean_aten_reduce_axis(torchlean_aten_tensor_unbox(TObj), axis, 0));
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_mean_axis(b_lean_obj_arg TObj, uint32_t axis) {
  return torchlean_aten_tensor_box(torchlean_aten_reduce_axis(torchlean_aten_tensor_unbox(TObj), axis, 1));
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_softmax_last_dim(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  size_t cols = t->cols == 0 ? 1 : t->cols;
  if (t->size % cols != 0) {
    lean_internal_panic("torchlean_aten_tensor_softmax_last_dim_stub: bad last dimension");
  }
  size_t rows = t->size / cols;
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(t->rows, t->cols);
  torchlean_aten_copy_shape(out, t);
  for (size_t r = 0; r < rows; ++r) {
    double mx = t->data[r * cols];
    for (size_t j = 1; j < cols; ++j) {
      mx = fmax(mx, t->data[r * cols + j]);
    }
    double denom = 0.0;
    for (size_t j = 0; j < cols; ++j) {
      double e = exp(t->data[r * cols + j] - mx);
      out->data[r * cols + j] = e;
      denom += e;
    }
    for (size_t j = 0; j < cols; ++j) {
      out->data[r * cols + j] /= denom;
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_log_softmax_last_dim(b_lean_obj_arg TObj) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  size_t cols = t->cols == 0 ? 1 : t->cols;
  if (t->size % cols != 0) {
    lean_internal_panic("torchlean_aten_tensor_log_softmax_last_dim_stub: bad last dimension");
  }
  size_t rows = t->size / cols;
  torchlean_aten_tensor* out = torchlean_aten_unary_like(t);
  for (size_t r = 0; r < rows; ++r) {
    double mx = t->data[r * cols];
    for (size_t j = 1; j < cols; ++j) {
      mx = fmax(mx, t->data[r * cols + j]);
    }
    double denom = 0.0;
    for (size_t j = 0; j < cols; ++j) {
      denom += exp(t->data[r * cols + j] - mx);
    }
    double logDenom = log(denom);
    for (size_t j = 0; j < cols; ++j) {
      out->data[r * cols + j] = t->data[r * cols + j] - mx - logDenom;
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_layer_norm_last_dim(
    b_lean_obj_arg TObj, b_lean_obj_arg GammaObj, b_lean_obj_arg BetaObj, double eps) {
  torchlean_aten_tensor* t = torchlean_aten_tensor_unbox(TObj);
  torchlean_aten_tensor* gamma = torchlean_aten_tensor_unbox(GammaObj);
  torchlean_aten_tensor* beta = torchlean_aten_tensor_unbox(BetaObj);
  size_t cols = gamma->size;
  if (cols == 0 || beta->size != cols || t->size % cols != 0) {
    lean_internal_panic("torchlean_aten_tensor_layer_norm_last_dim_stub: shape mismatch");
  }
  size_t rows = t->size / cols;
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc(t->rows, t->cols);
  torchlean_aten_copy_shape(out, t);
  for (size_t r = 0; r < rows; ++r) {
    double mean = 0.0;
    for (size_t j = 0; j < cols; ++j) mean += t->data[r * cols + j];
    mean /= (double)cols;
    double var = 0.0;
    for (size_t j = 0; j < cols; ++j) {
      double d = t->data[r * cols + j] - mean;
      var += d * d;
    }
    var /= (double)cols;
    double inv = 1.0 / sqrt(var + eps);
    for (size_t j = 0; j < cols; ++j) {
      out->data[r * cols + j] = (t->data[r * cols + j] - mean) * inv * gamma->data[j] + beta->data[j];
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_conv2d(
    b_lean_obj_arg InputObj, b_lean_obj_arg WeightObj, b_lean_obj_arg BiasObj,
    uint32_t stride, uint32_t padding) {
  torchlean_aten_tensor* x = torchlean_aten_tensor_unbox(InputObj);
  torchlean_aten_tensor* w = torchlean_aten_tensor_unbox(WeightObj);
  torchlean_aten_tensor* b = torchlean_aten_tensor_unbox(BiasObj);
  if (!((x->ndim == 3 || x->ndim == 4) && w->ndim == 4)) {
    lean_internal_panic("torchlean_aten_tensor_conv2d_stub: expected 3D/4D input and 4D weight");
  }
  bool single = x->ndim == 3;
  size_t batch = single ? 1 : x->d0;
  size_t inC = single ? x->d0 : x->d1;
  size_t inH = single ? x->d1 : x->d2;
  size_t inW = single ? x->d2 : x->d3;
  size_t outC = w->d0, kInC = w->d1, kH = w->d2, kW = w->d3;
  if (inC != kInC || b->size != outC || stride == 0) {
    lean_internal_panic("torchlean_aten_tensor_conv2d_stub: shape mismatch");
  }
  size_t outH = (inH + 2 * (size_t)padding - kH) / (size_t)stride + 1;
  size_t outW = (inW + 2 * (size_t)padding - kW) / (size_t)stride + 1;
  torchlean_aten_tensor* out =
      single ? torchlean_aten_tensor_alloc_nd(3, outC, outH, outW, 1)
             : torchlean_aten_tensor_alloc4d(batch, outC, outH, outW);
  for (size_t n = 0; n < batch; ++n) {
    for (size_t oc = 0; oc < outC; ++oc) {
      for (size_t oh = 0; oh < outH; ++oh) {
        for (size_t ow = 0; ow < outW; ++ow) {
          double acc = b->data[oc];
          for (size_t ic = 0; ic < inC; ++ic) {
            for (size_t kh = 0; kh < kH; ++kh) {
              for (size_t kw = 0; kw < kW; ++kw) {
                long ih = (long)(oh * (size_t)stride + kh) - (long)padding;
                long iw = (long)(ow * (size_t)stride + kw) - (long)padding;
                if (ih >= 0 && iw >= 0 && (size_t)ih < inH && (size_t)iw < inW) {
                  size_t xi = single
                      ? ((ic * inH + (size_t)ih) * inW + (size_t)iw)
                      : ((n * inC + ic) * inH + (size_t)ih) * inW + (size_t)iw;
                  size_t wi = ((oc * inC + ic) * kH + kh) * kW + kw;
                  acc += x->data[xi] * w->data[wi];
                }
              }
            }
          }
          size_t oi = single
              ? ((oc * outH + oh) * outW + ow)
              : ((n * outC + oc) * outH + oh) * outW + ow;
          out->data[oi] = acc;
        }
      }
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_batchnorm_channel_first(
    b_lean_obj_arg XObj, b_lean_obj_arg GammaObj, b_lean_obj_arg BetaObj, double eps) {
  torchlean_aten_tensor* x = torchlean_aten_tensor_unbox(XObj);
  torchlean_aten_tensor* gamma = torchlean_aten_tensor_unbox(GammaObj);
  torchlean_aten_tensor* beta = torchlean_aten_tensor_unbox(BetaObj);
  if (!(x->ndim == 3 && gamma->size == x->d0 && beta->size == x->d0)) {
    lean_internal_panic("torchlean_aten_tensor_batchnorm_channel_first_stub: expected x=(C,H,W), gamma=(C), beta=(C)");
  }
  size_t channels = x->d0;
  size_t height = x->d1;
  size_t width = x->d2;
  size_t spatial = checked_mul_size(height, width,
      "torchlean_aten_tensor_batchnorm_channel_first_stub: spatial size overflow");
  torchlean_aten_tensor* out = torchlean_aten_tensor_alloc_nd(3, channels, height, width, 1);
  /* Match TorchLean's stateless channel-first normalization: per-channel mean/variance over the
     spatial coordinates of one `(C,H,W)` image. No running statistics live in this fallback. */
  for (size_t c = 0; c < channels; ++c) {
    double mean = 0.0;
    for (size_t i = 0; i < spatial; ++i) {
      mean += x->data[c * spatial + i];
    }
    mean /= (double)spatial;
    double var = 0.0;
    for (size_t i = 0; i < spatial; ++i) {
      double d = x->data[c * spatial + i] - mean;
      var += d * d;
    }
    var /= (double)spatial;
    double inv = 1.0 / sqrt(var + eps);
    for (size_t i = 0; i < spatial; ++i) {
      out->data[c * spatial + i] =
          (x->data[c * spatial + i] - mean) * inv * gamma->data[c] + beta->data[c];
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_max_pool2d(
    b_lean_obj_arg InputObj, uint32_t kH, uint32_t kW, uint32_t stride, uint32_t padding) {
  torchlean_aten_tensor* x = torchlean_aten_tensor_unbox(InputObj);
  if (!((x->ndim == 3 || x->ndim == 4) && kH != 0 && kW != 0 && stride != 0)) {
    lean_internal_panic("torchlean_aten_tensor_max_pool2d_stub: expected 3D/4D input and nonzero kernel/stride");
  }
  bool single = x->ndim == 3;
  size_t batch = single ? 1 : x->d0;
  size_t channels = single ? x->d0 : x->d1;
  size_t inH = single ? x->d1 : x->d2;
  size_t inW = single ? x->d2 : x->d3;
  size_t outH = (inH + 2 * (size_t)padding - (size_t)kH) / (size_t)stride + 1;
  size_t outW = (inW + 2 * (size_t)padding - (size_t)kW) / (size_t)stride + 1;
  torchlean_aten_tensor* out =
      single ? torchlean_aten_tensor_alloc_nd(3, channels, outH, outW, 1)
             : torchlean_aten_tensor_alloc4d(batch, channels, outH, outW);
  /* PyTorch max-pool treats padded locations as negative infinity; ignoring out-of-bounds
     locations here gives the same result for finite windows. */
  for (size_t n = 0; n < batch; ++n) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t oh = 0; oh < outH; ++oh) {
        for (size_t ow = 0; ow < outW; ++ow) {
          double best = -INFINITY;
          for (size_t kh = 0; kh < (size_t)kH; ++kh) {
            for (size_t kw = 0; kw < (size_t)kW; ++kw) {
              long ih = (long)(oh * (size_t)stride + kh) - (long)padding;
              long iw = (long)(ow * (size_t)stride + kw) - (long)padding;
              if (ih >= 0 && iw >= 0 && (size_t)ih < inH && (size_t)iw < inW) {
                size_t xi = single
                    ? ((c * inH + (size_t)ih) * inW + (size_t)iw)
                    : ((n * channels + c) * inH + (size_t)ih) * inW + (size_t)iw;
                if (x->data[xi] > best) {
                  best = x->data[xi];
                }
              }
            }
          }
          size_t oi = single
              ? ((c * outH + oh) * outW + ow)
              : ((n * channels + c) * outH + oh) * outW + ow;
          out->data[oi] = best;
        }
      }
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_avg_pool2d(
    b_lean_obj_arg InputObj, uint32_t kH, uint32_t kW, uint32_t stride, uint32_t padding) {
  torchlean_aten_tensor* x = torchlean_aten_tensor_unbox(InputObj);
  if (!((x->ndim == 3 || x->ndim == 4) && kH != 0 && kW != 0 && stride != 0)) {
    lean_internal_panic("torchlean_aten_tensor_avg_pool2d_stub: expected 3D/4D input and nonzero kernel/stride");
  }
  bool single = x->ndim == 3;
  size_t batch = single ? 1 : x->d0;
  size_t channels = single ? x->d0 : x->d1;
  size_t inH = single ? x->d1 : x->d2;
  size_t inW = single ? x->d2 : x->d3;
  size_t outH = (inH + 2 * (size_t)padding - (size_t)kH) / (size_t)stride + 1;
  size_t outW = (inW + 2 * (size_t)padding - (size_t)kW) / (size_t)stride + 1;
  double denom = (double)((size_t)kH * (size_t)kW);
  torchlean_aten_tensor* out =
      single ? torchlean_aten_tensor_alloc_nd(3, channels, outH, outW, 1)
             : torchlean_aten_tensor_alloc4d(batch, channels, outH, outW);
  /* Count padded zeros in the denominator, matching PyTorch's default `count_include_pad=true`
     and TorchLean's padded average-pooling spec. */
  for (size_t n = 0; n < batch; ++n) {
    for (size_t c = 0; c < channels; ++c) {
      for (size_t oh = 0; oh < outH; ++oh) {
        for (size_t ow = 0; ow < outW; ++ow) {
          double acc = 0.0;
          for (size_t kh = 0; kh < (size_t)kH; ++kh) {
            for (size_t kw = 0; kw < (size_t)kW; ++kw) {
              long ih = (long)(oh * (size_t)stride + kh) - (long)padding;
              long iw = (long)(ow * (size_t)stride + kw) - (long)padding;
              if (ih >= 0 && iw >= 0 && (size_t)ih < inH && (size_t)iw < inW) {
                size_t xi = single
                    ? ((c * inH + (size_t)ih) * inW + (size_t)iw)
                    : ((n * channels + c) * inH + (size_t)ih) * inW + (size_t)iw;
                acc += x->data[xi];
              }
            }
          }
          size_t oi = single
              ? ((c * outH + oh) * outW + ow)
              : ((n * channels + c) * outH + oh) * outW + ow;
          out->data[oi] = acc / denom;
        }
      }
    }
  }
  return torchlean_aten_tensor_box(out);
}

LEAN_EXPORT lean_obj_res torchlean_aten_tensor_multi_head_attention(
    b_lean_obj_arg WqObj, b_lean_obj_arg WkObj, b_lean_obj_arg WvObj, b_lean_obj_arg WoObj,
    b_lean_obj_arg XObj, b_lean_obj_arg MaskObj, uint32_t hasMask, uint32_t numHeads,
    uint32_t headDim) {
  (void)WqObj;
  (void)WkObj;
  (void)WvObj;
  (void)WoObj;
  (void)XObj;
  (void)MaskObj;
  (void)hasMask;
  (void)numHeads;
  (void)headDim;
  lean_internal_panic("torchlean_aten_tensor_multi_head_attention_stub: libtorch build required");
  return torchlean_aten_tensor_box(torchlean_aten_tensor_alloc(0, 0));
}
