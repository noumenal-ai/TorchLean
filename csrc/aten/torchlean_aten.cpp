#include <lean/lean.h>
#include <torch/torch.h>
#include <torch/cuda.h>

#include "torchlean_size_common.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <vector>

namespace {

struct torchlean_aten_tensor {
  torch::Tensor tensor;
};

void torchlean_aten_tensor_finalize(void* ptr) {
  auto* t = static_cast<torchlean_aten_tensor*>(ptr);
  delete t;
}

void torchlean_aten_tensor_foreach(void* ptr, b_lean_obj_arg fn) {
  (void)ptr;
  (void)fn;
}

lean_external_class* torchlean_aten_tensor_class = nullptr;

lean_external_class* torchlean_aten_tensor_get_class() {
  if (!torchlean_aten_tensor_class) {
    torchlean_aten_tensor_class =
        lean_register_external_class(torchlean_aten_tensor_finalize, torchlean_aten_tensor_foreach);
  }
  return torchlean_aten_tensor_class;
}

torchlean_aten_tensor* unbox_tensor(b_lean_obj_arg obj) {
  lean_object* o = (lean_object*)obj;
  if (!lean_is_external(o)) {
    lean_internal_panic("torchlean_aten_tensor: expected external object");
  }
  return static_cast<torchlean_aten_tensor*>(lean_get_external_data(o));
}

lean_obj_res box_tensor(torch::Tensor tensor) {
  auto* out = new torchlean_aten_tensor{std::move(tensor)};
  return lean_alloc_external(torchlean_aten_tensor_get_class(), out);
}

lean_object* mk_float_array_from_tensor(const torch::Tensor& tensor) {
  torch::Tensor cpu = tensor.to(torch::kCPU).to(torch::kFloat64).contiguous();
  const auto n = static_cast<size_t>(cpu.numel());
  const double* src = cpu.data_ptr<double>();

  lean_object* out = lean_mk_empty_float_array(lean_box(n));
  double* dst = lean_float_array_cptr(out);
  for (size_t i = 0; i < n; ++i) {
    dst[i] = src[i];
  }
  lean_sarray_set_size(out, n);
  return out;
}

lean_obj_res empty_tensor() {
  auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
  return box_tensor(torch::empty({0}, opts));
}

lean_object* empty_float_array() {
  lean_object* out = lean_mk_empty_float_array(lean_box(0));
  lean_sarray_set_size(out, 0);
  return out;
}

torch::Device device_from_tag(uint32_t deviceTag) {
  if (deviceTag == 0) {
    return torch::Device(torch::kCPU);
  }
  if (deviceTag == 1) {
    if (!torch::cuda::is_available()) {
      lean_internal_panic("torchlean_aten: CUDA requested but torch::cuda::is_available() is false");
    }
    return torch::Device(torch::kCUDA);
  }
  lean_internal_panic("torchlean_aten: unknown device tag");
  return torch::Device(torch::kCPU);
}

std::vector<int64_t> shape_from_rank(uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2,
                                     uint32_t d3, const char* ctx) {
  switch (rank) {
    case 0:
      return {};
    case 1:
      return {static_cast<int64_t>(d0)};
    case 2:
      return {static_cast<int64_t>(d0), static_cast<int64_t>(d1)};
    case 3:
      return {static_cast<int64_t>(d0), static_cast<int64_t>(d1), static_cast<int64_t>(d2)};
    case 4:
      return {static_cast<int64_t>(d0), static_cast<int64_t>(d1), static_cast<int64_t>(d2),
              static_cast<int64_t>(d3)};
    default:
      lean_internal_panic(ctx);
      return {};
  }
}

size_t numel_from_shape(const std::vector<int64_t>& shape, const char* ctx) {
  size_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) {
      lean_internal_panic(ctx);
    }
    n = checked_mul_size(n, static_cast<size_t>(d), ctx);
  }
  return n;
}

torch::Tensor tensor_from_float_array(b_lean_obj_arg AObj, uint32_t rows, uint32_t cols,
                                      uint32_t deviceTag) {
  size_t R = (size_t)rows, C = (size_t)cols;
  size_t expected = checked_mul_size(R, C, "torchlean_aten_tensor_from_float_array: size overflow");
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != expected) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  auto cpuOpts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
  torch::Tensor x =
      torch::from_blob(const_cast<double*>(a), {static_cast<int64_t>(R), static_cast<int64_t>(C)},
                       cpuOpts)
          .clone();
  return x.to(torch::kFloat32).to(device_from_tag(deviceTag));
}

torch::Tensor tensor4d_from_float_array(b_lean_obj_arg AObj, uint32_t n, uint32_t c, uint32_t h,
                                        uint32_t w, uint32_t deviceTag) {
  size_t N = (size_t)n, C = (size_t)c, H = (size_t)h, W = (size_t)w;
  size_t expected = checked_mul_size(checked_mul_size(N, C, "torchlean_aten_tensor_from_float_array4d: NC overflow"),
                                     checked_mul_size(H, W, "torchlean_aten_tensor_from_float_array4d: HW overflow"),
                                     "torchlean_aten_tensor_from_float_array4d: size overflow");
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != expected) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array4d: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  auto cpuOpts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
  torch::Tensor x =
      torch::from_blob(const_cast<double*>(a),
                       {static_cast<int64_t>(N), static_cast<int64_t>(C),
                        static_cast<int64_t>(H), static_cast<int64_t>(W)},
                       cpuOpts)
          .clone();
  return x.to(torch::kFloat32).to(device_from_tag(deviceTag));
}

torch::Tensor tensor_nd_from_float_array(b_lean_obj_arg AObj, uint32_t rank, uint32_t d0,
                                         uint32_t d1, uint32_t d2, uint32_t d3,
                                         uint32_t deviceTag) {
  auto shape = shape_from_rank(rank, d0, d1, d2, d3,
                               "torchlean_aten_tensor_from_float_array_nd: rank must be <= 4");
  size_t expected = numel_from_shape(shape, "torchlean_aten_tensor_from_float_array_nd: size overflow");
  lean_object* A = (lean_object*)AObj;
  if (lean_sarray_size(A) != expected) {
    lean_internal_panic("torchlean_aten_tensor_from_float_array_nd: FloatArray.size mismatch");
  }
  const double* a = lean_float_array_cptr(A);
  auto cpuOpts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
  torch::Tensor x = torch::from_blob(const_cast<double*>(a), shape, cpuOpts).clone();
  return x.to(torch::kFloat32).to(device_from_tag(deviceTag));
}

}  // namespace

extern "C" LEAN_EXPORT uint32_t torchlean_aten_available(uint32_t unit) {
  (void)unit;
  return 1;
}

extern "C" LEAN_EXPORT uint32_t torchlean_aten_cuda_available(uint32_t unit) {
  (void)unit;
  return torch::cuda::is_available() ? 1 : 0;
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_relu_float_array(b_lean_obj_arg AObj) {
  try {
    lean_object* A = (lean_object*)AObj;
    size_t n = lean_sarray_size(A);
    const double* a = lean_float_array_cptr(A);

    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor x = torch::from_blob(const_cast<double*>(a), {static_cast<int64_t>(n)}, opts).clone();
    return mk_float_array_from_tensor(torch::relu(x));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_float_array();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array(
    b_lean_obj_arg AObj, uint32_t rows, uint32_t cols, uint32_t deviceTag) {
  try {
    return box_tensor(tensor_from_float_array(AObj, rows, cols, deviceTag));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array4d(
    b_lean_obj_arg AObj, uint32_t n, uint32_t c, uint32_t h, uint32_t w, uint32_t deviceTag) {
  try {
    return box_tensor(tensor4d_from_float_array(AObj, n, c, h, w, deviceTag));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_from_float_array_nd(
    b_lean_obj_arg AObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t deviceTag) {
  try {
    return box_tensor(tensor_nd_from_float_array(AObj, rank, d0, d1, d2, d3, deviceTag));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_to_float_array(b_lean_obj_arg TObj) {
  try {
    return mk_float_array_from_tensor(unbox_tensor(TObj)->tensor);
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_float_array();
  }
}

extern "C" LEAN_EXPORT uint32_t torchlean_aten_tensor_device(b_lean_obj_arg TObj) {
  auto device = unbox_tensor(TObj)->tensor.device();
  return device.is_cuda() ? 1 : 0;
}

extern "C" LEAN_EXPORT uint64_t torchlean_aten_tensor_numel(b_lean_obj_arg TObj) {
  return static_cast<uint64_t>(unbox_tensor(TObj)->tensor.numel());
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_to_device(b_lean_obj_arg TObj,
                                                                     uint32_t deviceTag) {
  try {
    return box_tensor(unbox_tensor(TObj)->tensor.to(device_from_tag(deviceTag)));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_reshape_nd(
    b_lean_obj_arg TObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
  try {
    auto shape = shape_from_rank(rank, d0, d1, d2, d3,
                                 "torchlean_aten_tensor_reshape_nd: rank must be <= 4");
    return box_tensor(unbox_tensor(TObj)->tensor.reshape(shape).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_broadcast_to_nd(
    b_lean_obj_arg TObj, uint32_t rank, uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3) {
  try {
    auto shape = shape_from_rank(rank, d0, d1, d2, d3,
                                 "torchlean_aten_tensor_broadcast_to_nd: rank must be <= 4");
    return box_tensor(unbox_tensor(TObj)->tensor.expand(shape).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_relu(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::relu(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sigmoid(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::sigmoid(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_tanh(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::tanh(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_gelu(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::gelu(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_add(b_lean_obj_arg AObj,
                                                              b_lean_obj_arg BObj) {
  try {
    return box_tensor(unbox_tensor(AObj)->tensor + unbox_tensor(BObj)->tensor);
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sub(b_lean_obj_arg AObj,
                                                              b_lean_obj_arg BObj) {
  try {
    return box_tensor(unbox_tensor(AObj)->tensor - unbox_tensor(BObj)->tensor);
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_mul(b_lean_obj_arg AObj,
                                                              b_lean_obj_arg BObj) {
  try {
    return box_tensor(unbox_tensor(AObj)->tensor * unbox_tensor(BObj)->tensor);
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_maximum(b_lean_obj_arg AObj,
                                                                  b_lean_obj_arg BObj) {
  try {
    return box_tensor(torch::maximum(unbox_tensor(AObj)->tensor, unbox_tensor(BObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_minimum(b_lean_obj_arg AObj,
                                                                  b_lean_obj_arg BObj) {
  try {
    return box_tensor(torch::minimum(unbox_tensor(AObj)->tensor, unbox_tensor(BObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_scale(b_lean_obj_arg TObj, double c) {
  try {
    return box_tensor(unbox_tensor(TObj)->tensor * c);
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_abs(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::abs(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sqrt(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::sqrt(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_clamp(b_lean_obj_arg TObj,
                                                                double lo, double hi) {
  try {
    return box_tensor(torch::clamp(unbox_tensor(TObj)->tensor, lo, hi));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_exp(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::exp(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_log(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::log(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_inv(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::reciprocal(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_softplus(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::softplus(unbox_tensor(TObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_matmul(b_lean_obj_arg AObj,
                                                                 b_lean_obj_arg BObj) {
  try {
    return box_tensor(torch::matmul(unbox_tensor(AObj)->tensor, unbox_tensor(BObj)->tensor));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_transpose2d(b_lean_obj_arg TObj) {
  try {
    return box_tensor(unbox_tensor(TObj)->tensor.transpose(-2, -1).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sum_all(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::sum(unbox_tensor(TObj)->tensor).reshape({1, 1}));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_sum_axis(b_lean_obj_arg TObj,
                                                                   uint32_t axis) {
  try {
    return box_tensor(torch::sum(unbox_tensor(TObj)->tensor, static_cast<int64_t>(axis)).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_mean_axis(b_lean_obj_arg TObj,
                                                                    uint32_t axis) {
  try {
    return box_tensor(torch::mean(unbox_tensor(TObj)->tensor, static_cast<int64_t>(axis)).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_softmax_last_dim(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::softmax(unbox_tensor(TObj)->tensor, -1));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_log_softmax_last_dim(b_lean_obj_arg TObj) {
  try {
    return box_tensor(torch::log_softmax(unbox_tensor(TObj)->tensor, -1));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_layer_norm_last_dim(
    b_lean_obj_arg TObj, b_lean_obj_arg GammaObj, b_lean_obj_arg BetaObj, double eps) {
  try {
    const auto& x = unbox_tensor(TObj)->tensor;
    const auto& gamma = unbox_tensor(GammaObj)->tensor.reshape({-1});
    const auto& beta = unbox_tensor(BetaObj)->tensor.reshape({-1});
    return box_tensor(torch::layer_norm(x, {gamma.numel()}, gamma, beta, eps));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_batchnorm_channel_first(
    b_lean_obj_arg XObj, b_lean_obj_arg GammaObj, b_lean_obj_arg BetaObj, double eps) {
  try {
    const auto& x = unbox_tensor(XObj)->tensor;
    const auto gamma = unbox_tensor(GammaObj)->tensor.reshape({-1, 1});
    const auto beta = unbox_tensor(BetaObj)->tensor.reshape({-1, 1});
    const int64_t channels = x.size(0);
    // TorchLean's eager BatchNorm has no running statistics and no explicit batch axis. It is
    // closer to instance normalization over each channel's spatial coordinates, so compute that
    // formula directly with ATen tensor ops instead of calling a stateful BatchNorm module.
    auto flat = x.reshape({channels, -1});
    auto mean = flat.mean(1, true);
    auto centered = flat - mean;
    auto var = centered.pow(2).mean(1, true).clamp_min(0.0);
    auto out = centered / torch::sqrt(var + eps);
    out = out * gamma + beta;
    return box_tensor(out.reshape_as(x).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_conv2d(
    b_lean_obj_arg InputObj, b_lean_obj_arg WeightObj, b_lean_obj_arg BiasObj,
    uint32_t stride, uint32_t padding) {
  try {
    const auto& inputRaw = unbox_tensor(InputObj)->tensor;
    const auto& weight = unbox_tensor(WeightObj)->tensor;
    const auto& bias = unbox_tensor(BiasObj)->tensor.reshape({-1});
    bool single = inputRaw.dim() == 3;
    torch::Tensor input = single ? inputRaw.unsqueeze(0) : inputRaw;
    torch::Tensor out = torch::conv2d(input, weight, bias,
                                      {static_cast<int64_t>(stride), static_cast<int64_t>(stride)},
                                      {static_cast<int64_t>(padding), static_cast<int64_t>(padding)});
    return box_tensor(single ? out.squeeze(0).contiguous() : out.contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_max_pool2d(
    b_lean_obj_arg InputObj, uint32_t kH, uint32_t kW, uint32_t stride, uint32_t padding) {
  try {
    const auto& inputRaw = unbox_tensor(InputObj)->tensor;
    bool single = inputRaw.dim() == 3;
    // TorchLean models use `(C,H,W)` images. PyTorch pooling uses `(N,C,H,W)`, so we add a
    // temporary batch dimension for single-image tensors and remove it again after the call.
    torch::Tensor input = single ? inputRaw.unsqueeze(0) : inputRaw;
    torch::Tensor out = torch::max_pool2d(
        input,
        {static_cast<int64_t>(kH), static_cast<int64_t>(kW)},
        {static_cast<int64_t>(stride), static_cast<int64_t>(stride)},
        {static_cast<int64_t>(padding), static_cast<int64_t>(padding)});
    return box_tensor(single ? out.squeeze(0).contiguous() : out.contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_avg_pool2d(
    b_lean_obj_arg InputObj, uint32_t kH, uint32_t kW, uint32_t stride, uint32_t padding) {
  try {
    const auto& inputRaw = unbox_tensor(InputObj)->tensor;
    bool single = inputRaw.dim() == 3;
    // Keep PyTorch's default average-pool padding convention (`count_include_pad=true`), which is
    // also the convention used by the TorchLean padded average-pooling spec.
    torch::Tensor input = single ? inputRaw.unsqueeze(0) : inputRaw;
    torch::Tensor out = torch::avg_pool2d(
        input,
        {static_cast<int64_t>(kH), static_cast<int64_t>(kW)},
        {static_cast<int64_t>(stride), static_cast<int64_t>(stride)},
        {static_cast<int64_t>(padding), static_cast<int64_t>(padding)});
    return box_tensor(single ? out.squeeze(0).contiguous() : out.contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_tensor_multi_head_attention(
    b_lean_obj_arg WqObj, b_lean_obj_arg WkObj, b_lean_obj_arg WvObj, b_lean_obj_arg WoObj,
    b_lean_obj_arg XObj, b_lean_obj_arg MaskObj, uint32_t hasMask, uint32_t numHeads,
    uint32_t headDim) {
  try {
    const auto& wq = unbox_tensor(WqObj)->tensor;
    const auto& wk = unbox_tensor(WkObj)->tensor;
    const auto& wv = unbox_tensor(WvObj)->tensor;
    const auto& wo = unbox_tensor(WoObj)->tensor;
    const auto& x = unbox_tensor(XObj)->tensor;
    const int64_t n = x.size(0);
    const int64_t h = static_cast<int64_t>(numHeads);
    const int64_t d = static_cast<int64_t>(headDim);
    const int64_t proj = h * d;
    auto q = torch::matmul(x, wq).reshape({n, h, d}).permute({1, 0, 2}).contiguous();
    auto k = torch::matmul(x, wk).reshape({n, h, d}).permute({1, 0, 2}).contiguous();
    auto v = torch::matmul(x, wv).reshape({n, h, d}).permute({1, 0, 2}).contiguous();
    auto scores = torch::matmul(q, k.transpose(-2, -1)) / std::sqrt(static_cast<double>(d));
    if (hasMask != 0) {
      auto mask = unbox_tensor(MaskObj)->tensor;
      auto maskBool = mask.to(torch::kBool).unsqueeze(0).expand({h, n, n});
      scores = scores.masked_fill(maskBool.logical_not(), -1000.0);
    }
    auto probs = torch::softmax(scores, -1);
    auto heads = torch::matmul(probs, v);
    auto merged = heads.permute({1, 0, 2}).contiguous().reshape({n, proj});
    return box_tensor(torch::matmul(merged, wo).contiguous());
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_tensor();
  }
}

extern "C" LEAN_EXPORT lean_obj_res torchlean_aten_dgemm_float_array(
    b_lean_obj_arg AObj, b_lean_obj_arg BObj, uint32_t m, uint32_t n, uint32_t p) {
  try {
    size_t M = (size_t)m, N = (size_t)n, P = (size_t)p;
    size_t aSz = checked_mul_size(M, N, "torchlean_aten_dgemm_float_array: A size overflow");
    size_t bSz = checked_mul_size(N, P, "torchlean_aten_dgemm_float_array: B size overflow");

    lean_object* A = (lean_object*)AObj;
    lean_object* B = (lean_object*)BObj;
    if (lean_sarray_size(A) != aSz) {
      lean_internal_panic("torchlean_aten_dgemm_float_array: A.size mismatch");
    }
    if (lean_sarray_size(B) != bSz) {
      lean_internal_panic("torchlean_aten_dgemm_float_array: B.size mismatch");
    }

    const double* a = lean_float_array_cptr(A);
    const double* b = lean_float_array_cptr(B);
    auto opts = torch::TensorOptions().dtype(torch::kFloat64).device(torch::kCPU);
    torch::Tensor lhs =
        torch::from_blob(const_cast<double*>(a), {static_cast<int64_t>(M), static_cast<int64_t>(N)}, opts)
            .clone();
    torch::Tensor rhs =
        torch::from_blob(const_cast<double*>(b), {static_cast<int64_t>(N), static_cast<int64_t>(P)}, opts)
            .clone();
    return mk_float_array_from_tensor(torch::matmul(lhs, rhs));
  } catch (const std::exception& ex) {
    lean_internal_panic(ex.what());
    return empty_float_array();
  }
}
