/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

/-!
# ATen / libtorch bridge

Small tensor and host-array entry points backed by PyTorch ATen when TorchLean is built with
`-K libtorch=true`. Ordinary builds link the matching C fallback, so importing this module never
forces a PyTorch dependency.

This module is intentionally narrow. It gives TorchLean a real native path to call libtorch/ATen
without going through Python. The opaque tensor handle is a runtime object, not proof evidence:
theorems still need specs, contracts, or certificates if they claim agreement with Lean semantics.

The first supported use case is CUDA no-grad inference. Training still records TorchLean's own
autograd tape; ATen kernels only replace forward values when the session explicitly opts into the
no-grad side table.
-/

@[expose] public section

namespace NN.Runtime.PyTorch.ATen

@[extern "torchlean_aten_available"]
opaque availableRaw (_ : UInt32) : UInt32

/-- Whether this build is linked against the real ATen/libtorch implementation. -/
def available : Bool :=
  availableRaw 0 != 0

@[extern "torchlean_aten_cuda_available"]
opaque cudaAvailableRaw (_ : UInt32) : UInt32

/-- Whether the linked ATen runtime reports CUDA as available. False for fallback builds. -/
def cudaAvailable : Bool :=
  cudaAvailableRaw 0 != 0

/-- Apply ReLU to a flat host array. With `-K libtorch=true`, this calls `torch::relu`. -/
@[extern "torchlean_aten_relu_float_array"]
opaque reluFloatArray (xs : FloatArray) : FloatArray

/--
Row-major matrix multiplication for Lean `FloatArray`s.

`a` has shape `m × n`, `b` has shape `n × p`, and the result has shape `m × p`. With
`-K libtorch=true`, this calls `torch::matmul`; otherwise it uses the portable C fallback with the
same row-major contract.
-/
@[extern "torchlean_aten_dgemm_float_array"]
opaque dgemmFloatArray (a b : FloatArray) (m n p : UInt32) : FloatArray

/-! ## Opaque ATen tensor handles -/

/-- Device tag used by the ATen bridge. -/
inductive Device where
  | cpu
  | cuda
deriving DecidableEq, Repr

namespace Device

/-- Native ABI tag: `0 = CPU`, `1 = CUDA`. -/
def toTag : Device → UInt32
  | .cpu => 0
  | .cuda => 1

/-- Decode the native ABI tag returned by ATen. Unknown tags are treated as CPU. -/
def ofTag : UInt32 → Device
  | 1 => .cuda
  | _ => .cpu

end Device

/--
Opaque handle to a native ATen tensor.

With `-K libtorch=true`, this wraps a `torch::Tensor`. In default builds, it wraps a small C fallback
tensor so the Lean API remains importable and testable without PyTorch installed.
-/
opaque Tensor : Type

/--
Runtime inhabitance witness for the opaque ATen tensor handle.

This is a boundary axiom, not a mathematical claim about neural-network semantics. It exists because
Lean code generation needs opaque extern return types to be inhabited; actual tensor values are
constructed by the native allocation/copy functions below.
-/
axiom instNonemptyTensor : Nonempty Tensor
attribute [instance] instNonemptyTensor

namespace Tensor

@[extern "torchlean_aten_tensor_from_float_array"]
opaque fromFloatArrayRaw (xs : FloatArray) (rows cols : UInt32) (device : UInt32) : Tensor

/-- Create a row-major 2D ATen tensor from a Lean `FloatArray`. -/
def fromFloatArray (xs : FloatArray) (rows cols : UInt32) (device : Device := .cpu) : Tensor :=
  fromFloatArrayRaw xs rows cols device.toTag

@[extern "torchlean_aten_tensor_from_float_array4d"]
opaque fromFloatArray4dRaw
    (xs : FloatArray) (n c h w : UInt32) (device : UInt32) : Tensor

/-- Create a row-major 4D ATen tensor from a Lean `FloatArray`. -/
def fromFloatArray4d (xs : FloatArray) (n c h w : UInt32) (device : Device := .cpu) : Tensor :=
  fromFloatArray4dRaw xs n c h w device.toTag

@[extern "torchlean_aten_tensor_from_float_array_nd"]
opaque fromFloatArrayNDRaw
    (xs : FloatArray) (rank d0 d1 d2 d3 : UInt32) (device : UInt32) : Tensor

/--
Create a rank-0-to-rank-4 ATen tensor from a row-major Lean `FloatArray`.

The native ABI uses `rank` plus four dimension slots. Unused slots are ignored. Rank `0` is a
scalar-shaped tensor with one element.
-/
def fromFloatArrayND (xs : FloatArray) (rank d0 d1 d2 d3 : UInt32)
    (device : Device := .cpu) : Tensor :=
  fromFloatArrayNDRaw xs rank d0 d1 d2 d3 device.toTag

@[extern "torchlean_aten_tensor_to_float_array"]
opaque toFloatArray (x : Tensor) : FloatArray

@[extern "torchlean_aten_tensor_device"]
opaque deviceRaw (x : Tensor) : UInt32

/-- Device where the native tensor currently lives. -/
def device (x : Tensor) : Device :=
  Device.ofTag (deviceRaw x)

@[extern "torchlean_aten_tensor_numel"]
opaque numel (x : Tensor) : UInt64

@[extern "torchlean_aten_tensor_to_device"]
opaque toDeviceRaw (x : Tensor) (device : UInt32) : Tensor

/-- Move a tensor to CPU or CUDA through ATen. The fallback build keeps tensors on CPU. -/
def toDevice (x : Tensor) (device : Device) : Tensor :=
  toDeviceRaw x device.toTag

@[extern "torchlean_aten_tensor_reshape_nd"]
opaque reshapeNDRaw (x : Tensor) (rank d0 d1 d2 d3 : UInt32) : Tensor

/-- Reshape a tensor to a rank-0-to-rank-4 row-major shape. -/
def reshapeND (x : Tensor) (rank d0 d1 d2 d3 : UInt32) : Tensor :=
  reshapeNDRaw x rank d0 d1 d2 d3

@[extern "torchlean_aten_tensor_broadcast_to_nd"]
opaque broadcastToNDRaw (x : Tensor) (rank d0 d1 d2 d3 : UInt32) : Tensor

/-- Broadcast a tensor to a rank-0-to-rank-4 shape through ATen `expand`. -/
def broadcastToND (x : Tensor) (rank d0 d1 d2 d3 : UInt32) : Tensor :=
  broadcastToNDRaw x rank d0 d1 d2 d3

@[extern "torchlean_aten_tensor_relu"]
opaque relu (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_sigmoid"]
opaque sigmoid (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_tanh"]
opaque tanh (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_gelu"]
opaque gelu (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_add"]
opaque add (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_sub"]
opaque sub (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_mul"]
opaque mul (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_maximum"]
opaque maximum (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_minimum"]
opaque minimum (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_scale"]
opaque scale (x : Tensor) (c : Float) : Tensor

@[extern "torchlean_aten_tensor_abs"]
opaque abs (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_sqrt"]
opaque sqrt (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_clamp"]
opaque clamp (x : Tensor) (lo hi : Float) : Tensor

@[extern "torchlean_aten_tensor_exp"]
opaque exp (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_log"]
opaque log (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_inv"]
opaque inv (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_softplus"]
opaque softplus (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_matmul"]
opaque matmul (x y : Tensor) : Tensor

@[extern "torchlean_aten_tensor_transpose2d"]
opaque transpose2d (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_sum_all"]
opaque sumAll (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_sum_axis"]
opaque sumAxis (x : Tensor) (axis : UInt32) : Tensor

@[extern "torchlean_aten_tensor_mean_axis"]
opaque meanAxis (x : Tensor) (axis : UInt32) : Tensor

@[extern "torchlean_aten_tensor_softmax_last_dim"]
opaque softmaxLastDim (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_log_softmax_last_dim"]
opaque logSoftmaxLastDim (x : Tensor) : Tensor

@[extern "torchlean_aten_tensor_layer_norm_last_dim"]
opaque layerNormLastDim (x gamma beta : Tensor) (eps : Float) : Tensor

/- TorchLean's channel-first BatchNorm is stateless over one `(C,H,W)` image, so the native side
   computes the same formula directly instead of using PyTorch running statistics. -/
@[extern "torchlean_aten_tensor_batchnorm_channel_first"]
opaque batchnormChannelFirst (x gamma beta : Tensor) (eps : Float) : Tensor

@[extern "torchlean_aten_tensor_conv2d"]
opaque conv2d (input weight bias : Tensor) (stride padding : UInt32) : Tensor

/- The 2D pooling wrappers accept TorchLean's no-batch `(C,H,W)` convention and the native side
   temporarily adds a batch dimension for PyTorch. -/
@[extern "torchlean_aten_tensor_max_pool2d"]
opaque maxPool2d (input : Tensor) (kH kW stride padding : UInt32) : Tensor

@[extern "torchlean_aten_tensor_avg_pool2d"]
opaque avgPool2d (input : Tensor) (kH kW stride padding : UInt32) : Tensor

@[extern "torchlean_aten_tensor_multi_head_attention"]
opaque multiHeadAttention
    (wq wk wv wo x mask : Tensor) (hasMask numHeads headDim : UInt32) : Tensor

end Tensor

end NN.Runtime.PyTorch.ATen
