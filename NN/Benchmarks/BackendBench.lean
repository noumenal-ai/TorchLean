/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import NN.Runtime.PyTorch.ATen
public import NN.Runtime.Autograd.Torch.Core
public import NN.Runtime.Autograd.Engine.Cuda.Buffer
public import NN.Runtime.Autograd.Engine.Cuda.Kernels
public import NN.Runtime.Autograd.Engine.Cuda.ConvPool

/-!
# Native backend benchmark

Small forward-only benchmark for comparing:
- TorchLean through the optional ATen/libtorch bridge,
- TorchLean through the existing custom CUDA buffer kernels.

The companion Python script benchmarks raw PyTorch on the same shapes and produces plots.
-/

@[expose] public section

namespace NN.Benchmarks.BackendBench

structure BenchRow where
  workload : String
  backend : String
  meanMs : Float
  iters : Nat
  device : String
deriving Repr

def BenchRow.header : String :=
  "workload,backend,mean_ms,iters,device"

def BenchRow.csv (r : BenchRow) : String :=
  String.intercalate "," [
    r.workload,
    r.backend,
    toString r.meanMs,
    toString r.iters,
    r.device
  ]

def u32 (n : Nat) : UInt32 :=
  UInt32.ofNat n

def deterministicArray (n : Nat) (scale : Float := 0.01) : FloatArray :=
  Id.run do
    let mut xs := FloatArray.emptyWithCapacity n
    for i in [0:n] do
      let k := Float.ofNat ((i * 1103515245 + 12345) % 997)
      xs := xs.push ((k - 498.0) * scale)
    pure xs

def touchArray (xs : FloatArray) : Float :=
  if xs.size == 0 then
    0.0
  else
    xs.get! 0

def scalarValue : Spec.Tensor Float Spec.Shape.scalar → Float
  | .scalar x => x

/-- Benchmark-only phantom-shape cast for session references after shape-preserving kernels. -/
def castRef {α : Type} {s t : Spec.Shape}
    (r : Runtime.Autograd.Torch.TensorRef α s) :
    Runtime.Autograd.Torch.TensorRef α t :=
  { id := r.id }

def timeMeanMs (iters : Nat) (body : Nat → IO Float) : IO (Float × Float) := do
  let t0 ← IO.monoNanosNow
  let mut checksum := 0.0
  for i in [0:iters] do
    let v ← body i
    checksum := checksum + v
  let t1 ← IO.monoNanosNow
  pure ((Float.ofNat (t1 - t0)) / 1000000.0 / Float.ofNat iters, checksum)

def iterScale (i : Nat) : Float :=
  1.0 + 0.000001 * Float.ofNat (i % 17)

inductive SizePreset where
  | small
  | large
  | xlarge
deriving Repr, DecidableEq

def SizePreset.parse (s : String) : SizePreset :=
  if s == "xlarge" || s == "huge" || s == "very-large" then .xlarge
  else if s == "large" || s == "big" then .large
  else .small

def SizePreset.name : SizePreset → String
  | .small => "small"
  | .large => "large"
  | .xlarge => "xlarge"

def mlpDims : SizePreset → Nat × Nat × Nat × Nat
  | .small => (64, 512, 1024, 256)
  | .large => (256, 2048, 4096, 2048)
  | .xlarge => (256, 2048, 4096, 2048)

def cnnInC : SizePreset → Nat
  | .small => 3
  | .large => 3
  | .xlarge => 3

def cnnOutC : SizePreset → Nat
  | .small => 32
  | .large => 128
  | .xlarge => 512

def cnnH : SizePreset → Nat
  | .small => 64
  | .large => 512
  | .xlarge => 224

def cnnW : SizePreset → Nat
  | .small => 64
  | .large => 512
  | .xlarge => 224

def cnnK : SizePreset → Nat
  | .small => 3
  | .large => 3
  | .xlarge => 3

def cnnPadding : SizePreset → Nat
  | .small => 1
  | .large => 1
  | .xlarge => 1

def vitDims : SizePreset → Nat × Nat
  | .small => (64, 256)
  | .large => (512, 1024)
  | .xlarge => (512, 1024)

def ffnDim (d : Nat) : Nat :=
  4 * d

def gpt2Tokens : SizePreset → Nat
  | .small => 128
  | .large => 512
  | .xlarge => 512

def gpt2D : SizePreset → Nat
  | .small => 768
  | .large => 1024
  | .xlarge => 1024

def gpt2Hidden : SizePreset → Nat
  | .small => 3072
  | .large => 4096
  | .xlarge => 4096

def mlpHiddenLayers : SizePreset → Nat
  | .small => 1
  | .large => 1
  | .xlarge => 4

def cnnLayers : SizePreset → Nat
  | .small => 1
  | .large => 1
  | .xlarge => 12

def mlpWeightScale (fanIn : Nat) (layer : Nat) : Float :=
  0.25 / Float.sqrt (Float.ofNat fanIn) / Float.ofNat (layer + 1)

def transformerWeightScale (d : Nat) (layer : Nat) : Float :=
  0.08 / Float.sqrt (Float.ofNat d) / Float.ofNat (layer + 1)

def gptWeightScale (d : Nat) (layer : Nat) : Float :=
  0.04 / Float.sqrt (Float.ofNat d) / Float.ofNat (layer + 1)

def transformerLayers : SizePreset → Nat
  | .small => 1
  | .large => 1
  | .xlarge => 4

def workloadName (base : String) (preset : SizePreset) : String :=
  match preset with
  | .xlarge => base ++ " actual"
  | _ => base

structure TransformerLayerRefs (d hidden : Nat) where
  wq : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wk : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wv : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wo : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  w1 : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim hidden .scalar))
  w2 : Runtime.Autograd.Torch.TensorRef Float (.dim hidden (.dim d .scalar))

structure GptLayerRefs (d hidden : Nat) where
  gamma : Runtime.Autograd.Torch.TensorRef Float (.dim d .scalar)
  beta : Runtime.Autograd.Torch.TensorRef Float (.dim d .scalar)
  wq : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wk : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wv : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  wo : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim d .scalar))
  w1 : Runtime.Autograd.Torch.TensorRef Float (.dim d (.dim hidden .scalar))
  w2 : Runtime.Autograd.Torch.TensorRef Float (.dim hidden (.dim d .scalar))

structure ConvLayerRefs (c k : Nat) where
  weight : Runtime.Autograd.Torch.TensorRef Float (.dim c (.dim c (.dim k (.dim k .scalar))))
  bias : Runtime.Autograd.Torch.TensorRef Float (.dim c .scalar)

def atenDevice : NN.Runtime.PyTorch.ATen.Device :=
  if NN.Runtime.PyTorch.ATen.cudaAvailable then .cuda else .cpu

def atenOptions : Runtime.Autograd.Torch.Options :=
  { useGpu := true, noGrad := true, nativeKernels := .aten }

def customCudaOptions : Runtime.Autograd.Torch.Options :=
  { useGpu := true, noGrad := true, nativeKernels := .customCuda }

def assertAtenDispatcher : IO Unit := do
  unless Runtime.Autograd.Torch.Internal.ATenBridge.enabled (α := Float) atenOptions do
    throw <| IO.userError
      "torchlean_backend_bench: ATen dispatcher is unavailable; rebuild with -K libtorch=true and CUDA"

def specTensor (s : Spec.Shape) (scale : Float := 0.01) : Spec.Tensor Float s :=
  Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := s)
    (deterministicArray (Spec.Shape.size s) scale)

def atenTensor2 (rows cols : Nat) (scale : Float := 0.01) : NN.Runtime.PyTorch.ATen.Tensor :=
  NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (deterministicArray (rows * cols) scale) (u32 rows) (u32 cols) atenDevice

def atenTensor4 (n c h w : Nat) (scale : Float := 0.01) : NN.Runtime.PyTorch.ATen.Tensor :=
  NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray4d (deterministicArray (n * c * h * w) scale)
    (u32 n) (u32 c) (u32 h) (u32 w) atenDevice

def cudaBuffer (n : Nat) (scale : Float := 0.01) : IO Runtime.Autograd.Cuda.Buffer :=
  Runtime.Autograd.Cuda.Buffer.ofFloatArrayIO (deterministicArray n scale)

def cudaLayerNorm (x gamma beta : Runtime.Autograd.Cuda.Buffer) (rows cols : Nat) :
    Runtime.Autograd.Cuda.Buffer :=
  let rows32 := u32 rows
  let cols32 := u32 cols
  let sum1 := Runtime.Autograd.Cuda.Buffer.reduceSumAxis1 x rows32 cols32
  let mean := Runtime.Autograd.Cuda.Buffer.scale sum1 (1.0 / Float.ofNat cols)
  let meanB := Runtime.Autograd.Cuda.Buffer.broadcastVecToCols mean rows32 cols32
  let centered := Runtime.Autograd.Cuda.Buffer.sub x meanB
  let centered2 := Runtime.Autograd.Cuda.Buffer.mul centered centered
  let varSum := Runtime.Autograd.Cuda.Buffer.reduceSumAxis1 centered2 rows32 cols32
  let var := Runtime.Autograd.Cuda.Buffer.scale varSum (1.0 / Float.ofNat cols)
  let epsVec := Runtime.Autograd.Cuda.Buffer.full rows32 1e-5
  let varEps := Runtime.Autograd.Cuda.Buffer.add var epsVec
  let std := Runtime.Autograd.Cuda.Buffer.sqrt varEps
  let stdB := Runtime.Autograd.Cuda.Buffer.broadcastVecToCols std rows32 cols32
  let xHat := Runtime.Autograd.Cuda.Buffer.div centered stdB
  let gammaB := Runtime.Autograd.Cuda.Buffer.broadcastVecToRows gamma rows32 cols32
  let betaB := Runtime.Autograd.Cuda.Buffer.broadcastVecToRows beta rows32 cols32
  Runtime.Autograd.Cuda.Buffer.add (Runtime.Autograd.Cuda.Buffer.mul xHat gammaB) betaB

def atenAttention (x wq wk wv wo : NN.Runtime.PyTorch.ATen.Tensor) (d : Nat) : NN.Runtime.PyTorch.ATen.Tensor :=
  let q := NN.Runtime.PyTorch.ATen.Tensor.matmul x wq
  let k := NN.Runtime.PyTorch.ATen.Tensor.matmul x wk
  let v := NN.Runtime.PyTorch.ATen.Tensor.matmul x wv
  let scores := NN.Runtime.PyTorch.ATen.Tensor.scale (NN.Runtime.PyTorch.ATen.Tensor.matmul q (NN.Runtime.PyTorch.ATen.Tensor.transpose2d k))
    (1.0 / Float.sqrt (Float.ofNat d))
  let probs := NN.Runtime.PyTorch.ATen.Tensor.softmaxLastDim scores
  NN.Runtime.PyTorch.ATen.Tensor.matmul (NN.Runtime.PyTorch.ATen.Tensor.matmul probs v) wo

def benchAtenMlp (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  assertAtenDispatcher
  let (batch, inDim, hidden, outDim) := mlpDims preset
  let hiddenLayers := mlpHiddenLayers preset
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) atenOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim batch (.dim inDim .scalar))
    (specTensor (.dim batch (.dim inDim .scalar)))
  let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim inDim (.dim hidden .scalar))
    (specTensor (.dim inDim (.dim hidden .scalar)) (mlpWeightScale inDim 0))
  let mut midWs : Array (Runtime.Autograd.Torch.TensorRef Float (.dim hidden (.dim hidden .scalar))) := #[]
  for layer in [1:hiddenLayers] do
    let w ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim hidden .scalar))
      (specTensor (.dim hidden (.dim hidden .scalar)) (mlpWeightScale hidden layer))
    midWs := midWs.push w
  let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim hidden (.dim outDim .scalar))
    (specTensor (.dim hidden (.dim outDim .scalar)) (mlpWeightScale hidden (hiddenLayers + 1)))
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let xi ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim batch (.dim inDim .scalar)) x (iterScale i)
    let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
      (α := Float) sess (m := batch) (n := inDim) (p := hidden) xi w1
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.relu
      (α := Float) sess (sh := .dim batch (.dim hidden .scalar)) h0
    for wMid in midWs do
      let hLin ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := batch) (n := hidden) (p := hidden) h wMid
      h ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim batch (.dim hidden .scalar)) hLin
    let y ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
      (α := Float) sess (m := batch) (n := hidden) (p := outDim) h w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim batch (.dim outDim .scalar)) y
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum MLP TorchLean+ATen = {checksum}"
  pure ⟨workloadName "MLP" preset, "TorchLean+ATen", mean, iters,
    if NN.Runtime.PyTorch.ATen.cudaAvailable then "cuda" else "cpu"⟩

def benchCudaMlp (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  let (batch, inDim, hidden, outDim) := mlpDims preset
  let hiddenLayers := mlpHiddenLayers preset
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) customCudaOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim batch (.dim inDim .scalar))
    (specTensor (.dim batch (.dim inDim .scalar)))
  let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim inDim (.dim hidden .scalar))
    (specTensor (.dim inDim (.dim hidden .scalar)) (mlpWeightScale inDim 0))
  let mut midWs : Array (Runtime.Autograd.Torch.TensorRef Float (.dim hidden (.dim hidden .scalar))) := #[]
  for layer in [1:hiddenLayers] do
    let w ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim hidden .scalar))
      (specTensor (.dim hidden (.dim hidden .scalar)) (mlpWeightScale hidden layer))
    midWs := midWs.push w
  let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim hidden (.dim outDim .scalar))
    (specTensor (.dim hidden (.dim outDim .scalar)) (mlpWeightScale hidden (hiddenLayers + 1)))
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let xi ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim batch (.dim inDim .scalar)) x (iterScale i)
    let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
      (α := Float) sess (m := batch) (n := inDim) (p := hidden) xi w1
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.relu
      (α := Float) sess (sh := .dim batch (.dim hidden .scalar)) h0
    for wMid in midWs do
      let hLin ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := batch) (n := hidden) (p := hidden) h wMid
      h ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim batch (.dim hidden .scalar)) hLin
    let y ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
      (α := Float) sess (m := batch) (n := hidden) (p := outDim) h w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim batch (.dim outDim .scalar)) y
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum MLP TorchLean+custom CUDA = {checksum}"
  pure ⟨workloadName "MLP" preset, "TorchLean+custom CUDA", mean, iters, "cuda"⟩

def benchAtenCnn (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  assertAtenDispatcher
  let inC := cnnInC preset
  let outC := cnnOutC preset
  let h := cnnH preset
  let w := cnnW preset
  let k := cnnK preset
  let padding := cnnPadding preset
  let layers := cnnLayers preset
  have hInC : inC ≠ 0 := by cases preset <;> decide
  have hKH : k ≠ 0 := by cases preset <;> decide
  have hKW : k ≠ 0 := by cases preset <;> decide
  let outH := (h + 2 * padding - k) / 1 + 1
  let outW := (w + 2 * padding - k) / 1 + 1
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) atenOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim inC (.dim h (.dim w .scalar)))
    (specTensor (.dim inC (.dim h (.dim w .scalar))))
  let weight ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim outC (.dim inC (.dim k (.dim k .scalar))))
    (specTensor (.dim outC (.dim inC (.dim k (.dim k .scalar)))))
  let bias ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim outC .scalar)
    (specTensor (.dim outC .scalar))
  let mut convLayers : Array (ConvLayerRefs outC k) := #[]
  for layer in [1:layers] do
    let scale := transformerWeightScale outC layer
    let wMid ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim outC (.dim outC (.dim k (.dim k .scalar))))
      (specTensor (.dim outC (.dim outC (.dim k (.dim k .scalar)))) scale)
    let bMid ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim outC .scalar)
      (specTensor (.dim outC .scalar) scale)
    convLayers := convLayers.push { weight := wMid, bias := bMid }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let xi ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim inC (.dim h (.dim w .scalar))) x (iterScale i)
    let y0 ← Runtime.Autograd.Torch.Internal.EagerSession.conv2d
      (α := Float) sess (inC := inC) (outC := outC) (kH := k) (kW := k)
      (stride := 1) (padding := padding) (inH := h) (inW := w)
      (h1 := hInC) (h2 := hKH) (h3 := hKW)
      weight bias xi
    let mut y ← Runtime.Autograd.Torch.Internal.EagerSession.relu
      (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) y0
    for layer in convLayers do
      let z ← Runtime.Autograd.Torch.Internal.EagerSession.conv2d
        (α := Float) sess (inC := outC) (outC := outC) (kH := k) (kW := k)
        (stride := 1) (padding := padding) (inH := outH) (inW := outW)
        (h1 := by cases preset <;> decide) (h2 := hKH) (h3 := hKW)
        layer.weight layer.bias y
      let zSame : Runtime.Autograd.Torch.TensorRef Float (.dim outC (.dim outH (.dim outW .scalar))) :=
        castRef z
      y ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) zSame
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) y
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum CNN TorchLean+ATen = {checksum}"
  pure ⟨workloadName "CNN" preset, "TorchLean+ATen", mean, iters,
    if NN.Runtime.PyTorch.ATen.cudaAvailable then "cuda" else "cpu"⟩

def benchCudaCnn (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  let inC := cnnInC preset
  let outC := cnnOutC preset
  let h := cnnH preset
  let w := cnnW preset
  let k := cnnK preset
  let padding := cnnPadding preset
  let layers := cnnLayers preset
  have hInC : inC ≠ 0 := by cases preset <;> decide
  have hKH : k ≠ 0 := by cases preset <;> decide
  have hKW : k ≠ 0 := by cases preset <;> decide
  let outH := (h + 2 * padding - k) / 1 + 1
  let outW := (w + 2 * padding - k) / 1 + 1
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) customCudaOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim inC (.dim h (.dim w .scalar)))
    (specTensor (.dim inC (.dim h (.dim w .scalar))))
  let weight ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim outC (.dim inC (.dim k (.dim k .scalar))))
    (specTensor (.dim outC (.dim inC (.dim k (.dim k .scalar)))))
  let bias ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim outC .scalar)
    (specTensor (.dim outC .scalar))
  let mut convLayers : Array (ConvLayerRefs outC k) := #[]
  for layer in [1:layers] do
    let scale := transformerWeightScale outC layer
    let wMid ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim outC (.dim outC (.dim k (.dim k .scalar))))
      (specTensor (.dim outC (.dim outC (.dim k (.dim k .scalar)))) scale)
    let bMid ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim outC .scalar)
      (specTensor (.dim outC .scalar) scale)
    convLayers := convLayers.push { weight := wMid, bias := bMid }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let xi ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim inC (.dim h (.dim w .scalar))) x (iterScale i)
    let y0 ← Runtime.Autograd.Torch.Internal.EagerSession.conv2d
      (α := Float) sess (inC := inC) (outC := outC) (kH := k) (kW := k)
      (stride := 1) (padding := padding) (inH := h) (inW := w)
      (h1 := hInC) (h2 := hKH) (h3 := hKW)
      weight bias xi
    let mut y ← Runtime.Autograd.Torch.Internal.EagerSession.relu
      (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) y0
    for layer in convLayers do
      let z ← Runtime.Autograd.Torch.Internal.EagerSession.conv2d
        (α := Float) sess (inC := outC) (outC := outC) (kH := k) (kW := k)
        (stride := 1) (padding := padding) (inH := outH) (inW := outW)
        (h1 := by cases preset <;> decide) (h2 := hKH) (h3 := hKW)
        layer.weight layer.bias y
      let zSame : Runtime.Autograd.Torch.TensorRef Float (.dim outC (.dim outH (.dim outW .scalar))) :=
        castRef z
      y ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) zSame
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim outC (.dim outH (.dim outW .scalar))) y
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum CNN TorchLean+custom CUDA = {checksum}"
  pure ⟨workloadName "CNN" preset, "TorchLean+custom CUDA", mean, iters, "cuda"⟩

def benchAtenVit (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  assertAtenDispatcher
  let (tokens, d) := vitDims preset
  let hidden := ffnDim d
  let layers := transformerLayers preset
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) atenOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim tokens (.dim d .scalar))
    (specTensor (.dim tokens (.dim d .scalar)))
  let mut layerRefs : Array (TransformerLayerRefs d hidden) := #[]
  for layer in [0:layers] do
    let scale := transformerWeightScale d layer
    let wq ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wk ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wv ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wo ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim hidden .scalar)) (specTensor (.dim d (.dim hidden .scalar)) scale)
    let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim d .scalar)) (specTensor (.dim hidden (.dim d .scalar)) scale)
    layerRefs := layerRefs.push { wq := wq, wk := wk, wv := wv, wo := wo, w1 := w1, w2 := w2 }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) x (iterScale i)
    for layer in layerRefs do
      let q ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wq
      let kMat ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wk
      let v ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wv
      let kt ← Runtime.Autograd.Torch.Internal.EagerSession.transpose2d
        (α := Float) sess (m := tokens) (n := d) kMat
      let scores0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := tokens) q kt
      let scores ← Runtime.Autograd.Torch.Internal.EagerSession.scale
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores0
        (1.0 / Float.sqrt (Float.ofNat d))
      let probs ← Runtime.Autograd.Torch.Internal.EagerSession.softmax
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores
      let ctx ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := tokens) (p := d) probs v
      let attn ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) ctx layer.wo
      let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := hidden) attn layer.w1
      let h1 ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim tokens (.dim hidden .scalar)) h0
      h ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := hidden) (p := d) h1 layer.w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) h
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum ViT block TorchLean+ATen = {checksum}"
  pure ⟨workloadName "ViT" preset, "TorchLean+ATen", mean, iters,
    if NN.Runtime.PyTorch.ATen.cudaAvailable then "cuda" else "cpu"⟩

def benchCudaVit (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  let (tokens, d) := vitDims preset
  let hidden := ffnDim d
  let layers := transformerLayers preset
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) customCudaOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim tokens (.dim d .scalar))
    (specTensor (.dim tokens (.dim d .scalar)))
  let mut layerRefs : Array (TransformerLayerRefs d hidden) := #[]
  for layer in [0:layers] do
    let scale := transformerWeightScale d layer
    let wq ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wk ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wv ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wo ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim hidden .scalar)) (specTensor (.dim d (.dim hidden .scalar)) scale)
    let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim d .scalar)) (specTensor (.dim hidden (.dim d .scalar)) scale)
    layerRefs := layerRefs.push { wq := wq, wk := wk, wv := wv, wo := wo, w1 := w1, w2 := w2 }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) x (iterScale i)
    for layer in layerRefs do
      let q ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wq
      let kMat ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wk
      let v ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) h layer.wv
      let kt ← Runtime.Autograd.Torch.Internal.EagerSession.transpose2d
        (α := Float) sess (m := tokens) (n := d) kMat
      let scores0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := tokens) q kt
      let scores ← Runtime.Autograd.Torch.Internal.EagerSession.scale
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores0
        (1.0 / Float.sqrt (Float.ofNat d))
      let probs ← Runtime.Autograd.Torch.Internal.EagerSession.softmax
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores
      let ctx ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := tokens) (p := d) probs v
      let attn ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) ctx layer.wo
      let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := hidden) attn layer.w1
      let h1 ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim tokens (.dim hidden .scalar)) h0
      h ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := hidden) (p := d) h1 layer.w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) h
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum ViT block TorchLean+custom CUDA = {checksum}"
  pure ⟨workloadName "ViT" preset, "TorchLean+custom CUDA", mean, iters, "cuda"⟩

def benchAtenGpt2 (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  assertAtenDispatcher
  let tokens := gpt2Tokens preset
  let d := gpt2D preset
  let hidden := gpt2Hidden preset
  let layers := transformerLayers preset
  have hTokens : tokens > 0 := by cases preset <;> decide
  have hD : d > 0 := by cases preset <;> decide
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) atenOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim tokens (.dim d .scalar))
    (specTensor (.dim tokens (.dim d .scalar)) (gptWeightScale d 0))
  let mut layerRefs : Array (GptLayerRefs d hidden) := #[]
  for layer in [0:layers] do
    let scale := gptWeightScale d layer
    let gamma ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d .scalar) (specTensor (.dim d .scalar) 0.001)
    let beta ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d .scalar) (specTensor (.dim d .scalar) 0.001)
    let wq ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wk ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wv ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wo ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim hidden .scalar))
      (specTensor (.dim d (.dim hidden .scalar)) scale)
    let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim d .scalar))
      (specTensor (.dim hidden (.dim d .scalar)) scale)
    layerRefs := layerRefs.push
      { gamma := gamma, beta := beta, wq := wq, wk := wk, wv := wv, wo := wo, w1 := w1, w2 := w2 }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) x (iterScale i)
    for layer in layerRefs do
      let z ← Runtime.Autograd.Torch.Internal.EagerSession.layerNorm
        (α := Float) sess (seqLen := tokens) (embedDim := d)
        (h_seq_pos := hTokens) (h_embed_pos := hD) h layer.gamma layer.beta
      let q ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wq
      let kMat ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wk
      let v ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wv
      let kt ← Runtime.Autograd.Torch.Internal.EagerSession.transpose2d
        (α := Float) sess (m := tokens) (n := d) kMat
      let scores0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := tokens) q kt
      let scores ← Runtime.Autograd.Torch.Internal.EagerSession.scale
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores0
        (1.0 / Float.sqrt (Float.ofNat d))
      let probs ← Runtime.Autograd.Torch.Internal.EagerSession.softmax
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores
      let ctx ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := tokens) (p := d) probs v
      let a ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) ctx layer.wo
      let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := hidden) a layer.w1
      let h1 ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim tokens (.dim hidden .scalar)) h0
      h ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := hidden) (p := d) h1 layer.w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) h
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum GPT2 block TorchLean+ATen = {checksum}"
  pure ⟨workloadName "GPT2" preset, "TorchLean+ATen", mean, iters,
    if NN.Runtime.PyTorch.ATen.cudaAvailable then "cuda" else "cpu"⟩

def benchCudaGpt2 (preset : SizePreset) (iters : Nat) : IO BenchRow := do
  let tokens := gpt2Tokens preset
  let d := gpt2D preset
  let hidden := gpt2Hidden preset
  let layers := transformerLayers preset
  have hTokens : tokens > 0 := by cases preset <;> decide
  have hD : d > 0 := by cases preset <;> decide
  let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) customCudaOptions
  let x ← Runtime.Autograd.Torch.Internal.EagerSession.input
    (α := Float) sess (sh := .dim tokens (.dim d .scalar))
    (specTensor (.dim tokens (.dim d .scalar)) (gptWeightScale d 0))
  let mut layerRefs : Array (GptLayerRefs d hidden) := #[]
  for layer in [0:layers] do
    let scale := gptWeightScale d layer
    let gamma ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d .scalar) (specTensor (.dim d .scalar) 0.001)
    let beta ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d .scalar) (specTensor (.dim d .scalar) 0.001)
    let wq ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wk ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wv ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let wo ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim d .scalar)) (specTensor (.dim d (.dim d .scalar)) scale)
    let w1 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim d (.dim hidden .scalar))
      (specTensor (.dim d (.dim hidden .scalar)) scale)
    let w2 ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := .dim hidden (.dim d .scalar))
      (specTensor (.dim hidden (.dim d .scalar)) scale)
    layerRefs := layerRefs.push
      { gamma := gamma, beta := beta, wq := wq, wk := wk, wv := wv, wo := wo, w1 := w1, w2 := w2 }
  let (mean, checksum) ← timeMeanMs iters fun i => do
    let mut h ← Runtime.Autograd.Torch.Internal.EagerSession.scale
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) x (iterScale i)
    for layer in layerRefs do
      let z ← Runtime.Autograd.Torch.Internal.EagerSession.layerNorm
        (α := Float) sess (seqLen := tokens) (embedDim := d)
        (h_seq_pos := hTokens) (h_embed_pos := hD) h layer.gamma layer.beta
      let q ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wq
      let kMat ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wk
      let v ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) z layer.wv
      let kt ← Runtime.Autograd.Torch.Internal.EagerSession.transpose2d
        (α := Float) sess (m := tokens) (n := d) kMat
      let scores0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := tokens) q kt
      let scores ← Runtime.Autograd.Torch.Internal.EagerSession.scale
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores0
        (1.0 / Float.sqrt (Float.ofNat d))
      let probs ← Runtime.Autograd.Torch.Internal.EagerSession.softmax
        (α := Float) sess (sh := .dim tokens (.dim tokens .scalar)) scores
      let ctx ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := tokens) (p := d) probs v
      let a ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := d) ctx layer.wo
      let h0 ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := d) (p := hidden) a layer.w1
      let h1 ← Runtime.Autograd.Torch.Internal.EagerSession.relu
        (α := Float) sess (sh := .dim tokens (.dim hidden .scalar)) h0
      h ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
        (α := Float) sess (m := tokens) (n := hidden) (p := d) h1 layer.w2
    let total ← Runtime.Autograd.Torch.Internal.EagerSession.sum
      (α := Float) sess (sh := .dim tokens (.dim d .scalar)) h
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := Spec.Shape.scalar) total
    pure (scalarValue out)
  IO.println s!"checksum GPT2 block TorchLean+custom CUDA = {checksum}"
  pure ⟨workloadName "GPT2" preset, "TorchLean+custom CUDA", mean, iters, "cuda"⟩

def argValue (name : String) (fallback : String) : List String → String
  | [] => fallback
  | a :: b :: rest => if a == name then b else argValue name fallback (b :: rest)
  | _ :: rest => argValue name fallback rest

def natArg (name : String) (fallback : Nat) (args : List String) : Nat :=
  match (argValue name (toString fallback) args).toNat? with
  | some n => n
  | none => fallback

def writeCsv (path : System.FilePath) (rows : Array BenchRow) : IO Unit := do
  let lines := #[BenchRow.header] ++ rows.map BenchRow.csv
  match path.parent with
  | some parent => IO.FS.createDirAll parent
  | none => pure ()
  IO.FS.writeFile path (String.intercalate "\n" lines.toList ++ "\n")

def runAll (preset : SizePreset) (iters : Nat) : IO (Array BenchRow) := do
  let rows ← #[
    benchAtenMlp preset iters,
    benchCudaMlp preset iters,
    benchAtenCnn preset iters,
    benchCudaCnn preset iters,
    benchAtenVit preset iters,
    benchCudaVit preset iters,
    benchAtenGpt2 preset iters,
    benchCudaGpt2 preset iters
  ].mapM id
  pure rows

def runBackend (backend workload : String) (preset : SizePreset) (iters : Nat) :
    IO (Array BenchRow) := do
  match backend.toLower, workload.toLower with
  | "aten", "mlp" => return #[← benchAtenMlp preset iters]
  | "aten", "cnn" => return #[← benchAtenCnn preset iters]
  | "aten", "vit" => return #[← benchAtenVit preset iters]
  | "aten", "gpt" | "aten", "gpt2" => return #[← benchAtenGpt2 preset iters]
  | "custom", "mlp" | "customcuda", "mlp" => return #[← benchCudaMlp preset iters]
  | "custom", "cnn" | "customcuda", "cnn" => return #[← benchCudaCnn preset iters]
  | "custom", "vit" | "customcuda", "vit" => return #[← benchCudaVit preset iters]
  | "custom", "gpt" | "custom", "gpt2"
  | "customcuda", "gpt" | "customcuda", "gpt2" => return #[← benchCudaGpt2 preset iters]
  | _, "mlp" =>
      let a ← benchAtenMlp preset iters
      let c ← benchCudaMlp preset iters
      pure #[a, c]
  | _, "cnn" =>
      let a ← benchAtenCnn preset iters
      let c ← benchCudaCnn preset iters
      pure #[a, c]
  | _, "vit" =>
      let a ← benchAtenVit preset iters
      let c ← benchCudaVit preset iters
      pure #[a, c]
  | _, "gpt" | _, "gpt2" =>
      let a ← benchAtenGpt2 preset iters
      let c ← benchCudaGpt2 preset iters
      pure #[a, c]
  | "aten", _ =>
      let rows ← #[benchAtenMlp preset iters, benchAtenCnn preset iters,
        benchAtenVit preset iters, benchAtenGpt2 preset iters].mapM id
      pure rows
  | "custom", _ | "customcuda", _ =>
      let rows ← #[benchCudaMlp preset iters, benchCudaCnn preset iters,
        benchCudaVit preset iters, benchCudaGpt2 preset iters].mapM id
      pure rows
  | _, _ => runAll preset iters

def main (args : List String) : IO UInt32 := do
  let iters := natArg "--iters" 20 args
  let preset := SizePreset.parse (argValue "--preset" "small" args)
  let workload := argValue "--workload" "all" args
  let backend := argValue "--backend" "all" args
  let out := System.FilePath.mk (argValue "--out" "build/backend_bench/torchlean_backends.csv" args)
  IO.println s!"preset={preset.name}, workload={workload}, backend={backend}"
  let rows ← runBackend backend workload preset iters
  writeCsv out rows
  IO.println s!"wrote {out}"
  for row in rows do
    IO.println s!"{row.workload} | {row.backend} | {row.meanMs} ms"
  pure 0

end NN.Benchmarks.BackendBench

def main (args : List String) : IO UInt32 :=
  NN.Benchmarks.BackendBench.main args
