/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import NN.Runtime.PyTorch.ATen
public import NN.Runtime.Autograd.Torch.Core
public import NN.Runtime.Autograd.TorchLean.NN
public import NN.Tests.Runtime.Floats.Utils

/-!
# PyTorch ATen bridge check

Tiny runtime check for the optional libtorch boundary. Default builds exercise the matching C
fallback; builds with `-K libtorch=true` exercise PyTorch ATen through the same Lean declarations.
-/

@[expose] public section

namespace Tests
namespace Floats
namespace PyTorchATen

def toArray (xs : FloatArray) : Array Float := Id.run do
  let mut out := #[]
  for i in [0:xs.size] do
    out := out.push (xs.get! i)
  pure out

def assertTensorApprox (name : String) {s : Spec.Shape}
    (x y : Spec.Tensor Float s) : IO Unit :=
  Utils.assertArrayApprox name
    (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := s) x))
    (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := s) y))

def run : IO Unit := do
  -- First check the raw extern surface. In normal builds this is the C fallback; in libtorch builds
  -- it is the real ATen implementation behind the same Lean declarations.
  let relu :=
    NN.Runtime.PyTorch.ATen.reluFloatArray (FloatArray.mk #[-2.0, 0.0, 3.5, -0.5])
  Utils.assertArrayApprox "PyTorch ATen relu" (toArray relu) #[0.0, 0.0, 3.5, 0.0]

  let a := FloatArray.mk #[1.0, 2.0, 3.0, 4.0]
  let b := FloatArray.mk #[10.0, 20.0, 30.0, 40.0]
  let c := NN.Runtime.PyTorch.ATen.dgemmFloatArray a b 2 2 2
  Utils.assertArrayApprox "PyTorch ATen dgemm" (toArray c) #[70.0, 100.0, 150.0, 220.0]

  let xt :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[-1.0, 2.0, 3.0, -4.0])
      2 2 .cpu
  let yt := NN.Runtime.PyTorch.ATen.Tensor.relu xt
  Utils.assertArrayApprox "PyTorch ATen tensor relu"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray yt)) #[0.0, 2.0, 3.0, 0.0]

  let lhs :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
      2 2 .cpu
  let rhs :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[10.0, 20.0, 30.0, 40.0])
      2 2 .cpu
  let prod := NN.Runtime.PyTorch.ATen.Tensor.matmul lhs rhs
  Utils.assertArrayApprox "PyTorch ATen tensor matmul"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray prod)) #[70.0, 100.0, 150.0, 220.0]

  let elemA :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[1.0, 4.0, 9.0, 16.0])
      2 2 .cpu
  let elemB :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[0.5, 5.0, 10.0, 2.0])
      2 2 .cpu
  Utils.assertArrayApprox "PyTorch ATen tensor sub"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.sub elemA elemB)))
    #[0.5, -1.0, -1.0, 14.0]
  Utils.assertArrayApprox "PyTorch ATen tensor maximum"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.maximum elemA elemB)))
    #[1.0, 5.0, 10.0, 16.0]
  Utils.assertArrayApprox "PyTorch ATen tensor sqrt"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.sqrt elemA)))
    #[1.0, 2.0, 3.0, 4.0]
  Utils.assertArrayApprox "PyTorch ATen tensor clamp"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.clamp elemA 2.0 10.0)))
    #[2.0, 4.0, 9.0, 10.0]

  let normInput :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArrayND
      (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
      3 1 2 2 1 .cpu
  let normGamma :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArrayND (FloatArray.mk #[1.0]) 1 1 1 1 1 .cpu
  let normBeta :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArrayND (FloatArray.mk #[0.0]) 1 1 1 1 1 .cpu
  Utils.assertArrayApprox "PyTorch ATen tensor batchnormChannelFirst"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.batchnormChannelFirst normInput normGamma normBeta 1e-6)))
    #[-1.341640, -0.447213, 0.447213, 1.341640] 1e-4

  let poolInput :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArrayND
      (FloatArray.mk #[1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        9.0, 10.0, 11.0, 12.0,
        13.0, 14.0, 15.0, 16.0])
      3 1 4 4 1 .cpu
  Utils.assertArrayApprox "PyTorch ATen tensor maxPool2d"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.maxPool2d poolInput 2 2 2 0)))
    #[6.0, 8.0, 14.0, 16.0]
  Utils.assertArrayApprox "PyTorch ATen tensor avgPool2d"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.avgPool2d poolInput 2 2 2 0)))
    #[3.5, 5.5, 11.5, 13.5]

  let logSoftInput :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[1.0, 2.0])
      1 2 .cpu
  Utils.assertArrayApprox "PyTorch ATen tensor logSoftmax"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.logSoftmaxLastDim logSoftInput)))
    #[-1.3132616, -0.3132616] 1e-4

  let red :=
    NN.Runtime.PyTorch.ATen.Tensor.fromFloatArray (FloatArray.mk #[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
      2 3 .cpu
  Utils.assertArrayApprox "PyTorch ATen tensor sum axis 0"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.sumAxis red 0)))
    #[5.0, 7.0, 9.0]
  Utils.assertArrayApprox "PyTorch ATen tensor mean axis 1"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray
      (NN.Runtime.PyTorch.ATen.Tensor.meanAxis red 1)))
    #[2.0, 5.0]

  let sum := NN.Runtime.PyTorch.ATen.Tensor.sumAll prod
  Utils.assertArrayApprox "PyTorch ATen tensor sum"
    (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray sum)) #[540.0]

  if NN.Runtime.PyTorch.ATen.cudaAvailable then
    let cudaProd := NN.Runtime.PyTorch.ATen.Tensor.toDevice prod .cuda
    let back := NN.Runtime.PyTorch.ATen.Tensor.toDevice cudaProd .cpu
    Utils.assertArrayApprox "PyTorch ATen tensor cuda roundtrip"
      (toArray (NN.Runtime.PyTorch.ATen.Tensor.toFloatArray back)) #[70.0, 100.0, 150.0, 220.0]

  if NN.Runtime.PyTorch.ATen.cudaAvailable then
    -- Now check the higher-level eager path. These ops should route through the ATen side table
    -- only in CUDA no-grad mode; training still uses TorchLean's autograd tape.
    let sh : Spec.Shape := .dim 2 (.dim 2 .scalar)
    let opts : Runtime.Autograd.Torch.Options :=
      { useGpu := true, noGrad := true, nativeKernels := .aten }
    unless Runtime.Autograd.Torch.Internal.ATenBridge.enabled (α := Float) opts do
      throw <| IO.userError "PyTorch ATen eager dispatch did not activate under libtorch CUDA"
    let sess ← Runtime.Autograd.Torch.Internal.EagerSession.new (α := Float) opts
    let lhsT : Spec.Tensor Float sh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := sh)
        (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
    let rhsT : Spec.Tensor Float sh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := sh)
        (FloatArray.mk #[10.0, 20.0, 30.0, 40.0])
    let lhsRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := sh) lhsT
    let rhsRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := sh) rhsT
    let prodRef ← Runtime.Autograd.Torch.Internal.EagerSession.matmul
      (α := Float) sess (m := 2) (n := 2) (p := 2) lhsRef rhsRef
    let reluRef ← Runtime.Autograd.Torch.Internal.EagerSession.relu
      (α := Float) sess (sh := sh) prodRef
    let out ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := sh) reluRef
    Utils.assertArrayApprox "PyTorch ATen eager no-grad dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := sh) out))
      #[70.0, 100.0, 150.0, 220.0]

    let xElem : Spec.Tensor Float sh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := sh)
        (FloatArray.mk #[1.0, 4.0, 9.0, 16.0])
    let yElem : Spec.Tensor Float sh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := sh)
        (FloatArray.mk #[0.5, 5.0, 10.0, 2.0])
    let xRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := sh) xElem
    let yRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := sh) yElem
    let subRef ← Runtime.Autograd.Torch.Internal.EagerSession.sub
      (α := Float) sess (sh := sh) xRef yRef
    let absRef ← Runtime.Autograd.Torch.Internal.EagerSession.abs
      (α := Float) sess (sh := sh) subRef
    let clampRef ← Runtime.Autograd.Torch.Internal.EagerSession.clamp
      (α := Float) sess (sh := sh) absRef 0.5 3.0
    let sqrtRef ← Runtime.Autograd.Torch.Internal.EagerSession.sqrt
      (α := Float) sess (sh := sh) xRef
    let expRef ← Runtime.Autograd.Torch.Internal.EagerSession.exp
      (α := Float) sess (sh := sh) clampRef
    let logRef ← Runtime.Autograd.Torch.Internal.EagerSession.log
      (α := Float) sess (sh := sh) expRef
    let sqrtOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := sh) sqrtRef
    let logOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := sh) logRef
    Utils.assertArrayApprox "PyTorch ATen eager sqrt dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := sh) sqrtOut))
      #[1.0, 2.0, 3.0, 4.0]
    Utils.assertArrayApprox "PyTorch ATen eager exp/log/clamp dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := sh) logOut))
      #[0.5, 1.0, 1.0, 3.0] 1e-4

    let normSh : Spec.Shape := .dim 1 (.dim 2 (.dim 2 .scalar))
    let normAffineSh : Spec.Shape := .dim 1 .scalar
    let normX : Spec.Tensor Float normSh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := normSh)
        (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
    let normG : Spec.Tensor Float normAffineSh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := normAffineSh) (FloatArray.mk #[1.0])
    let normB : Spec.Tensor Float normAffineSh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := normAffineSh) (FloatArray.mk #[0.0])
    let normXRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := normSh) normX
    let normGRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := normAffineSh) normG
    let normBRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := normAffineSh) normB
    let normRef ← Runtime.Autograd.Torch.Internal.EagerSession.batchnormChannelFirst
      (α := Float) sess (channels := 1) (height := 2) (width := 2)
      (h_c := by decide) (h_h := by decide) (h_w := by decide)
      normXRef normGRef normBRef
    let normOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := normSh) normRef
    Utils.assertArrayApprox "PyTorch ATen eager batchnormChannelFirst dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := normSh) normOut))
      #[-1.341640, -0.447213, 0.447213, 1.341640] 1e-4

    let poolSh : Spec.Shape := .dim 1 (.dim 4 (.dim 4 .scalar))
    let poolOutSh : Spec.Shape := .dim 1 (.dim 2 (.dim 2 .scalar))
    let poolX : Spec.Tensor Float poolSh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := poolSh)
        (FloatArray.mk #[1.0, 2.0, 3.0, 4.0,
          5.0, 6.0, 7.0, 8.0,
          9.0, 10.0, 11.0, 12.0,
          13.0, 14.0, 15.0, 16.0])
    let poolRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := poolSh) poolX
    let maxPoolRef ← Runtime.Autograd.Torch.Internal.EagerSession.maxPool2d
      (α := Float) sess (kH := 2) (kW := 2) (inH := 4) (inW := 4) (inC := 1)
      (stride := 2) (h1 := by decide) (h2 := by decide) poolRef
    let avgPoolRef ← Runtime.Autograd.Torch.Internal.EagerSession.avgPool2d
      (α := Float) sess (kH := 2) (kW := 2) (inH := 4) (inW := 4) (inC := 1)
      (stride := 2) (by decide) (by decide) poolRef
    let maxPoolOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := poolOutSh) maxPoolRef
    let avgPoolOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := poolOutSh) avgPoolRef
    Utils.assertArrayApprox "PyTorch ATen eager maxPool2d dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := poolOutSh) maxPoolOut))
      #[6.0, 8.0, 14.0, 16.0]
    Utils.assertArrayApprox "PyTorch ATen eager avgPool2d dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := poolOutSh) avgPoolOut))
      #[3.5, 5.5, 11.5, 13.5]

    let matSh : Spec.Shape := .dim 2 (.dim 2 .scalar)
    let redX : Spec.Tensor Float matSh :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := matSh)
        (FloatArray.mk #[1.0, 2.0, 3.0, 4.0])
    let redRef ← Runtime.Autograd.Torch.Internal.EagerSession.input
      (α := Float) sess (sh := matSh) redX
    let redSum ← Runtime.Autograd.Torch.Internal.EagerSession.reduceSum
      (α := Float) sess (sh := .dim 2 (.dim 2 .scalar)) 0 redRef
    let redMean ← Runtime.Autograd.Torch.Internal.EagerSession.reduceMean
      (α := Float) sess (sh := .dim 2 (.dim 2 .scalar)) 1 redRef
    let redSumOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := .dim 2 .scalar) redSum
    let redMeanOut ← Runtime.Autograd.Torch.Internal.EagerSession.getValue
      (α := Float) sess (sh := .dim 2 .scalar) redMean
    Utils.assertArrayApprox "PyTorch ATen eager reduceSum dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := .dim 2 .scalar) redSumOut))
      #[4.0, 6.0]
    Utils.assertArrayApprox "PyTorch ATen eager reduceMean dispatch"
      (toArray (Runtime.Autograd.Cuda.Convert.flattenFloat (s := .dim 2 .scalar) redMeanOut))
      #[1.5, 3.5]

  if NN.Runtime.PyTorch.ATen.cudaAvailable then
    let inputShape : Spec.Shape := .dim 2 (.dim 2 .scalar)
    let outputShape : Spec.Shape := .dim 2 (.dim 2 .scalar)
    let model :=
      Runtime.Autograd.TorchLean.NN.seq1
        (Runtime.Autograd.TorchLean.NN.linear2d 2 2 3 11 12) >>>
      Runtime.Autograd.TorchLean.NN.seq1
        (Runtime.Autograd.TorchLean.NN.relu (s := .dim 2 (.dim 3 .scalar))) >>>
      Runtime.Autograd.TorchLean.NN.seq1
        (Runtime.Autograd.TorchLean.NN.linear2d 2 3 2 13 14)
    let params ← Runtime.Autograd.Torch.ParamList.ofTList
      (Runtime.Autograd.TorchLean.NN.Seq.initParams model)
    let x : Spec.Tensor Float inputShape :=
      Runtime.Autograd.Cuda.Convert.unflattenFloatUnsafe (s := inputShape)
        (FloatArray.mk #[1.0, -2.0, 0.5, 3.0])
    let cpuOpts : Runtime.Autograd.Torch.Options :=
      { useGpu := false, nativeKernels := .customCuda }
    let atenOpts : Runtime.Autograd.Torch.Options :=
      { useGpu := true, nativeKernels := .aten }
    unless Runtime.Autograd.Torch.Internal.ATenBridge.enabled (α := Float)
        ({ atenOpts with noGrad := true } : Runtime.Autograd.Torch.Options) do
      throw <| IO.userError "PyTorch ATen Seq.eval1NoGrad dispatch did not activate"
    let cpuOut ← Runtime.Autograd.TorchLean.NN.Seq.eval1NoGrad
      (α := Float) cpuOpts model params x
    let atenOut ← Runtime.Autograd.TorchLean.NN.Seq.eval1NoGrad
      (α := Float) atenOpts model params x
    assertTensorApprox "PyTorch ATen Seq.eval1NoGrad model dispatch"
      (s := outputShape) cpuOut atenOut

  IO.println s!"  PyTorch ATen bridge: available={NN.Runtime.PyTorch.ATen.available}, cuda={NN.Runtime.PyTorch.ATen.cudaAvailable}"

end PyTorchATen
end Floats
end Tests
