/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import NN.API.Public.Facade.Trainer.Core

/-!
# TorchLean Trainer Runtime Options

Datasets, probes, runtime flag parsing, and per-training options for the public trainer facade.
-/

@[expose] public section

namespace TorchLean

namespace Trainer

/-- Runtime-polymorphic supervised dataset used by public trainer objects. -/
structure Dataset (σ τ : Shape) where
  /-- Materialize the dataset at the runtime-selected scalar type. -/
  build :
    {α : Type} →
    [Runtime.SemanticScalar α] →
    [Runtime.Scalar α] →
    IO (Training.Dataset (SupervisedSample α σ τ))

/-- A small input probe printed before and after training. -/
structure Probe (σ : Shape) where
  /-- Human-facing probe name. -/
  name : String
  /-- Human-facing input description. -/
  inputText : String := ""
  /-- Runtime-polymorphic input tensor. -/
  input : {α : Type} → [Runtime.TensorScalar α] → [Runtime.Scalar α] → Tensor.T α σ
  /-- Optional expected value shown beside the prediction. -/
  expected : Option String := none

namespace Probe

/-- Two-coordinate vector probe, useful for small tabular regression examples. -/
def vec2 (name : String) (x1 x2 : Float) (expected : Option String := none) :
    Probe (Shape.vec 2) :=
  { name := name
    inputText := s!"x=({x1},{x2})"
    input := fun {α} _ _ => NN.API.Samples.vec2 (α := α) NN.API.Runtime.ofFloat x1 x2
    expected := expected }

/-- Probe built from a concrete `Float` tensor. -/
def ofFloatTensor {σ : Shape} (name : String) (x : Tensor.T Float σ)
    (inputText : String := "") (expected : Option String := none) :
    Probe σ :=
  { name := name
    inputText := inputText
    input := fun {α} _ _ => NN.API.Common.castTensor (NN.API.Runtime.ofFloat (α := α)) x
    expected := expected }

end Probe

/-- Persistent runtime/training settings attached to a public trainer handle. -/
structure RunConfig extends RuntimeSettings where

namespace RunConfig

/-- Override the scalar dtype for this run configuration. -/
def withDType (run : RunConfig) (dtype : Runtime.DType) : RunConfig :=
  { run with dtype := dtype }

/-- Override the execution backend for this run configuration. -/
def withBackend (run : RunConfig) (backend : Runtime.Backend) : RunConfig :=
  { run with backend := backend }

/-- Override the execution device for this run configuration. -/
def withDevice (run : RunConfig) (device : Runtime.Device) : RunConfig :=
  { run with device := device }

/-- Enable or disable runtime-only fast kernels for this run configuration. -/
def withFastKernels (run : RunConfig) (enabled : Bool := true) : RunConfig :=
  { run with fastKernels := enabled }

/-- Override CUDA matmul precision for fast kernels. -/
def withFastGpuMatmulPrecision
    (run : RunConfig)
    (precision : _root_.Runtime.Autograd.FastKernels.GpuMatmulPrecision) : RunConfig :=
  { run with fastGpuMatmulPrecision := precision }

/-- Override the native CUDA kernel provider used for eager no-grad inference. -/
def withNativeKernels
    (run : RunConfig)
    (nativeKernels : _root_.Runtime.Autograd.Torch.NativeKernels) : RunConfig :=
  { run with nativeKernels := nativeKernels }

/-- Use the eager runtime backend. -/
def eager (run : RunConfig) : RunConfig :=
  run.withBackend .eager

/-- Use the proof-compiled runtime backend. -/
def compiled (run : RunConfig) : RunConfig :=
  run.withBackend .compiled

/-- Run on CPU. -/
def cpu (run : RunConfig) : RunConfig :=
  run.withDevice .cpu

/-- Run on CUDA. -/
def cuda (run : RunConfig) : RunConfig :=
  run.withDevice .cuda

/-- Apply parsed runtime/device options to a persistent trainer run configuration. -/
def withOptions (run : RunConfig) (opts : Options) : RunConfig :=
  { run with
      backend := opts.backend
      device := if opts.useGpu then .cuda else .cpu
      fastKernels := opts.fastKernels
      fastGpuMatmulPrecision := opts.fastGpuMatmulPrecision
      nativeKernels := opts.nativeKernels }

/-- Build a run configuration from parsed runtime flags and trainer choices. -/
def fromOptions (opts : Options) (base : RunConfig := {}) : RunConfig :=
  base.withOptions opts

/-- Lower a public run configuration to the runtime `Options` record. -/
def toOptions (run : RunConfig) : Options :=
  { backend := run.backend
    fastKernels := run.fastKernels
    fastGpuMatmulPrecision := run.fastGpuMatmulPrecision
    nativeKernels := run.nativeKernels
    useGpu := run.device == .cuda }

/-- CLI spelling for a Float32 runtime mode. -/
def float32ModeArg : TorchLean.Floats.Float32Mode → String
  | .fp32 => "fp32"
  | .ieee754Exec => "ieee754exec"

/-- CLI arguments that reproduce a public dtype choice. -/
def dtypeArgs : Runtime.DType → List String
  | .float => ["--dtype", "float"]
  | .real => ["--dtype", "real"]
  | .float32 cfg => ["--dtype", float32ModeArg cfg.mode]
  | .complex cfg => ["--dtype", "c32:" ++ float32ModeArg cfg.mode]

/-- CLI arguments that reproduce a public backend choice. -/
def backendArgs : Runtime.Backend → List String
  | .eager => ["--backend", "eager"]
  | .compiled => ["--backend", "compiled"]

/-- CLI arguments that reproduce a public device choice. -/
def deviceArgs : Runtime.Device → List String
  | .cpu => ["--cpu"]
  | .cuda => ["--cuda"]

/-- CLI arguments that reproduce the CUDA matmul precision setting. -/
def precisionArgs
    (p : _root_.Runtime.Autograd.FastKernels.GpuMatmulPrecision) : List String :=
  match p with
  | .fp32 => ["--fast-gpu-matmul-precision", "fp32"]
  | .fp64 => ["--fast-gpu-matmul-precision", "fp64"]

/-- CLI arguments that reproduce a native-kernel provider choice. -/
def nativeKernelArgs : _root_.Runtime.Autograd.Torch.NativeKernels → List String
  | .aten => ["--native-kernels", "aten"]
  | .customCuda => ["--native-kernels", "custom-cuda"]

/-- Parse CLI runtime flags into persistent trainer run settings. -/
def parseRuntimeArgs (args : List String) (base : RunConfig := {}) :
    Except String (RunConfig × List String) := do
  let (exec, rest) ←
    NN.API.TorchLean.Module.ExecConfig.parseAndStripWithDefaultDType args base.dtype
  pure
    ({ base with
        dtype := exec.dtype
        backend := exec.backend
        device := if exec.useGpu then .cuda else .cpu
        fastKernels := exec.fastKernels
        fastGpuMatmulPrecision := exec.fastGpuMatmulPrecision
        nativeKernels := exec.nativeKernels },
      rest)

/-- Resolve runtime flags into a `Trainer.RunConfig` and reject unused trailing arguments. -/
def parseRuntimeArgsOrThrow
    (exeName : String) (args : List String) (base : RunConfig := {}) :
    IO RunConfig := do
  let (cfg, rest) ←
    match parseRuntimeArgs args base with
    | .ok out => pure out
    | .error msg => throw <| IO.userError msg
  CLI.requireNoArgs exeName rest
  pure cfg

/-- Lower this persistent run configuration to the standard runtime CLI flags. -/
def toArgs (run : RunConfig) : List String :=
  dtypeArgs run.dtype ++
  backendArgs run.backend ++
  deviceArgs run.device ++
  nativeKernelArgs run.nativeKernels ++
  (if run.fastKernels then ["--fast-kernels"] else []) ++
  precisionArgs run.fastGpuMatmulPrecision

end RunConfig

namespace Config

/-- Build unified trainer construction options from an already parsed runtime configuration. -/
def fromRunConfig {σ τ : Shape}
    (run : RunConfig) (task : Task σ τ := .regression) (seed : Nat := 0) :
    Config σ τ :=
  { task := task
    seed := seed
    optimizer := run.optimizer
    dtype := run.dtype
    backend := run.backend
    device := run.device
    fastKernels := run.fastKernels
    fastGpuMatmulPrecision := run.fastGpuMatmulPrecision
    nativeKernels := run.nativeKernels }

end Config

/-- CLI-friendly public run configuration constructor. -/
def runConfig (opts : Options) (base : RunConfig := {}) : RunConfig :=
  RunConfig.fromOptions opts base

namespace Implementation

namespace Regression

/-- Runtime configuration carried by this trainer. -/
def runConfig {σ τ : Shape} (trainer : Regression σ τ) : Trainer.RunConfig :=
  { toRuntimeSettings := trainer.runtime }

end Regression

namespace CrossEntropy

/-- Runtime configuration carried by this trainer. -/
def runConfig {σ τ : Shape} (trainer : CrossEntropy σ τ) : Trainer.RunConfig :=
  { toRuntimeSettings := trainer.runtime }

end CrossEntropy

namespace Custom

/-- Runtime configuration carried by this trainer. -/
def runConfig {σ τ : Shape} (trainer : Custom σ τ) : Trainer.RunConfig :=
  { toRuntimeSettings := trainer.runtime }

end Custom

end Implementation

/-- Per-training-call options for the public trainer facade. -/
structure TrainOptions where
  /-- Number of optimizer updates. -/
  steps : Nat := 1
  /--
  Requested minibatch size for public training calls.

  Fixed-shape model-zoo trainers may already carry their batch axis in the model type. This field is
  still part of the public API so ordinary scripts can write the same record shape across simple
  tensor datasets, loader-backed examples, and future batched trainer paths.
  -/
  batchSize : Nat := 1
  /-- Print step losses every `logEvery` updates; `0` disables stdout step logging. -/
  logEvery : Nat := 0
  /-- Optional TrainLog artifact destination. Use `.disabled` for stdout-only runs. -/
  log : Training.LogDestination := .disabled
  /-- Title used when writing a TrainLog artifact. -/
  title : String := "Training"
  /-- Free-form notes attached to the TrainLog artifact. -/
  notes : Array String := #[]
  /-- Optional exact-bits parameter checkpoint loaded before training. -/
  loadParams? : Option System.FilePath := none
  /-- Optional exact-bits parameter checkpoint written after training. -/
  saveParams? : Option System.FilePath := none

namespace TrainOptions

/-- Start training options with a fixed number of optimizer steps. -/
def forSteps (count : Nat) : TrainOptions :=
  { steps := count }

/-- Override stdout step logging cadence. -/
def withLogEvery (opts : TrainOptions) (logEvery : Nat) : TrainOptions :=
  { opts with logEvery := logEvery }

/-- Override the requested minibatch size. -/
def withBatchSize (opts : TrainOptions) (batchSize : Nat) : TrainOptions :=
  { opts with batchSize := batchSize }

/-- Override the training-log destination. -/
def withLog (opts : TrainOptions) (log : Training.LogDestination) : TrainOptions :=
  { opts with log := log }

/-- Disable TrainLog artifact writing for a training call that will write a richer custom artifact later. -/
def disableLog (opts : TrainOptions) : TrainOptions :=
  { opts with log := .disabled }

/-- Override the training-log title. -/
def withTitle (opts : TrainOptions) (title : String) : TrainOptions :=
  { opts with title := title }

/-- Override the training-log notes. -/
def withNotes (opts : TrainOptions) (notes : Array String) : TrainOptions :=
  { opts with notes := notes }

/-- Load an exact-bits parameter checkpoint before training. -/
def withLoadParams (opts : TrainOptions) (path : System.FilePath) : TrainOptions :=
  { opts with loadParams? := some path }

/-- Save an exact-bits parameter checkpoint after training. -/
def withSaveParams (opts : TrainOptions) (path : System.FilePath) : TrainOptions :=
  { opts with saveParams? := some path }

/-- Lower the public training options to the advanced runtime training config. -/
def toTrainConfig (opts : TrainOptions) (optimizer : optim.Optimizer) :
    NN.API.TorchLean.Trainer.TrainConfig :=
  { steps := opts.steps
    batchSize := opts.batchSize
    optimizer := optimizer
    logEvery := opts.logEvery }

end TrainOptions

/-- A named classification input used for before/after prediction reporting. -/
structure ClassProbe (σ : Shape) where
  /-- Human-facing probe name. -/
  name : String
  /-- Runtime-polymorphic input tensor. -/
  input : {α : Type} → [Runtime.TensorScalar α] → [Runtime.Scalar α] → Tensor.T α σ
  /-- Expected class index, printed beside the prediction. -/
  expected : Nat

namespace ClassProbe

/-- Convert a single-example class probe into the batched tensor probe used by `trainer.train`. -/
def toBatchedProbe {σ : Shape} (batch : Nat) (probe : ClassProbe σ) :
    Probe (.dim batch σ) :=
  { name := probe.name
    inputText := s!"expected={probe.expected}"
    input := fun {α} _ _ => Tensor.repeatBatch batch (probe.input (α := α))
    expected := some (toString probe.expected) }

end ClassProbe

end Trainer

end TorchLean
