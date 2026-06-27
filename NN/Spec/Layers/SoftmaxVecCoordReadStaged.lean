/-
Copyright (c) 2026 Dhruv Gupta. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Dhruv Gupta
-/

module

public import NN.Spec.Layers.Activation
public import NN.Floats.IEEEExec.Exec32

/-!
# Coordinate read of the max-stabilized `softmaxVecSpec` (STAGED for upstream PR)

⚠️ **QUARANTINED / STAGED.** This file is a self-contained addition introduced by the
transformer-learning-theory (TLT) project. It is intentionally isolated in its own module so it can be
lifted into a clean upstream TorchLean PR *after* the TLT project, then generalized.

## What it provides

`vecGet_softmaxVecSpec_ie` — the coordinate read of TorchLean's max-stabilized `Activation.softmaxVecSpec`
at backend `IEEE32Exec`, keeping the stabilization shift **explicit** (it does not cancel in finite
precision, unlike the ℝ read `vecGet_softmaxVecSpec` which routes through `softmax_vec_spec_eq_plain`).
Each weight is the rounded quotient `exp(t_i − m) / Σⱼ exp(t_j − m)`, with `m` the exact row max.

This is the read TLT's literal fp32 attention binding requires; no `IEEE32Exec` `softmaxVecSpec` read
exists upstream. Proving it here (rather than downstream) is what makes it tractable: `softmaxVecSpec`'s
hand-rolled denominator `match ex with | dim g => fold` can only be reduced by exposing `ex`'s outer
`dim` constructor (`obtain … := ⟨_, rfl⟩`), which needs `ex`'s term written verbatim — available here
because the def is local.

## PR generalization TODO

Specialized to `IEEE32Exec` for the project. For the upstream PR: generalize over `{α} [Context α]`
(the constraint of `softmaxVecSpec`), and reuse upstream elementwise `vecGet` reads instead of the
backend-specific ones reproved here.
-/

@[expose] public section

namespace TorchLean.Staged.SoftmaxCoord

open Spec Tensor
open TorchLean.Floats.IEEE754
open TorchLean.Floats.IEEE754.IEEE32Exec

/-! ## Backend-specific elementwise `vecGet` reads (reproved here to stay self-contained) -/

/-- `vecGet` of `mapSpec` at `IEEE32Exec`. -/
lemma vecGet_mapSpec_ie {n : ℕ} (g : IEEE32Exec → IEEE32Exec)
    (v : Tensor IEEE32Exec (.dim n .scalar)) (j : Fin n) :
    Tensor.vecGet (Spec.Tensor.mapSpec g v) j = g (Tensor.vecGet v j) := by
  cases v with
  | dim h => cases hh : h j with
    | scalar x => simp [Tensor.vecGet, Spec.get, Spec.getAtSpec, Spec.Tensor.mapSpec, hh, Tensor.toScalar]

/-- `vecGet` of `map2Spec` at `IEEE32Exec`. -/
lemma vecGet_map2Spec_ie {n : ℕ} {β γ : Type} (g : IEEE32Exec → β → γ)
    (a : Tensor IEEE32Exec (.dim n .scalar)) (b : Tensor β (.dim n .scalar)) (j : Fin n) :
    Tensor.vecGet (Spec.Tensor.map2Spec g a b) j = g (Tensor.vecGet a j) (Tensor.vecGet b j) := by
  cases a with
  | dim ga => cases b with
    | dim gb => cases hga : ga j with
      | scalar xa => cases hgb : gb j with
        | scalar xb =>
          simp [Tensor.vecGet, Spec.get, Spec.getAtSpec, Spec.Tensor.map2Spec, hga, hgb, Tensor.toScalar]

/-- `vecGet` of a broadcast scalar at `IEEE32Exec`. -/
lemma vecGet_replicate_ie {n : ℕ} (c : IEEE32Exec) (j : Fin n) :
    Tensor.vecGet (Spec.replicate (Tensor.scalar c) : Tensor IEEE32Exec (.dim n .scalar)) j = c := by
  simp [Tensor.vecGet, Spec.get, Spec.getAtSpec, Spec.replicate, Tensor.toScalar]

/-- `vecGet` of a `dim` tensor is the `toScalar` of the indexed entry (needs `Spec.get, Spec.getAtSpec`). -/
lemma vecGet_dim_ie {n : ℕ} (g : Fin n → Tensor IEEE32Exec .scalar) (k : Fin n) :
    Tensor.vecGet (Tensor.dim g) k = Tensor.toScalar (g k) := by
  cases hk : g k with
  | scalar v => simp [Tensor.vecGet, Spec.get, Spec.getAtSpec, Tensor.toScalar, hk]

/-- Fold body-congruence with the accumulator held fixed. -/
private lemma foldl_body_congr {β ι : Type} (f g : β → ι → β) (h : ∀ s k, f s k = g s k)
    (l : List ι) (init : β) : l.foldl f init = l.foldl g init := by
  induction l generalizing init with
  | nil => rfl
  | cons hd tl ih => rw [List.foldl_cons, List.foldl_cons, h init hd]; exact ih _

/-! ## Scalar elimination via the spec's OWN matcher (the idiom from `softmax_vec_spec_eq_plain`) -/

set_option linter.auxLemma false in
/-- Eliminate a scalar tensor using the SAME matcher as `Activation.softmaxVecSpec` — so it aligns with
the spec's internal matches under `simp` (the mistake the earlier attempts made was using `vecGet`/
`toScalar`/a fresh `match`, all distinct matchers that never unify with the spec's). -/
abbrev scalarElim {β : Sort _} (t : Tensor IEEE32Exec .scalar) (k : IEEE32Exec → β) : β :=
  Activation.softmaxVecSpec.match_1 (motive := fun _ => β) t k

@[simp] theorem scalarElim_scalar {β : Sort _} (k : IEEE32Exec → β) (v : IEEE32Exec) :
    scalarElim (Tensor.scalar v) k = k v := rfl

/-- The scalar value of a scalar tensor (via the spec's matcher). Replaces `toScalar`. -/
abbrev scalarVal (t : Tensor IEEE32Exec .scalar) : IEEE32Exec := scalarElim t (fun v => v)

/-! ## The stabilized softmax pieces (in the spec's `scalarElim`/`foldl` shape) -/

/-- The exact row max of a score row (seeded at entry `0`), in the spec's `scalarElim`/`foldl` shape. -/
def softmaxRowMaxIE {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar)) : IEEE32Exec :=
  match t with
  | .dim f =>
      (List.finRange (Nat.succ n')).foldl (fun acc i => scalarElim (f i) (fun v => max acc v))
        (scalarVal (f ⟨0, Nat.succ_pos n'⟩))

/-- The shifted logit `t_i − rowMax`. -/
def softmaxShiftedIE {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar)) (i : Fin (n' + 1)) :
    IEEE32Exec :=
  match t with
  | .dim f => scalarVal (f i) - softmaxRowMaxIE (Tensor.dim f)

/-- The stabilized softmax denominator: the float left-fold of the shifted exps. The accumulator is
seeded with `posZero` (`= Zero.zero`), matching `softmaxVecSpec`'s `Zero.toOfNat0`-routed `0` — NOT the
literal `0` (which `IEEE32Exec` routes through its custom `OfNat`, a distinct, non-defeq value). -/
def softmaxDenomIE {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar)) : IEEE32Exec :=
  match t with
  | .dim f =>
      (List.finRange (Nat.succ n')).foldl
        (fun acc j => acc + MathFunctions.exp (softmaxShiftedIE (Tensor.dim f) j)) posZero

/-- The fp32 stabilized softmax, written cleanly (the analogue of the library's `softmaxVecPlain`, but
keeping the `foldl` denominator — float `+` is non-associative so there is no `∑`-cancellation). -/
def softmaxVecFp32 {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar)) :
    Tensor IEEE32Exec (.dim (n' + 1) .scalar) :=
  match t with
  | .dim f =>
      Tensor.dim (fun i => Tensor.scalar
        (MathFunctions.exp (softmaxShiftedIE (Tensor.dim f) i) / softmaxDenomIE (Tensor.dim f)))

/-- **Per-term reduction (the `hTerm` of the library proof), row max `m` as a variable.** The spec's
per-key term — `scalarElim` of `exp (· − m)` — equals the clean `exp (scalarVal (f j) − m)`. `m` is kept
a variable so it matches the spec's `maxVal` regardless of folded/unfolded form. -/
@[simp] theorem softmaxTerm_eq {n' : ℕ} (f : Fin (n' + 1) → Tensor IEEE32Exec .scalar)
    (m : IEEE32Exec) (j : Fin (n' + 1)) :
    scalarElim
        (Spec.Tensor.mapSpec MathFunctions.exp
          (Spec.Tensor.map2Spec (fun a b => a - b) (f j) (Spec.Tensor.scalar m))) (fun v => v)
      = MathFunctions.exp (scalarVal (f j) - m) := by
  cases hj : f j with
  | scalar xj =>
      simp [scalarElim, scalarVal, Spec.Tensor.mapSpec, Spec.Tensor.map2Spec]

/-- **The stabilized softmax equals the clean fp32 form.** Mirrors `softmax_vec_spec_eq_plain` minus the
ℝ cancellation: the pure structural reduction via the spec's own matcher (`scalarElim`), with the
denominator fold bridged by the `m`-parametric `softmaxTerm_eq` rewriting under the fold binder. -/
theorem softmaxVecSpec_eq_fp32 {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar)) :
    Activation.softmaxVecSpec t = softmaxVecFp32 t := by
  cases t with
  | dim f =>
      apply congrArg Spec.Tensor.dim
      funext i
      cases hi : f i with
      | scalar xi =>
          simp only [Spec.Tensor.expSpec, Spec.Tensor.subSpec, Spec.Tensor.mapSpec,
            Spec.Tensor.map2Spec, Spec.replicate, softmaxTerm_eq, softmaxShiftedIE,
            softmaxDenomIE, softmaxRowMaxIE, scalarVal, scalarElim, hi]
          rfl

/-- **Stabilized `softmaxVecSpec` coordinate read at `IEEE32Exec`** (the shift kept explicit) —
a corollary of `softmaxVecSpec_eq_fp32`. -/
theorem vecGet_softmaxVecSpec_ie {n' : ℕ} (t : Tensor IEEE32Exec (.dim (n' + 1) .scalar))
    (i : Fin (n' + 1)) :
    Tensor.vecGet (Activation.softmaxVecSpec t) i
      = MathFunctions.exp (softmaxShiftedIE t i) / softmaxDenomIE t := by
  rw [softmaxVecSpec_eq_fp32]
  cases t with
  | dim f => simp [softmaxVecFp32, vecGet_dim_ie, Tensor.toScalar]

end TorchLean.Staged.SoftmaxCoord
