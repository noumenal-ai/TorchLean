/-
Copyright (c) 2026 TorchLean
Released under MIT license as described in the file LICENSE.
Authors: TorchLean Team
-/

module

public import Mathlib.Data.Real.Basic
public import NN.MLTheory.CROWN.Core
public import NN.Spec.Core.Tensor
public import NN.Spec.Core.TensorOps

/-!
# Lyapunov oracle witnesses

This file defines the explicit witness shape used by TorchLean's Lyapunov/CROWN workflow.

The external checker is not proved correct by Lean. Instead, downstream theorems are conditional on
a `CrownOracleWitness` value whose fields are exactly the numeric bound claims needed by the
Lyapunov proof. This keeps the trust boundary visible without adding a global Lean axiom.

Trust-boundary policy:
- Downstream modules should `import NN.MLTheory.CROWN.Lyapunov.Oracle` (directly or via
  `NN.MLTheory.CROWN.Lyapunov.Verification`) rather than defining new trusted axioms.

References:
- Lyapunov stability is the classical certificate pattern: prove `V > 0` and `Vdot < 0` on a
  region.
- The numeric bound producer is CROWN-style affine/interval propagation; see Zhang et al. (CROWN,
  NeurIPS 2018) and Xu et al. (auto_LiRPA/α-CROWN).
-/

@[expose] public section

namespace NN.MLTheory.CROWN.Lyapunov

open _root_.Spec
open NN.MLTheory.CROWN

/-- Certificate for Lyapunov verification over a boxed region. -/
structure LyapunovCert (α : Type) [Context α] (n : Nat) where
  /-- Region on which the bounds are claimed. -/
  region : Box α (.dim n .scalar)
  /-- Lower bound for `V`. -/
  V_lo : α
  /-- Upper bound for `V`. -/
  V_hi : α
  /-- Lower bound for `V̇`. -/
  Vdot_lo : α
  /-- Upper bound for `V̇`. -/
  Vdot_hi : α

/-- A neural Lyapunov function specification.

In the oracle-backed workflow, `Vdot` is an externally supplied decay witness; this file does not
derive it from dynamics on its own. -/
structure NeuralLyapunov (α : Type) [Context α] (n : Nat) where
  /-- Candidate Lyapunov scalar field. -/
  V : Tensor α (.dim n .scalar) → α
  /-- Orbital derivative or decay witness associated with `V`. -/
  Vdot : Tensor α (.dim n .scalar) → α

variable {α : Type} [Context α] {n : Nat}

/--
Externally supplied evidence that the CROWN/Lyapunov bounds in `cert` are sound for `lyap`.

The checker that produces this evidence is still outside Lean. The improvement over an axiom is
that the trust boundary is now a normal hypothesis: theorems say "given a witness carrying these
bounds" rather than importing a global kernel assumption.
-/
structure CrownOracleWitness (lyap : NeuralLyapunov α n) (cert : LyapunovCert α n) : Prop where
  /-- Bounds on the Lyapunov candidate over the certified box. -/
  V_bounds :
    ∀ x, Box.contains cert.region x → cert.V_lo ≤ lyap.V x ∧ lyap.V x ≤ cert.V_hi
  /-- Bounds on the orbital derivative / decay witness over the certified box. -/
  Vdot_bounds :
    ∀ x, Box.contains cert.region x → cert.Vdot_lo ≤ lyap.Vdot x ∧ lyap.Vdot x ≤ cert.Vdot_hi

namespace CrownOracleWitness

/-- Package both bound families in the old pair shape used by downstream lemmas. -/
theorem bounds (lyap : NeuralLyapunov α n) (cert : LyapunovCert α n)
    (w : CrownOracleWitness lyap cert) :
    (∀ x, Box.contains cert.region x → cert.V_lo ≤ lyap.V x ∧ lyap.V x ≤ cert.V_hi) ∧
    (∀ x, Box.contains cert.region x → cert.Vdot_lo ≤ lyap.Vdot x ∧ lyap.Vdot x ≤ cert.Vdot_hi) :=
  ⟨w.V_bounds, w.Vdot_bounds⟩

end CrownOracleWitness

end NN.MLTheory.CROWN.Lyapunov
