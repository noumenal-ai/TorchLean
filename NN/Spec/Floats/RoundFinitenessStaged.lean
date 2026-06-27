/-
Copyright (c) 2026 Dhruv Gupta. All rights reserved.
Released under Apache 2.0 license as described in the file LICENSE.
Authors: Dhruv Gupta
-/

module

public import NN.Floats.IEEEExec.Exec32
public import NN.Floats.IEEEExec.MkBitsToDyadic

/-!
# `roundDyadicToIEEE32` finiteness from a bounded binary exponent (STAGED for upstream PR)

⚠️ **QUARANTINED / STAGED.** This file is a self-contained addition introduced by the
transformer-learning-theory (TLT) project. It is intentionally isolated in its own module so it can
be lifted into a clean upstream TorchLean PR *after* the TLT project, then generalized.

## What it provides

`isFinite_roundDyadicToIEEE32_of_le` — a substrate-level primitive the TorchLean library currently
LACKS: it discharges `isFinite (roundDyadicToIEEE32 d) = true` from a clean hypothesis on the
dyadic's binary exponent (`Int.ofNat (Nat.log2 d.mant) + d.exp ≤ 126`), rather than taking the
finiteness as a hypothesis the way every existing consumer does (e.g. `BridgeFP32.lean`'s
`toReal_roundDyadicToIEEE32` family all carry `hfin : isFinite (roundDyadicToIEEE32 d) = true`).

The crux is `expField_ofBits_mkBits_of_lt`: the exponent field read back from `mkBits sign exp frac`
is `UInt32.ofNat exp` **independently of `frac`**. The shipped `expField_ofBits_mkBits`
(`MkBitsToDyadic.lean`) proves the same equality but carries a spurious `frac < 2 ^ 23` hypothesis;
that hypothesis is a proof artifact (`mkBits` masks `frac` to its low 23 bits via `fracMask`, so the
bits the exponent field reads never depend on `frac`). Removing it is what lets the finiteness proof
discharge the normal/subnormal `mkBits` branches without ever bounding the fraction.

## PR generalization TODO

Specialized to `IEEE32Exec` for the project. For the upstream PR: replace the shipped
`expField_ofBits_mkBits` with the frac-free `expField_ofBits_mkBits_of_lt` proved here (it strictly
generalizes it), and expose `isFinite_roundDyadicToIEEE32_of_le` as the canonical round-finiteness
entry point so downstream `BridgeFP32`-style lemmas can drop their `hfin` hypotheses.
-/

@[expose] public section

namespace TorchLean.Floats.IEEE754
namespace IEEE32Exec

/-! ## L1 — frac-free exponent field of `mkBits` -/

/--
The exponent field read back from `mkBits sign exp frac` is `UInt32.ofNat exp`, **independently of
`frac`** (only `exp < 256` is needed).

This is the frac-free strengthening of the shipped `expField_ofBits_mkBits`, which carries a spurious
`frac < 2 ^ 23` hypothesis. `mkBits` writes `frac` only through `(UInt32.ofNat frac) &&& fracMask`,
whose bits `≥ 23` are all `0`; the exponent field reads bits `23..30`, so it cannot depend on `frac`.
-/
theorem expField_ofBits_mkBits_of_lt (sign : Bool) (exp frac : Nat) (hexp : exp < 256) :
    expField (ofBits (mkBits sign exp frac)) = UInt32.ofNat exp := by
  apply UInt32.toNat_inj.1
  -- nat-level handles
  have hExpAllOnes : expAllOnes.toNat = 2 ^ 8 - 1 := by decide
  have hFracMask : fracMask.toNat = 2 ^ 23 - 1 := by decide
  have hsh : (UInt32.toNat 23) % 32 = 23 := by decide
  have hexp_mod : exp % 2 ^ 32 = exp :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le hexp (by norm_num))
  apply Nat.eq_of_testBit_eq
  intro i
  -- Reduce `expField (ofBits (mkBits …))` to a per-bit `Nat` statement on the three components:
  -- the sign bit `[sign]·2^31`, the exponent `exp <<< 23`, and the fraction masked to `2^23 - 1`.
  -- The `(>>> 23) &&& (2^8 - 1)` distributes over each component.
  simp only [expField, ofBits, mkBits, UInt32.toNat_and, UInt32.toNat_shiftRight,
    UInt32.toNat_or, UInt32.toNat_shiftLeft, UInt32.toNat_ofNat', hFracMask, hExpAllOnes,
    Nat.testBit_and, Nat.testBit_or, Nat.testBit_shiftRight, hexp_mod, hsh]
  -- The fraction component is always `false` at bit `23 + i` (its bits ≥ 23 are masked out) —
  -- this is the frac-freeness: no `frac < 2^23` hypothesis is needed.
  have hFracHi : Nat.testBit (2 ^ 23 - 1) (23 + i) = false := by
    rw [Nat.testBit_two_pow_sub_one]; simp [show ¬ (23 + i < 23) by lia]
  by_cases hi : i < 8
  · -- bit `i` (i < 8): the sign bit lands at relative index 8 (outside the field), the fraction is
    -- masked out, and only the exponent contributes — giving `exp.testBit i`.
    have hmask8 : Nat.testBit (2 ^ 8 - 1) i = true := by
      rw [Nat.testBit_two_pow_sub_one]; simp [hi]
    have hSignHi :
        Nat.testBit ((if sign = true then (1 : UInt32) <<< 31 else 0).toNat) (23 + i) = false := by
      cases hs : sign with
      | false => simp
      | true =>
          have h1 : ((1 : UInt32) <<< 31).toNat = 2 ^ 31 := by decide
          simp only [if_true, h1]
          rw [Nat.testBit_two_pow_of_ne (by lia)]
    have hExpBit : Nat.testBit (exp <<< 23 % 2 ^ 32) (23 + i) = exp.testBit i := by
      have hlt : exp <<< 23 < 2 ^ 32 := by
        have heq : exp <<< 23 = exp * 2 ^ 23 := by simp [Nat.shiftLeft_eq]
        rw [heq]
        calc exp * 2 ^ 23 < 256 * 2 ^ 23 :=
                (Nat.mul_lt_mul_right (Nat.pow_pos (by decide : 0 < 2))).2 hexp
          _ ≤ 2 ^ 32 := by norm_num
      rw [Nat.mod_eq_of_lt hlt, Nat.testBit_shiftLeft]
      simp [show 23 + i ≥ 23 by lia]
    rw [hmask8, hFracHi, hSignHi, hExpBit]
    simp
  · -- bit `i ≥ 8`: the exponent field is masked by `2^8 - 1` to zero, and `exp < 256 = 2^8` so RHS
    -- has no bits ≥ 8 either.
    have hi' : 8 ≤ i := Nat.le_of_not_gt hi
    have hmask8 : Nat.testBit (2 ^ 8 - 1) i = false := by
      rw [Nat.testBit_two_pow_sub_one]; simp [hi]
    have hExpHi : exp.testBit i = false :=
      Nat.testBit_eq_false_of_lt
        (lt_of_lt_of_le hexp (Nat.pow_le_pow_right (by decide : (2 : Nat) > 0) hi'))
    rw [hmask8, hExpHi]
    simp

/-! ## L2 — `isFinite` corollary for `mkBits` -/

/--
Any `mkBits sign exp frac` with `exp < 255` decodes to a finite float, **independently of `frac`**.

`isFinite x = (expField x != expAllOnes)`; by `expField_ofBits_mkBits_of_lt` the exponent field is
`UInt32.ofNat exp`, and `exp < 255 = expAllOnes.toNat` keeps it away from the all-ones pattern.
-/
theorem isFinite_ofBits_mkBits_of_lt (sign : Bool) (exp frac : Nat) (hexp : exp < 255) :
    isFinite (ofBits (mkBits sign exp frac)) = true := by
  have hexp256 : exp < 256 := lt_trans hexp (by decide)
  have hExp : expField (ofBits (mkBits sign exp frac)) = UInt32.ofNat exp :=
    expField_ofBits_mkBits_of_lt sign exp frac hexp256
  -- reduce the `!=` to a `Nat` disequality via `toNat`
  have hAllOnes : (expAllOnes : UInt32).toNat = 255 := by decide
  have hexp_lt32 : exp < 2 ^ 32 := lt_of_lt_of_le hexp (by norm_num)
  have hne : expField (ofBits (mkBits sign exp frac)) ≠ expAllOnes := by
    rw [hExp]
    intro h
    have hT : (UInt32.ofNat exp).toNat = expAllOnes.toNat := by rw [h]
    rw [hAllOnes, UInt32.toNat_ofNat', Nat.mod_eq_of_lt hexp_lt32] at hT
    lia
  simp [isFinite, hne]

/-! ## L3 — finiteness of signed zeros -/

/-- `+0.0` is finite. -/
theorem isFinite_posZero : isFinite posZero = true := by decide

/-- `-0.0` is finite. -/
theorem isFinite_negZero : isFinite negZero = true := by decide

/-! ## L4 — round-finiteness from a bounded binary exponent -/

/--
`roundDyadicToIEEE32 d` is finite whenever the dyadic's binary exponent
`k = Int.ofNat (Nat.log2 d.mant) + d.exp` is at most `126`.

This is the round-finiteness primitive the TorchLean library currently lacks: `BridgeFP32`-style
soundness lemmas all take `isFinite (roundDyadicToIEEE32 d) = true` as a hypothesis, and this
discharges it from the exponent bound.

The bound `k ≤ 126` excludes the overflow-to-`±Inf` branches (`k > 127` and the normal-rounding
re-check `k' > 127`, where `k' ∈ {k, k+1}`); every remaining branch produces either a signed zero
(finite by `isFinite_posZero`/`isFinite_negZero`) or `ofBits (mkBits …)` with an exponent field
`< 255` (finite by `isFinite_ofBits_mkBits_of_lt`, frac-free).
-/
theorem isFinite_roundDyadicToIEEE32_of_le (d : Dyadic) (hmant : d.mant ≠ 0)
    (hk : Int.ofNat (Nat.log2 d.mant) + d.exp ≤ 126) :
    isFinite (roundDyadicToIEEE32 d) = true := by
  -- the `d.mant == 0` guard is false, so we land in the rounding body.
  have hmant0 : (d.mant == 0) = false := by simpa using hmant
  unfold roundDyadicToIEEE32
  rw [hmant0]
  simp only [Bool.false_eq_true, if_false]
  -- Expose every branch. `split_ifs` handles the `if`s (binary-exponent guards, the `fracNat == 0`
  -- guard, the `d.sign` sign splits, and the normal-branch `k' > 127` re-check); the two `match`es
  -- (`d.exp + 149` for the subnormal fraction, `(pow2 23).decLe` for round-up) are exposed by
  -- `split`. The finisher then closes each leaf without backtracking:
  --   • `±0` leaves are finite by L3 (`isFinite_posZero`/`isFinite_negZero`);
  --   • `±Inf` leaves contradict the exponent bound (`hk` + the in-context branch guard) via `lia`;
  --   • `mkBits` leaves are finite by L2 — `exp` is a literal `0`/`1` (`decide`) or `Int.toNat`
  --     of `k' + 127` with `k' ≤ 127` from the inner `¬(k' > 127)` guard (`lia`); no `frac` bound.
  split_ifs <;>
    (try split) <;>
    (try split) <;>
    (try (first | exact isFinite_posZero | exact isFinite_negZero)) <;>
    (try (exfalso; lia)) <;>
    (try exact isFinite_ofBits_mkBits_of_lt _ _ _ (by decide)) <;>
    (try exact isFinite_ofBits_mkBits_of_lt _ _ _ (by lia))

end IEEE32Exec
end IEEE754
