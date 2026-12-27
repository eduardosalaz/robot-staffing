import Mathlib

/-!
# The Erlang loss probability (Lemma 3 of the paper)

`erlangB N A = (A^N / N!) / ∑_{k ≤ N} A^k / k!`.

The paper proves strict convexity in `N` with an integral representation. Here it is
proved by induction on `N`, using only the one-step recursion.
-/

open Finset

namespace RobotStaffing

/-- The Erlang loss probability. -/
noncomputable def erlangB (N : ℕ) (A : ℝ) : ℝ :=
  (A ^ N / (N.factorial : ℝ)) / ∑ k ∈ range (N + 1), A ^ k / (k.factorial : ℝ)

lemma erlang_sum_pos {A : ℝ} (hA : 0 < A) (N : ℕ) :
    0 < ∑ k ∈ range (N + 1), A ^ k / (k.factorial : ℝ) :=
  sum_pos (fun k _ => by positivity) ⟨0, by simp⟩

lemma erlangB_pos {A : ℝ} (hA : 0 < A) (N : ℕ) : 0 < erlangB N A :=
  div_pos (by positivity) (erlang_sum_pos hA N)

@[simp] lemma erlangB_zero (A : ℝ) : erlangB 0 A = 1 := by simp [erlangB]

/-- The one-step recursion. -/
lemma erlangB_succ {A : ℝ} (hA : 0 < A) (N : ℕ) :
    erlangB (N + 1) A = A * erlangB N A / ((N : ℝ) + 1 + A * erlangB N A) := by
  have hS := erlang_sum_pos hA N
  have hf : (0 : ℝ) < (N.factorial : ℝ) := by positivity
  have hpow : 0 < A ^ N := by positivity
  unfold erlangB
  rw [sum_range_succ _ (N + 1)]
  set S := ∑ k ∈ range (N + 1), A ^ k / (k.factorial : ℝ)
  rw [Nat.factorial_succ]
  push_cast
  have h1 : (0 : ℝ) < (N : ℝ) + 1 := by positivity
  have h2 : 0 < S + A ^ (N + 1) / (((N : ℝ) + 1) * N.factorial) := by positivity
  have h3 : 0 < (N : ℝ) + 1 + A * (A ^ N / N.factorial / S) := by positivity
  field_simp
  ring

/-- Second-difference certificate: positive iff `B` is strictly convex at this step. -/
private def P (n A b : ℝ) : ℝ :=
  A ^ 2 * (A + n + 1) * b ^ 2 + A * (2 * n ^ 2 + 2 * n - A ^ 2 - A * n - 2 * A) * b
    + n * ((n - A) ^ 2 + n - 2 * A)

/-- The branch condition: `b` lies to the right of the vertex of `P`. -/
private def V (n A b : ℝ) : ℝ :=
  2 * A * (A + n + 1) * b + (2 * n ^ 2 + 2 * n - A ^ 2 - A * n - 2 * A)

private lemma four_P (n A b : ℝ) :
    4 * (A + n + 1) * P n A b = V n A b ^ 2 - A ^ 2 * ((A - n - 2) ^ 2 + 8 * A) := by
  unfold P V; ring

private noncomputable def X (n A : ℝ) : ℝ := A ^ 2 + A * n + A + 2 * n ^ 2 + 6 * n + 4
private noncomputable def Y (n A : ℝ) : ℝ :=
  A ^ 3 + 3 * A ^ 2 - 3 * A * n ^ 2 - A * n + 6 * A + 2 * n ^ 3 + 10 * n ^ 2 + 16 * n + 8
private noncomputable def be (n A : ℝ) : ℝ :=
  n ^ 2 * (A - n - 2) ^ 2 + 2 * n ^ 3 + 9 * n ^ 2 + 12 * n + 4 + 2 * A
private noncomputable def h (n A : ℝ) : ℝ :=
  -A ^ 3 * n ^ 2 + 3 * A ^ 2 * n ^ 3 + 2 * A ^ 2 * n ^ 2 + 2 * A ^ 2 - 3 * A * n ^ 4
    - 10 * A * n ^ 3 - 5 * A * n ^ 2 + 10 * A * n + 8 * A + n ^ 5 + 8 * n ^ 4 + 25 * n ^ 3
    + 38 * n ^ 2 + 28 * n + 8

/-- If `v > 0`, `v² > A² s` and `x² s ≥ y²`, then `x v + A y > 0`. -/
private lemma lin_pos {A v s x y : ℝ} (hv : 0 < v) (hx : 0 < x)
    (hvs : A ^ 2 * s < v ^ 2) (hxy : y ^ 2 ≤ x ^ 2 * s) : 0 < x * v + A * y := by
  have h1 : (A * y) ^ 2 < (x * v) ^ 2 := by
    have := mul_lt_mul_of_pos_left hvs (pow_pos hx 2)
    have := mul_le_mul_of_nonneg_left hxy (sq_nonneg A)
    nlinarith
  have h2 := abs_lt_of_sq_lt_sq h1 (by positivity)
  linarith [(abs_lt.mp h2).1]

private lemma step {n A b : ℝ} (hn : 1 ≤ n) (hA : 0 < A) (hb : 0 < b)
    (hP : 0 < P n A b) (hV : 0 < V n A b) :
    0 < P (n + 1) A (A * b / (n + A * b)) ∧ 0 < V (n + 1) A (A * b / (n + A * b)) := by
  have hn0 : 0 < n := by linarith
  have hc : 0 < A + n + 1 := by linarith
  have hd : 0 < n + A * b := by positivity
  have hvs : A ^ 2 * ((A - n - 2) ^ 2 + 8 * A) < V n A b ^ 2 := by
    have := four_P n A b
    have : 0 < 4 * (A + n + 1) * P n A b := by positivity
    linarith
  have hbe : 0 < be n A := by unfold be; positivity
  have hX : 0 < X n A := by unfold X; positivity
  have k1 : 0 < be n A * V n A b + A * h n A := by
    refine lin_pos hV hbe hvs ?_
    have e : be n A ^ 2 * ((A - n - 2) ^ 2 + 8 * A) - h n A ^ 2
        = 8 * A ^ 3 * n ^ 2 * (A + n + 1) ^ 2 := by unfold be h; ring
    have : 0 ≤ 8 * A ^ 3 * n ^ 2 * (A + n + 1) ^ 2 := by positivity
    linarith
  have k2 : 0 < X n A * V n A b + A * Y n A := by
    refine lin_pos hV hX hvs ?_
    have e : X n A ^ 2 * ((A - n - 2) ^ 2 + 8 * A) - Y n A ^ 2
        = 8 * A * n * (A + n + 1) *
          (n * (A - n - 1) ^ 2 + 3 * A ^ 2 + 3 * A + 5 * n ^ 2 + 15 * n + 12) := by
      unfold X Y; ring
    have : 0 ≤ 8 * A * n * (A + n + 1) *
          (n * (A - n - 1) ^ 2 + 3 * A ^ 2 + 3 * A + 5 * n ^ 2 + 15 * n + 12) := by positivity
    linarith
  constructor
  · have e : P (n + 1) A (A * b / (n + A * b)) =
        ((A ^ 2 * n + n ^ 3 + 4 * n ^ 2 + 5 * n + 2) *
            (V n A b ^ 2 - A ^ 2 * ((A - n - 2) ^ 2 + 8 * A))
          + 2 * A * (be n A * V n A b + A * h n A))
          / (4 * (A + n + 1) ^ 2 * (n + A * b) ^ 2) := by
      unfold P V be h; field_simp; ring
    rw [e]
    have : 0 < V n A b ^ 2 - A ^ 2 * ((A - n - 2) ^ 2 + 8 * A) := by linarith
    positivity
  · have e : V (n + 1) A (A * b / (n + A * b)) =
        (X n A * V n A b + A * Y n A) / (2 * (A + n + 1) * (n + A * b)) := by
      unfold V X Y; field_simp; ring
    rw [e]; positivity

private lemma invariant {A : ℝ} (hA : 0 < A) (N : ℕ) :
    0 < P ((N : ℝ) + 1) A (erlangB N A) ∧ 0 < V ((N : ℝ) + 1) A (erlangB N A) := by
  induction N with
  | zero =>
    constructor
    · have : P (((0 : ℕ) : ℝ) + 1) A (erlangB 0 A) = 2 := by
        rw [erlangB_zero]; unfold P; push_cast; ring
      rw [this]; norm_num
    · have : V (((0 : ℕ) : ℝ) + 1) A (erlangB 0 A) = A ^ 2 + A + 4 := by
        rw [erlangB_zero]; unfold V; push_cast; ring
      rw [this]; positivity
  | succ N ih =>
    have := step (n := (N : ℝ) + 1) (by have : (0 : ℝ) ≤ N := N.cast_nonneg
                                        linarith) hA (erlangB_pos hA N) ih.1 ih.2
    rw [← erlangB_succ hA N] at this
    push_cast
    exact this

/-- **Lemma 3, first part.** `N ↦ B(N, A)` is strictly convex. -/
theorem erlangB_strict_convex {A : ℝ} (hA : 0 < A) (N : ℕ) :
    2 * erlangB (N + 1) A < erlangB N A + erlangB (N + 2) A := by
  have hb := erlangB_pos hA N
  have hN : (0 : ℝ) ≤ N := N.cast_nonneg
  have hP := (invariant hA N).1
  have e2 : erlangB (N + 2) A
      = A * erlangB (N + 1) A / ((N : ℝ) + 2 + A * erlangB (N + 1) A) := by
    have := erlangB_succ hA (N + 1)
    push_cast at this
    rw [this]; ring_nf
  rw [e2, erlangB_succ hA N]
  set b := erlangB N A
  have h1 : 0 < (N : ℝ) + 1 + A * b := by positivity
  have h2 : 0 < (N : ℝ) + 2 + A * (A * b / ((N : ℝ) + 1 + A * b)) := by positivity
  rw [← sub_pos]
  have e : b + A * (A * b / ((N : ℝ) + 1 + A * b)) /
        ((N : ℝ) + 2 + A * (A * b / ((N : ℝ) + 1 + A * b)))
        - 2 * (A * b / ((N : ℝ) + 1 + A * b))
      = b * P ((N : ℝ) + 1) A b / (((N : ℝ) + 1 + A * b) *
          (((N : ℝ) + 2) * ((N : ℝ) + 1 + A * b) + A * (A * b))) := by
    unfold P
    have h3 : 0 < ((N : ℝ) + 2) * ((N : ℝ) + 1 + A * b) + A * (A * b) := by positivity
    have e3 : (N : ℝ) + 2 + A * (A * b / ((N : ℝ) + 1 + A * b))
        = (((N : ℝ) + 2) * ((N : ℝ) + 1 + A * b) + A * (A * b)) / ((N : ℝ) + 1 + A * b) := by
      field_simp
    rw [e3]; field_simp; ring
  rw [e]; positivity

lemma erlangB_succ_lt {A : ℝ} (hA : 0 < A) (N : ℕ) : erlangB (N + 1) A < erlangB N A := by
  have hb := erlangB_pos hA N
  have hb' := erlangB_pos hA (N + 1)
  have key : erlangB (N + 1) A * ((N : ℝ) + 1 + A * erlangB N A) = A * erlangB N A := by
    rw [erlangB_succ hA N]
    have : 0 < (N : ℝ) + 1 + A * erlangB N A := by positivity
    field_simp
  have hN : (0 : ℝ) ≤ N := N.cast_nonneg
  have hle : erlangB (N + 1) A < 1 := by
    have : 0 < erlangB (N + 1) A * ((N : ℝ) + 1) := by positivity
    have h4 : erlangB (N + 1) A * (A * erlangB N A) < 1 * (A * erlangB N A) := by nlinarith
    exact lt_of_mul_lt_mul_right h4 (by positivity)
  induction N with
  | zero => simpa using hle
  | succ N ih =>
    have hbN := erlangB_pos hA N
    have ih' := ih hbN hb (by
      rw [erlangB_succ hA N]
      have : 0 < (N : ℝ) + 1 + A * erlangB N A := by positivity
      field_simp) N.cast_nonneg (by
      rw [erlangB_succ hA N, div_lt_one (by positivity)]
      have : (0 : ℝ) ≤ N := N.cast_nonneg
      linarith)
    rw [erlangB_succ hA (N + 1)]
    conv_rhs => rw [erlangB_succ hA N]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    push_cast
    have := mul_lt_mul_of_pos_left ih' hA
    have hN0 : (0 : ℝ) ≤ N := N.cast_nonneg
    have hp : 0 < A * erlangB N A := by positivity
    nlinarith [mul_nonneg hN0 (sub_nonneg.mpr this.le)]

lemma erlangB_strictAnti {A : ℝ} (hA : 0 < A) : StrictAnti (fun N => erlangB N A) :=
  strictAnti_nat_of_succ_lt (erlangB_succ_lt hA)

lemma erlangB_le_one {A : ℝ} (hA : 0 < A) (N : ℕ) : erlangB N A ≤ 1 := by
  have := (erlangB_strictAnti hA).antitone (Nat.zero_le N)
  simpa using this

lemma erlangB_lt_one {A : ℝ} (hA : 0 < A) {N : ℕ} (hN : 1 ≤ N) : erlangB N A < 1 := by
  have h0 := erlangB_strictAnti hA (show 0 < N by omega)
  simpa using h0

/-- Output added by the `N`-th robot (for `N ≥ 1`): `η(N, A) = A (B(N-1, A) - B(N, A))`. -/
noncomputable def eta (N : ℕ) (A : ℝ) : ℝ := A * (erlangB (N - 1) A - erlangB N A)

lemma eta_succ_lt {A : ℝ} (hA : 0 < A) (N : ℕ) : eta (N + 2) A < eta (N + 1) A := by
  unfold eta
  have := erlangB_strict_convex hA N
  simp only [Nat.add_sub_cancel, show N + 2 - 1 = N + 1 by omega]
  exact mul_lt_mul_of_pos_left (by linarith) hA

lemma eta_one_lt {A : ℝ} (hA : 0 < A) : eta 1 A < 1 := by
  have h := erlangB_succ hA 0
  simp only [erlangB_zero, zero_add, Nat.cast_zero, mul_one] at h
  unfold eta
  simp only [Nat.sub_self, erlangB_zero, h]
  have : A * (1 - A / (1 + A)) = A / (1 + A) := by field_simp; ring
  rw [this, div_lt_one (by positivity)]; linarith

lemma eta_lt_one {A : ℝ} (hA : 0 < A) (N : ℕ) : eta (N + 1) A < 1 := by
  induction N with
  | zero => exact eta_one_lt hA
  | succ N ih => exact (eta_succ_lt hA N).trans ih

/-- **Lemma 3, second part.** `B(N+1, A) / B(N, A)` does not increase with `N`. -/
theorem erlangB_ratio_antitone {A : ℝ} (hA : 0 < A) (N : ℕ) :
    erlangB (N + 2) A / erlangB (N + 1) A ≤ erlangB (N + 1) A / erlangB N A := by
  have hb := erlangB_pos hA N
  have hb1 := erlangB_pos hA (N + 1)
  have hN : (0 : ℝ) ≤ N := N.cast_nonneg
  have e1 : erlangB (N + 1) A / erlangB N A = A / ((N : ℝ) + 1 + A * erlangB N A) := by
    rw [erlangB_succ hA N]; field_simp
  have e2 : erlangB (N + 2) A / erlangB (N + 1) A
      = A / ((N : ℝ) + 2 + A * erlangB (N + 1) A) := by
    have := erlangB_succ hA (N + 1)
    push_cast at this
    rw [show N + 2 = N + 1 + 1 from rfl, this]
    have h : 0 < (N : ℝ) + 1 + 1 + A * erlangB (N + 1) A := by positivity
    have h' : (N : ℝ) + 2 = N + 1 + 1 := by ring
    rw [h']; field_simp
  rw [e1, e2]
  have := eta_lt_one hA N
  unfold eta at this
  simp only [Nat.add_sub_cancel] at this
  exact div_le_div_of_nonneg_left hA.le (by positivity) (by linarith)

end RobotStaffing
