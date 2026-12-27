import RobotStaffingLean.Erlang

/-!
# The repair queue for a fixed fleet (Proposition 2 of the paper)

States are the numbers `n = 0, …, N` of broken robots. A stationary policy is described by
its long-run time shares (`Occ`): `p n` is the share of time with `n` broken robots, and
`yq n`, `yt n` are the shares of time spent on a quick or a teaching repair in state `n`.
They satisfy the balance equations between neighbouring states. This is the usual
linear-programming description of an average-reward Markov decision problem. It includes
randomized rules and rules that sometimes leave the operator idle.

What is *not* formalized is the link from the continuous-time Markov chain to these shares.
-/

open Finset

namespace RobotStaffing

/-- Failure rate, quick repair rate and teaching repair rate. -/
structure Rates where
  lam : ℝ
  muQ : ℝ
  muT : ℝ
  lam_pos : 0 < lam
  muT_pos : 0 < muT
  muT_lt : muT < muQ

namespace Rates
variable (P : Rates)

lemma muQ_pos : 0 < P.muQ := P.muT_pos.trans P.muT_lt
/-- `q = μq / μt`. -/
noncomputable def q : ℝ := P.muQ / P.muT
/-- `A_q = μq / λ`. -/
noncomputable def Aq : ℝ := P.muQ / P.lam
/-- `A_t = μt / λ`. -/
noncomputable def At : ℝ := P.muT / P.lam
lemma Aq_pos : 0 < P.Aq := div_pos P.muQ_pos P.lam_pos
lemma At_pos : 0 < P.At := div_pos P.muT_pos P.lam_pos
lemma one_lt_q : 1 < P.q := (one_lt_div P.muT_pos).mpr P.muT_lt
end Rates

/-- Long-run time shares of a stationary policy for `N` robots. -/
structure Occ (P : Rates) (N : ℕ) where
  p : ℕ → ℝ
  yq : ℕ → ℝ
  yt : ℕ → ℝ
  p_nonneg : ∀ n, 0 ≤ p n
  yq_nonneg : ∀ n, 0 ≤ yq n
  yt_nonneg : ∀ n, 0 ≤ yt n
  sum_one : ∑ n ∈ range (N + 1), p n = 1
  busy : ∀ n < N, yq (n + 1) + yt (n + 1) ≤ p (n + 1)
  balance : ∀ n < N, P.lam * ((N : ℝ) - n) * p n = P.muQ * yq (n + 1) + P.muT * yt (n + 1)

namespace Occ
variable {P : Rates} {N : ℕ}

/-- Average number of running robots, `R`. -/
noncomputable def output (o : Occ P N) : ℝ := ∑ n ∈ range (N + 1), ((N : ℝ) - n) * o.p n
/-- Rate of completed teaching repairs, `a`. -/
noncomputable def teachRate (o : Occ P N) : ℝ := ∑ n ∈ range N, P.muT * o.yt (n + 1)
/-- The objective `R + W a`. -/
noncomputable def value (o : Occ P N) (W : ℝ) : ℝ := o.output + W * o.teachRate

/-- `o` is optimal among all stationary policies. -/
def IsOptimal (o : Occ P N) (W : ℝ) : Prop := ∀ o' : Occ P N, o'.value W ≤ o.value W

/-- Value of any policy in terms of a solution `(G, Δ, ψ)` of evaluation equations. -/
lemma value_eq (o : Occ P N) (W G : ℝ) (D psi : ℕ → ℝ)
    (h0 : G = (N : ℝ) - N * P.lam * D 1)
    (h1 : ∀ n < N, G = ((N : ℝ) - (n + 1 : ℕ)) - ((N : ℝ) - (n + 1 : ℕ)) * P.lam * D (n + 2)
      + psi (n + 1)) :
    o.value W = G + ∑ n ∈ range N, (o.yq (n + 1) * (P.muQ * D (n + 1))
      + o.yt (n + 1) * (P.muT * (W + D (n + 1))) - o.p (n + 1) * psi (n + 1)) := by
  have hbal : ∑ n ∈ range (N + 1), P.lam * ((N : ℝ) - n) * o.p n * D (n + 1)
      = ∑ n ∈ range N, (P.muQ * o.yq (n + 1) + P.muT * o.yt (n + 1)) * D (n + 1) := by
    rw [sum_range_succ]
    simp only [sub_self, mul_zero, zero_mul, add_zero]
    exact sum_congr rfl fun n hn => by rw [o.balance n (mem_range.mp hn)]
  have hsum : ∑ n ∈ range (N + 1),
      (((N : ℝ) - n) * o.p n - P.lam * ((N : ℝ) - n) * o.p n * D (n + 1))
      = G - ∑ n ∈ range N, o.p (n + 1) * psi (n + 1) := by
    have hG : G = ∑ n ∈ range (N + 1), o.p n * G := by rw [← sum_mul, o.sum_one, one_mul]
    rw [sum_range_succ'] at hG ⊢
    conv_rhs => rw [hG]
    rw [add_sub_right_comm, ← sum_sub_distrib]
    congr 1
    · refine sum_congr rfl fun n hn => ?_
      have := h1 n (mem_range.mp hn)
      linear_combination (-(o.p (n + 1))) * this
    · push_cast
      linear_combination (-(o.p 0)) * h0
  rw [sum_sub_distrib, hbal] at hsum
  unfold value output teachRate
  rw [mul_sum]
  have e : ∑ n ∈ range N, (o.yq (n + 1) * (P.muQ * D (n + 1))
      + o.yt (n + 1) * (P.muT * (W + D (n + 1))) - o.p (n + 1) * psi (n + 1))
      = ∑ n ∈ range N, (P.muQ * o.yq (n + 1) + P.muT * o.yt (n + 1)) * D (n + 1)
        + ∑ n ∈ range N, W * (P.muT * o.yt (n + 1))
        - ∑ n ∈ range N, o.p (n + 1) * psi (n + 1) := by
    rw [← sum_add_distrib, ← sum_sub_distrib]
    exact sum_congr rfl fun n _ => by ring
  rw [e]; linarith

end Occ

/-! ### Deterministic rules -/

section Rule
variable (P : Rates) (N : ℕ) (teach : ℕ → Bool)

/-- Repair rate used in state `n`. -/
def rate (n : ℕ) : ℝ := if teach n then P.muT else P.muQ

lemma rate_pos (n : ℕ) : 0 < rate P teach n := by
  unfold rate; split_ifs; exacts [P.muT_pos, P.muQ_pos]

/-- Unnormalized stationary weights of the birth-death chain. -/
noncomputable def weight : ℕ → ℝ
  | 0 => 1
  | n + 1 => if n < N then P.lam * ((N : ℝ) - n) * weight n / rate P teach (n + 1) else 0

lemma weight_nonneg (n : ℕ) : 0 ≤ weight P N teach n := by
  induction n with
  | zero => simp [weight]
  | succ n ih =>
    unfold weight; split_ifs with h
    · have : (n : ℝ) < N := by exact_mod_cast h
      have := P.lam_pos
      exact div_nonneg (mul_nonneg (mul_nonneg this.le (by linarith)) ih) (rate_pos ..).le
    · exact le_rfl

lemma weight_pos {n : ℕ} (hn : n ≤ N) : 0 < weight P N teach n := by
  induction n with
  | zero => simp [weight]
  | succ n ih =>
    unfold weight
    rw [ite_eq_left (by omega)]
    have : (n : ℝ) < N := by exact_mod_cast hn
    exact div_pos (mul_pos (mul_pos P.lam_pos (by linarith)) (ih (by omega))) (rate_pos ..)

/-- Normalizing constant. -/
noncomputable def total : ℝ := ∑ n ∈ range (N + 1), weight P N teach n

lemma total_pos : 0 < total P N teach :=
  sum_pos (fun n hn => weight_pos P N teach (by have := mem_range.mp hn; omega)) ⟨0, by simp⟩

/-- The policy that teaches in the states where `teach n` holds and makes quick repairs
in the others. -/
noncomputable def ofRule : Occ P N where
  p n := weight P N teach n / total P N teach
  yq n := if teach n then 0 else weight P N teach n / total P N teach
  yt n := if teach n then weight P N teach n / total P N teach else 0
  p_nonneg n := div_nonneg (weight_nonneg ..) (total_pos ..).le
  yq_nonneg n := by
    split_ifs; exacts [le_rfl, div_nonneg (weight_nonneg ..) (total_pos ..).le]
  yt_nonneg n := by
    split_ifs; exacts [div_nonneg (weight_nonneg ..) (total_pos ..).le, le_rfl]
  sum_one := by rw [← sum_div]; exact div_self (total_pos ..).ne'
  busy n _ := by split_ifs <;> simp
  balance n hn := by
    have hw : weight P N teach (n + 1) * rate P teach (n + 1)
        = P.lam * ((N : ℝ) - n) * weight P N teach n := by
      conv_lhs => unfold weight
      rw [ite_eq_left hn, div_mul_cancel₀ _ (rate_pos ..).ne']
    rw [← mul_div_assoc, ← hw]
    unfold rate
    split_ifs <;> ring

lemma ofRule_p_pos {n : ℕ} (hn : n ≤ N) : 0 < (ofRule P N teach).p n :=
  div_pos (weight_pos P N teach hn) (total_pos ..)

/-- Teach at every repair. -/
noncomputable def alwaysTeach : Occ P N := ofRule P N fun _ => true
/-- Make only quick repairs. -/
noncomputable def neverTeach : Occ P N := ofRule P N fun _ => false

end Rule

/-! ### Closed form of the relative values -/

/-- `x_n = 1 - B(N, A) / B(N - n, A)`, equation (A.5) of the paper. -/
noncomputable def xval (N : ℕ) (A : ℝ) (n : ℕ) : ℝ := 1 - erlangB N A / erlangB (N - n) A

lemma xval_zero {A : ℝ} (hA : 0 < A) (N : ℕ) : xval N A 0 = 0 := by
  simp [xval, div_self (erlangB_pos hA N).ne']

lemma xval_self (N : ℕ) (A : ℝ) : xval N A N = 1 - erlangB N A := by simp [xval]

lemma xval_strictMono {A : ℝ} (hA : 0 < A) {N m n : ℕ} (hmn : m < n) (hn : n ≤ N) :
    xval N A m < xval N A n := by
  unfold xval
  have := erlangB_strictAnti hA (show N - n < N - m by omega)
  have h1 := div_lt_div_of_pos_left (erlangB_pos hA N) (erlangB_pos hA (N - m)) this
  linarith

lemma xval_pos {A : ℝ} (hA : 0 < A) {N n : ℕ} (h : 1 ≤ n) (hn : n ≤ N) : 0 < xval N A n := by
  have := xval_strictMono hA (show 0 < n by omega) hn
  rwa [xval_zero hA] at this

/-- The recursion satisfied by `x_n`. -/
lemma xval_rec {A : ℝ} (hA : 0 < A) {N n : ℕ} (hn : n < N) :
    ((N : ℝ) - n) * (1 - xval N A (n + 1)) + A * xval N A n = A * (1 - erlangB N A) := by
  obtain ⟨j, rfl⟩ : ∃ j, N = n + 1 + j := ⟨N - (n + 1), by omega⟩
  unfold xval
  rw [show n + 1 + j - (n + 1) = j by omega, show n + 1 + j - n = j + 1 by omega,
    erlangB_succ hA j]
  have := erlangB_pos hA j
  push_cast
  field_simp
  ring

/-- `x_1 = 1 - A (1 - B) / N`. -/
lemma xval_one {A : ℝ} (hA : 0 < A) {N : ℕ} (hN : 1 ≤ N) :
    xval N A 1 = 1 - A * (1 - erlangB N A) / N := by
  have h := xval_rec hA (show 0 < N by omega)
  rw [xval_zero hA] at h
  have : (0 : ℝ) < N := by exact_mod_cast hN
  push_cast at h
  field_simp
  linarith

/-- The evaluation equations hold for repair rate `mu` and value `c = W + 1/λ`. -/
lemma eval_eqs {lam mu W : ℝ} (hl : 0 < lam) (hmu : 0 < mu) (N : ℕ) :
    let A := mu / lam
    let D : ℕ → ℝ := fun n => (W + 1 / lam) * xval N A n - W
    let G := (1 + lam * W) * (A * (1 - erlangB N A))
    G = (N : ℝ) - N * lam * D 1 ∧
    ∀ n < N, G = ((N : ℝ) - (n + 1 : ℕ)) - ((N : ℝ) - (n + 1 : ℕ)) * lam * D (n + 2)
      + mu * (W + D (n + 1)) := by
  intro A D G
  have hA : 0 < A := div_pos hmu hl
  have hmuA : mu = A * lam := by simp only [A]; field_simp
  have hD : ∀ n, lam * D n = (1 + lam * W) * xval N A n - lam * W := by
    intro n; simp only [D]; field_simp; ring
  have hD' : ∀ n, mu * (W + D n) = A * ((1 + lam * W) * xval N A n) := by
    intro n; rw [hmuA]; linear_combination A * hD n
  constructor
  · rcases Nat.eq_zero_or_pos N with rfl | hN
    · simp [G]
    · have h := xval_rec hA hN
      rw [xval_zero hA] at h
      push_cast at h
      simp only [G]
      linear_combination (-(1 + lam * W)) * h + (N : ℝ) * hD 1
  · intro n hn
    rw [hD' (n + 1)]
    rcases Nat.lt_or_ge (n + 1) N with h1 | h1
    · have h := xval_rec hA h1
      simp only [G]
      linear_combination (-(1 + lam * W)) * h + ((N : ℝ) - (n + 1 : ℕ)) * hD (n + 2)
    · obtain rfl : n + 1 = N := by omega
      rw [xval_self]; simp only [G]; ring

section Main
variable (P : Rates) (N : ℕ) (W : ℝ)

/-- Losses `Δ_n` when the operator always teaches. -/
noncomputable def Dt (n : ℕ) : ℝ := (W + 1 / P.lam) * xval N P.At n - W
/-- Losses `Δ_n` when the operator never teaches. -/
noncomputable def Dq (n : ℕ) : ℝ := 1 / P.lam * xval N P.Aq n

lemma value_teach (o : Occ P N) :
    o.value W = (1 + P.lam * W) * (P.At * (1 - erlangB N P.At))
      + ∑ n ∈ range N, (o.yq (n + 1) * (P.muQ * Dt P N W (n + 1))
      + o.yt (n + 1) * (P.muT * (W + Dt P N W (n + 1)))
      - o.p (n + 1) * (P.muT * (W + Dt P N W (n + 1)))) := by
  obtain ⟨h0, h1⟩ := eval_eqs (W := W) P.lam_pos P.muT_pos N
  exact o.value_eq W _ (Dt P N W) (fun n => P.muT * (W + Dt P N W n)) h0 h1

lemma value_quick (o : Occ P N) :
    o.value W = P.Aq * (1 - erlangB N P.Aq)
      + ∑ n ∈ range N, (o.yq (n + 1) * (P.muQ * Dq P N (n + 1))
      + o.yt (n + 1) * (P.muT * (W + Dq P N (n + 1)))
      - o.p (n + 1) * (P.muQ * Dq P N (n + 1))) := by
  obtain ⟨h0, h1⟩ := eval_eqs (W := 0) P.lam_pos P.muQ_pos N
  simp only [mul_zero, add_zero, one_mul, zero_add, sub_zero] at h0 h1
  exact o.value_eq W _ (Dq P N) (fun n => P.muQ * Dq P N n) h0 h1

/-- Always teaching earns `(1 + w) A_t (1 - B_t)`. -/
theorem value_alwaysTeach :
    (alwaysTeach P N).value W = (1 + P.lam * W) * (P.At * (1 - erlangB N P.At)) := by
  rw [value_teach, add_eq_left]
  exact sum_eq_zero fun n _ => by simp [alwaysTeach, ofRule]

/-- Never teaching earns `A_q (1 - B_q)`. -/
theorem value_neverTeach :
    (neverTeach P N).value W = P.Aq * (1 - erlangB N P.Aq) := by
  rw [value_quick, add_eq_left]
  exact sum_eq_zero fun n _ => by simp [neverTeach, ofRule]

variable {P N W}

lemma Dt_add (n : ℕ) : W + Dt P N W n = (W + 1 / P.lam) * xval N P.At n := by
  unfold Dt; ring

lemma isOptimal_teach_iff (hN : 1 ≤ N) (hW : 0 ≤ W) :
    (alwaysTeach P N).IsOptimal W ↔ P.muQ * Dt P N W N ≤ P.muT * (W + Dt P N W N) := by
  have hc : 0 < W + 1 / P.lam := by have := P.lam_pos; positivity
  constructor
  · intro hopt
    by_contra hlt
    push Not at hlt
    -- switch to a quick repair when all robots are broken
    have hv := hopt (ofRule P N fun n => decide (n ≠ N))
    rw [value_alwaysTeach, value_teach] at hv
    obtain ⟨M, rfl⟩ : ∃ M, N = M + 1 := ⟨N - 1, by omega⟩
    rw [sum_range_succ, sum_eq_zero (fun n hn => by
      have : n ≠ M := (mem_range.mp hn).ne
      simp [ofRule, this])] at hv
    have hp := ofRule_p_pos P (M + 1) (fun n => decide (n ≠ M + 1)) le_rfl
    have hy : (ofRule P (M + 1) fun n => decide (n ≠ M + 1)).yq (M + 1)
        = (ofRule P (M + 1) fun n => decide (n ≠ M + 1)).p (M + 1) := by simp [ofRule]
    have hy' : (ofRule P (M + 1) fun n => decide (n ≠ M + 1)).yt (M + 1) = 0 := by
      simp [ofRule]
    rw [hy, hy'] at hv
    have := mul_lt_mul_of_pos_left hlt hp
    linarith
  · intro hle o
    rw [value_alwaysTeach, value_teach, add_le_iff_nonpos_right]
    refine sum_nonpos fun n hn => ?_
    have hn := mem_range.mp hn
    have hx := xval_pos P.At_pos (show 1 ≤ n + 1 by omega) (show n + 1 ≤ N by omega)
    have hmono : xval N P.At (n + 1) ≤ xval N P.At N := by
      rcases Nat.lt_or_ge (n + 1) N with h | h
      · exact (xval_strictMono P.At_pos h le_rfl).le
      · rw [show n + 1 = N by omega]
    have hpsi : 0 ≤ P.muT * (W + Dt P N W (n + 1)) := by
      rw [Dt_add]; have := P.muT_pos; positivity
    have hq : P.muQ * Dt P N W (n + 1) ≤ P.muT * (W + Dt P N W (n + 1)) := by
      have hd : Dt P N W (n + 1) ≤ Dt P N W N := by
        unfold Dt; have := mul_le_mul_of_nonneg_left hmono hc.le; linarith
      have := mul_le_mul_of_nonneg_left hd (sub_nonneg.mpr P.muT_lt.le)
      linarith
    have h1 := mul_le_mul_of_nonneg_left hq (o.yq_nonneg (n + 1))
    have h2 := mul_le_mul_of_nonneg_right (o.busy n hn) hpsi
    linarith

lemma isOptimal_quick_iff (hN : 1 ≤ N) :
    (neverTeach P N).IsOptimal W ↔ P.muT * (W + Dq P N 1) ≤ P.muQ * Dq P N 1 := by
  have hl : 0 < 1 / P.lam := by have := P.lam_pos; positivity
  constructor
  · intro hopt
    by_contra hlt
    push Not at hlt
    -- teach when exactly one robot is broken
    have hv := hopt (ofRule P N fun n => decide (n = 1))
    rw [value_neverTeach, value_quick] at hv
    obtain ⟨M, rfl⟩ : ∃ M, N = M + 1 := ⟨N - 1, by omega⟩
    rw [sum_range_succ', sum_eq_zero (fun n _ => by simp [ofRule])] at hv
    have hp := ofRule_p_pos P (M + 1) (fun n => decide (n = 1)) (show 1 ≤ M + 1 by omega)
    have hy : (ofRule P (M + 1) fun n => decide (n = 1)).yt (0 + 1)
        = (ofRule P (M + 1) fun n => decide (n = 1)).p 1 := by simp [ofRule]
    have hy' : (ofRule P (M + 1) fun n => decide (n = 1)).yq (0 + 1) = 0 := by
      simp [ofRule]
    rw [hy, hy'] at hv
    have := mul_lt_mul_of_pos_left hlt hp
    simp only [zero_add] at hv
    linarith
  · intro hle o
    rw [value_neverTeach, value_quick, add_le_iff_nonpos_right]
    refine sum_nonpos fun n hn => ?_
    have hn := mem_range.mp hn
    have hx := xval_pos P.Aq_pos (show 1 ≤ n + 1 by omega) (show n + 1 ≤ N by omega)
    have hmono : xval N P.Aq 1 ≤ xval N P.Aq (n + 1) := by
      rcases Nat.eq_zero_or_pos n with rfl | h
      · simp
      · exact (xval_strictMono P.Aq_pos (show 1 < n + 1 by omega) (by omega)).le
    have hpsi : 0 ≤ P.muQ * Dq P N (n + 1) := by
      unfold Dq; have := P.muQ_pos; positivity
    have hq : P.muT * (W + Dq P N (n + 1)) ≤ P.muQ * Dq P N (n + 1) := by
      have hd : Dq P N 1 ≤ Dq P N (n + 1) := by
        unfold Dq; exact mul_le_mul_of_nonneg_left hmono hl.le
      have := mul_le_mul_of_nonneg_left hd (sub_nonneg.mpr P.muT_lt.le)
      linarith
    have h1 := mul_le_mul_of_nonneg_left hq (o.yt_nonneg (n + 1))
    have h2 := mul_le_mul_of_nonneg_right (o.busy n hn) hpsi
    linarith

/-- Upper limit `w̄(N)`: always teaching is optimal from here on. -/
noncomputable def wUpper (P : Rates) (N : ℕ) : ℝ :=
  (P.q - 1) * (1 - erlangB N P.At) / (1 + (P.q - 1) * erlangB N P.At)
/-- Lower limit `w̲(N)`: never teaching is optimal up to here. -/
noncomputable def wLower (P : Rates) (N : ℕ) : ℝ :=
  (P.q - 1) * (1 - P.Aq * (1 - erlangB N P.Aq) / N)

/-- **Proposition 2(i).** Teaching at every repair is optimal iff `w ≥ w̄(N)`, `w = λ W`. -/
theorem alwaysTeach_optimal_iff (hN : 1 ≤ N) (hW : 0 ≤ W) :
    (alwaysTeach P N).IsOptimal W ↔ wUpper P N ≤ P.lam * W := by
  rw [isOptimal_teach_iff hN hW]
  unfold wUpper Dt
  rw [xval_self]
  have hB := erlangB_pos P.At_pos N
  set B := erlangB N P.At
  have hl := P.lam_pos
  have hm := P.muT_pos
  have hq : P.muQ = P.q * P.muT := by unfold Rates.q; field_simp
  have hq1 := P.one_lt_q
  have hden : 0 < 1 + (P.q - 1) * B := by
    have : 0 < (P.q - 1) * B := mul_pos (by linarith) hB
    linarith
  rw [div_le_iff₀ hden, hq]
  have e : P.lam * (P.muT * (W + ((W + 1 / P.lam) * (1 - B) - W))
        - P.q * P.muT * ((W + 1 / P.lam) * (1 - B) - W))
      = P.muT * (P.lam * W * (1 + (P.q - 1) * B) - (P.q - 1) * (1 - B)) := by
    field_simp; ring
  constructor
  · intro h
    have h1 := mul_nonneg hl.le (sub_nonneg.mpr h)
    rw [e] at h1
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right h1 hm)
  · intro h
    have h1 := mul_nonneg hm.le (sub_nonneg.mpr h)
    rw [← e] at h1
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right h1 hl)

/-- **Proposition 2(ii).** Never teaching is optimal iff `w ≤ w̲(N)`. -/
theorem neverTeach_optimal_iff (hN : 1 ≤ N) :
    (neverTeach P N).IsOptimal W ↔ P.lam * W ≤ wLower P N := by
  rw [isOptimal_quick_iff hN]
  unfold wLower Dq
  rw [← xval_one P.Aq_pos hN]
  set x := xval N P.Aq 1
  have hl := P.lam_pos
  have hm := P.muT_pos
  have hq : P.muQ = P.q * P.muT := by unfold Rates.q; field_simp
  rw [hq]
  have e : P.lam * (P.q * P.muT * (1 / P.lam * x) - P.muT * (W + 1 / P.lam * x))
      = P.muT * ((P.q - 1) * x - P.lam * W) := by field_simp; ring
  constructor
  · intro h
    have h1 := mul_nonneg hl.le (sub_nonneg.mpr h)
    rw [e] at h1
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right h1 hm)
  · intro h
    have h1 := mul_nonneg hm.le (sub_nonneg.mpr h)
    rw [← e] at h1
    exact sub_nonneg.mp (nonneg_of_mul_nonneg_right h1 hl)

/-- The remark after Proposition 2: `w̄(N) < q - 1`. -/
theorem wUpper_lt (P : Rates) (N : ℕ) : wUpper P N < P.q - 1 := by
  unfold wUpper
  have hB := erlangB_pos P.At_pos N
  have hq1 : 0 < P.q - 1 := by linarith [P.one_lt_q]
  have : 0 < (P.q - 1) * erlangB N P.At := mul_pos hq1 hB
  rw [div_lt_iff₀ (by linarith)]
  exact mul_lt_mul_of_pos_left (by linarith) hq1

end Main

end RobotStaffing
