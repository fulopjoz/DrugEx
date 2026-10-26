# EGCG ligand-based shape-matching RL

Reinforcement learning on a **Papyrus pretrained SMILES-RNN**, rewarded for 3D
shape + colour similarity to a single **EGCG** conformer and for synthetic
accessibility. No supervised fine-tuning, no scaffold constraint, RDKit backend,
`ParetoCrowdingDistance`. Adapted from `../rocs_rl_tutorial.ipynb`.

---

## Files

| File | What it is |
|---|---|
| **`egcg_final.ipynb`** | **Best configuration.** Every parameter set from a measurement. Run at ε=0.1. |
| `egcg_rocs_minimal.ipynb` | Minimal adaptation of the ROCS tutorial — 8 changes, the tutorial's own settings |
| `egcg_rl.ipynb` | Instrumented version (6 gates, provenance hashes, 10,000-molecule arms) |
| `config_egcg.py` · `build_reference.py` · `_figstyle.py` | Parameters · EGCG reference builder · figure style |
| `submit_final.sh` · `submit_minimal.sh` · `submit_egcg_rl.sh` | PBS scripts (32 cores) |
| `*_executed.html` | Executed notebooks with outputs — readable without running anything |
| `RESULTS.md` | Full write-up: all five runs, CPU benchmark, scoring semantics |

| Directory | Contents |
|---|---|
| `final_out/eps{0.1,0.2,0.4}/` | Epsilon sweep: executed notebooks, comparisons, enrichment, figures |
| `runs/` · `runs_v2_60epochs/` · `runs_v1_20epochs/` | Archived earlier runs (v3, v2, v1) |
| `bench/` | CPU scaling benchmark |

Model checkpoints (`*.pkg`, 22 MB each) are excluded; everything else is versioned.

---

## Results

Five production runs, 1,000–10,000 molecules per arm, **single seed**.

| Run | Config | Δ median combo | Uniqueness | Heavy atoms |
|---|---|---|---|---|
| v1 | 20×256 | **−0.006** ✗ | 0.861 | 27 → 18 |
| v2 | 60×512 | +0.065 | **0.226** ✗ | 27 → 20 |
| v3 | ε fixed | +0.026 | 0.933 | 27 → 20 |
| minimal | 50×500 | +0.027 | 0.967 | — |
| **final, ε=0.1** | **SA capped** | **+0.1425** | **0.982** | **27 → 29** |

### Epsilon sweep — final configuration, matched seed

| | before | **ε=0.1** | ε=0.2 | ε=0.4 |
|---|---|---|---|---|
| Median TanimotoCombo | 0.638 | **0.781** | 0.700 | 0.674 |
| 95% CI on Δ | — | **[+0.132, +0.152]** | [+0.053, +0.071] | [+0.027, +0.045] |
| p90 | 0.742 | **0.877** | 0.811 | 0.779 |
| Uniqueness | 1.000 | 0.982 | 1.000 | 0.999 |
| Median MW | 387.6 | **403.9** | 377.8 | 370.4 |
| Enrichment @0.85 | — | **19.4×** | 3.9× | 1.4× |

---

## Main findings

**1. ε = 0.1 is best, and the ordering is monotonic.** Shape gain falls as
epsilon rises (+0.1425 → +0.0619 → +0.0359): more tokens drawn from the frozen
prior weaken the policy-gradient signal. The diversity cost expected at low
epsilon **did not appear** — uniqueness stayed ≥0.98 in every arm. ε=0 collapses
(v2), so the optimum lies in (0, 0.1]; below 0.1 is untested.

**2. Capping the SA reward reversed the size drift.** `SmoothClippedScore` is an
asymptotic logistic paying for ever-lower SAscore without limit (0.881 at raw
3.0, 0.998 at 1.0). v3's reinforced median was 2.069 — still being paid to
shrink. `ClippedScore` (flat below 3.0) moved molecules **toward** EGCG's size
(27 → 29 heavy atoms, MW 388 → 404) instead of away (v3: 27 → 20, 384 → 266).

**3. `epsilon` was silently inert in v1 and v2.** Both passed `mutate=agent` —
the same object — so exploration drew from the network RL was collapsing. On
v2's final checkpoint, uniqueness stayed 0.53 at *every* epsilon from 0 to 0.6;
with a separate frozen prior the same sweep gave 0.53 → 0.93. This fully
explains v2's mode collapse.

**4. v1's negative result was an artefact of a starved budget.** 20×256 was a 5×
reduction of the tutorial's own 50×500. At the tutorial's budget the effect is
clear — a short-run negative was not trustworthy here.

**5. TanimotoCombo's 0–2 range is not achievable.** The reference scored against
*itself in the same pose* gives 2.000; regenerate its conformers and it falls to
**1.260** (shape 1.00 → 0.87, colour 1.00 → **0.39**). Query conformers are built
independently of the reference pose, so colour — which needs pharmacophore points
to coincide in space — collapses while shape survives. Scores are therefore also
reported as a fraction of the 1.26 ceiling.

**6. No winner's curse.** Top-20 and random-20 unique molecules re-scored with a
different conformer seed and 60 conformers show no loss (ε=0.1 top:
0.934 → 0.938). The high scores are properties of the molecules.

---

## Limitations

- **Single seed** per configuration; between-run variance unmeasured.
- **One reference conformer.** Results describe molecules matching *that pose*
  of EGCG, not EGCG in general.
- **Colour is a weak channel** (self-score 0.39 against shape's 0.87); the shape
  component is the trustworthy one.
- **Reward and evaluation share a scorer.** The shape gain is not independent
  validation, and no binding or activity claim follows from it.
- Attribution between the SA cap and epsilon is **approximate** — both changed
  between v3 and the final run, and the budgets differ.

---

## Running it

```bash
export PYTHONPATH=/home/fulopj/drx-run/DrugEx/.worktrees/egcg
cd tutorial/advanced/rocs/egcg

qsub -v EGCG_EPSILON=0.1 submit_final.sh    # best configuration, ~10 h
qsub submit_minimal.sh                      # minimal tutorial version, ~10 h
```

**Use 16–32 cores, not more.** Measured with 190 allocated: scoring 64 molecules
at `n_jobs` 16 / 64 / 190 took 172.5 / 170.6 / 171.7 s. Conformer generation runs
serially across molecules and is ~86% of the runtime; only alignment uses the pool.

Three traps worth knowing:

1. **`num_threads` and `n_jobs` do not multiply** — `genConformers` completes
   before the alignment pool exists. Setting `num_threads=1` as a guard pinned a
   190-core job to one core.
2. **`generate(evaluator=env)` returns neither `Valid` nor `Desired`** — only the
   scorer keys. Generate with `evaluator=None`, then call `env.getScores()`.
3. **`fit()` defaults leak the threshold into training** via
   `criteria='desired_ratio'`, `reload_interval` and `patience`. Pin all three and
   evaluate the final-epoch weights, not the monitor's checkpoint.
