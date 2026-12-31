# 🔋 Hunting for solid electrolytes on a laptop GPU

**Can machine learning help find materials that let lithium through but keep electrons out?**
This project searches for them using one RTX 4060 Laptop GPU (8 GB). By Rachit Thakur.

![Screening funnel](figures/funnel.gif)

> **TL;DR:** 5,154 materials went in. One lead came out: Mg-doped, Li-deficient **Li2ZnBr4**, where Li diffuses at 700–800 K in simulation. Its activation energy is still unknown.

## 🧩 The puzzle

Many batteries use a flammable liquid to carry lithium ions. A solid electrolyte could replace it, but it has a tough job:

| It must | How we check |
|---|---|
| Let Li⁺ move | Molecular dynamics |
| Block electrons | Band gap of at least 2 eV |
| Hold together | Energy above the convex hull |
| Tolerate the electrodes | Voltage window |

## 🗺️ The route

```mermaid
flowchart TD
    A[Materials Project query] --> B[Chemistry and size filters]
    B --> C[Swap elements]
    C --> D{Insulator?<br/>XGBoost}
    D -->|yes| E{Stable?<br/>MACE hull}
    E -->|yes| F[Voltage window]
    F --> G{Li moves?<br/>MD}
    G -->|barely| H[Add vacancies]
    H --> I[Long MD and doped stability]
```

## 🧪 Chapter 1: Can we trust the tools?

**The insulator classifier** learned from 30,274 Li and Na compounds, tested on chemical systems it had not seen.

| Metric | Score | Plain meaning |
|---|---|---|
| Base rate | 0.31 | Share of insulators |
| PR-AUC | 0.86 | Ranks insulators far better than chance (0.31) |
| MCC | 0.69 | Good yes/no calls, not perfect |

**MACE**, a machine-learned potential, was compared with DFT hull energies. Mean error: **0.006 eV/atom** on 10 materials. A small test, and MACE was trained on related data.

![MACE against DFT](figures/parity.png)

## ⚗️ Chapter 2: Playing element swap

We swapped chemical cousins (Cl→Br, Ge→Si and others). From a batch of 30 new structures, **15** were predicted insulating and near-stable. Then came the voltage test.

![Stability windows](figures/windows.png)

These are rough thermodynamic estimates from MACE energies. LiGaBr3 has almost no window.

## 🐢 Chapter 3: The lithium that wouldn't move

Four picks were heated to 700 K. They just jiggled. The reference, Li10GeP2S12, hopped happily.

Our guess: **no empty seats**. So we removed some Li and added Mg²⁺ (or P⁵⁺ in LiTaSiO5) to keep the charge balanced.

![How vacancy hopping works](figures/hopping_cartoon.gif)

*A cartoon of the idea, not simulation data.*

![Effect of vacancies](figures/vacancy_effect.png)

Li2ZnBr4 woke up (0.87 → 2.93 Å²). LiTaSiO5 showed no clear diffusion.

## 🔥 Chapter 4: The long run

300 ps at each of three temperatures:

| T (K) | D (cm²/s) | MSD exponent | Li MSD (Å²) | Diffusive? |
|---|---|---|---|---|
| 600 | 1.38e-6 | 0.67 | 5.1 | ❌ |
| 700 | 5.44e-6 | 0.89 | 17.2 | ✅ |
| 800 | 7.90e-6 | 0.88 | 25.1 | ✅ |

![Diffusivity against temperature](figures/d_vs_t.png)

The grey dots are the plot twist: pieces of the same run disagree by up to about 3×. Two usable temperatures give Ea ≈ 0.18 ± 0.18 eV, which is **not a measurement**, so we draw no line and quote no room-temperature conductivity.

![Real MSD curves](figures/msd_real.png)

![Real Li motion](figures/li_motion_real.gif)

**Is the doped crystal still reasonable?** Its hull energy is **0.019 eV/atom**, under our 0.05 cutoff.

## ⚠️ What this does not show

- No DFT or experimental confirmation.
- Li2ZnBr4 is already listed in Materials Project; it is not a new compound.
- The undoped window is about 1.76–3.14 V, so it is not predicted stable against Li metal.
- The real compound may melt below the simulated temperatures. Check the literature.
- Only one Mg and vacancy arrangement was tested.
- Li3YCl6 was not found in the database query, so that family is missing.

## ▶️ Run it yourself

```powershell
pip install mp-api pymatgen ase mace-torch matminer xgboost scikit-learn pandas matplotlib pillow
$env:MP_API_KEY="your_key"
py scripts/check_setup.py
py src/query.py
py src/gap_model.py
py -m scripts.check_hull
py -m src.substitute
py -m scripts.window
py -m scripts.md_triage
py -m scripts.md_doped Li2ZnBr4
py -m scripts.md_long Li2ZnBr4 700 300   # also 600 and 800; many hours each
py -m scripts.check_doped
py -m scripts.make_real_figures
```

Install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org)).

## 📁 Map of the repo

```text
src/       query, classifier, stability, substitution, voltage window
scripts/   checks, molecular dynamics, figures
results/   tables and structures
figures/   plots and animations
PROJECT_NOTEBOOK.md   the full diary, bugs included
```

## 🚀 Next quests

- [ ] Independent repeat runs and a 750 K point
- [ ] DFT check of the doped structure
- [ ] Other doping levels and arrangements
