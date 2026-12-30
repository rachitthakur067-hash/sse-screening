import pickle, time, warnings
import numpy as np, pandas as pd
from ase import units
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace.calculators import mace_mp
from pymatgen.core import Structure, Composition
from pymatgen.io.ase import AseAtomsAdaptor
from src.stability import relax
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

T, PICKS = 700, ["LiTaSiO5", "Li2ZnBr4", "NaLi4Br5", "CsLi3Br4"]

# 1. collect structures: the reference first, then our picks
data = pickle.load(open("data/candidates.pkl", "rb"))
ref = Composition("Li10GeP2S12").reduced_formula
lgps = min((r for r in data.values()
            if Composition(r["formula"]).reduced_formula == ref),
           key=lambda r: r["e_hull"])
structures = {"Li10GeP2S12": lgps["structure"]}
table = pd.read_csv("results/substituted.csv").set_index("formula")
for f in PICKS:
    structures[f] = Structure.from_file(f"results/{table.loc[f, 'name']}.cif")

# 2. relax everything before loading the faster MD model
structures = {f: relax(s)[0] for f, s in structures.items()}
calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float32")

def msd(x, lag):
    return ((x[lag:] - x[:-lag]) ** 2).sum(-1).mean()

rows = []
for name, s in structures.items():
    # 3. enlarge the cell to at least 10 Å in each direction
    s.make_supercell([int(np.ceil(10 / s.lattice.d_hkl(h)))
                      for h in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    atoms = AseAtomsAdaptor.get_atoms(s)
    atoms.calc = calc
    MaxwellBoltzmannDistribution(atoms, temperature_K=T,
                                 rng=np.random.default_rng(0))
    Stationary(atoms)
    dyn = Bussi(atoms, timestep=2 * units.fs, temperature_K=T,
                taut=100 * units.fs)
    dyn.run(1000)                          # 2 ps warm-up

    frames, start = [atoms.get_positions()], time.time()
    for i in range(1, 401):                # 20 ps, one frame per 50 fs
        dyn.run(25)
        frames.append(atoms.get_positions())
        if i % 40 == 0:
            left = (time.time() - start) / i * (400 - i) / 60
            print(f"{name}: {i // 4}% done, about {left:.0f} min left", flush=True)

    # 4. measure how far atoms travel
    pos = np.array(frames)
    np.save(f"runs/{name}_{T}.npy", pos)
    li = atoms.numbers == 3
    pos = pos - pos[:, ~li].mean(axis=1, keepdims=True)
    lags = np.arange(40, 200)              # 2 to 10 ps
    curve = np.array([msd(pos[:, li], l) for l in lags])
    slope = np.polyfit(lags * 0.05, curve, 1)[0]
    rows.append(dict(material=name, atoms=len(atoms),
                     D_cm2_s=slope / 6 * 1e-4,
                     Li_MSD=curve[-1],
                     frame_MSD=msd(pos[:, ~li], 199)))
    pd.DataFrame(rows).to_csv("results/md_triage.csv", index=False)

print(pd.DataFrame(rows).to_string(index=False))