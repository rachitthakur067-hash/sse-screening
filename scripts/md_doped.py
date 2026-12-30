import sys, os, warnings
import numpy as np, pandas as pd
from ase import units
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace.calculators import mace_mp
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from src.stability import relax
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

formula, T = sys.argv[1], 700
table = pd.read_csv("results/substituted.csv").set_index("formula")
s = Structure.from_file(f"results/{table.loc[formula, 'name']}.cif")
s.make_supercell([int(np.ceil(10 / s.lattice.d_hkl(h)))
                  for h in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])

# make about 1 vacancy per 16 Li sites
rng = np.random.default_rng(0)
li = [i for i, x in enumerate(s) if x.specie.symbol == "Li"]
n = max(1, len(li) // 16)
if formula == "LiTaSiO5":
    si = [i for i, x in enumerate(s) if x.specie.symbol == "Si"]
    for i in rng.choice(si, n, replace=False):
        s.replace(int(i), "P")
    gone = rng.choice(li, n, replace=False)
else:
    picked = rng.choice(li, 2 * n, replace=False)
    for i in picked[:n]:
        s.replace(int(i), "Mg")
    gone = picked[n:]
s.remove_sites([int(i) for i in gone])
print(s.composition, "| vacancies:", n)

s = relax(s)[0]
atoms = AseAtomsAdaptor.get_atoms(s)
atoms.calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float32")
MaxwellBoltzmannDistribution(atoms, temperature_K=T, rng=rng)
Stationary(atoms)
dyn = Bussi(atoms, timestep=2 * units.fs, temperature_K=T, taut=100 * units.fs)
dyn.run(1000)

frames = [atoms.get_positions()]
for i in range(1, 401):
    dyn.run(25)
    frames.append(atoms.get_positions())
    if i % 20 == 0:
        print(f"{i // 4}% done", flush=True)
        np.save(f"runs/{formula}_doped_{T}.npy", np.array(frames))

pos = np.array(frames)
mob = atoms.numbers == 3
pos = pos - pos[:, ~mob].mean(axis=1, keepdims=True)

def msd(x, lag):
    return ((x[lag:] - x[:-lag]) ** 2).sum(-1).mean()

lags = np.arange(40, 200)
curve = np.array([msd(pos[:, mob], l) for l in lags])
D = np.polyfit(lags * 0.05, curve, 1)[0] / 6 * 1e-4
print(f"{formula}: D = {D:.2e} cm2/s, Li MSD = {curve[-1]:.2f}, "
      f"frame MSD = {msd(pos[:, ~mob], 199):.2f}")