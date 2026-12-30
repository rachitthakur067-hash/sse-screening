import os, sys, time, warnings
import numpy as np
from ase import units
from ase.md.bussi import Bussi
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from mace.calculators import mace_mp
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor
from src.stability import relax
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

formula, T = sys.argv[1], int(sys.argv[2])
total = 20 * (int(sys.argv[3]) if len(sys.argv) > 3 else 100)   # frames
cif, ckpt = f"results/{formula}_doped.cif", f"runs/{formula}_{T}_long.npz"

# build the doped cell once, so every temperature uses the same one
if not os.path.exists(cif):
    import pandas as pd
    table = pd.read_csv("results/substituted.csv").set_index("formula")
    s = Structure.from_file(f"results/{table.loc[formula, 'name']}.cif")
    s.make_supercell([int(np.ceil(10 / s.lattice.d_hkl(h)))
                      for h in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    li = [i for i, x in enumerate(s) if x.specie.symbol == "Li"]
    n = max(1, len(li) // 16)
    picked = np.random.default_rng(0).choice(li, 2 * n, replace=False)
    for i in picked[:n]:
        s.replace(int(i), "Mg")
    s.remove_sites([int(i) for i in picked[n:]])
    relax(s)[0].to(filename=cif)

atoms = AseAtomsAdaptor.get_atoms(Structure.from_file(cif))
atoms.calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float32")

if os.path.exists(ckpt):                      # resume a stopped run
    old = np.load(ckpt)
    frames = list(old["pos"])
    atoms.set_positions(frames[-1])
    atoms.set_momenta(old["momenta"])
    fresh = False
else:
    MaxwellBoltzmannDistribution(atoms, temperature_K=T,
                                 rng=np.random.default_rng(T))
    Stationary(atoms)
    fresh = True

dyn = Bussi(atoms, timestep=2 * units.fs, temperature_K=T, taut=100 * units.fs)
if fresh:
    dyn.run(2500)                             # 5 ps warm-up
    frames = [atoms.get_positions()]

start, done0 = time.time(), len(frames)
while len(frames) <= total:
    dyn.run(25)
    frames.append(atoms.get_positions())
    if (len(frames) - 1) % 100 == 0:
        np.savez(ckpt, pos=np.array(frames), momenta=atoms.get_momenta())
        rate = (time.time() - start) / (len(frames) - done0)
        print(f"{(len(frames) - 1) * 100 // total}% done, about "
              f"{rate * (total + 1 - len(frames)) / 60:.0f} min left", flush=True)

pos = np.array(frames)
mob = atoms.numbers == 3
pos = pos - pos[:, ~mob].mean(axis=1, keepdims=True)

def msd(x, lag):
    return ((x[lag:] - x[:-lag]) ** 2).sum(-1).mean()

lags = np.arange(200, 1001, 5)                # 10 to 50 ps
t = lags * 0.05
curve = np.array([msd(pos[:, mob], l) for l in lags])
D = np.polyfit(t, curve, 1)[0] / 6 * 1e-4
exponent = np.polyfit(np.log(t), np.log(curve), 1)[0]
print(f"{formula} {T} K: D = {D:.2e}, exponent = {exponent:.2f}, "
      f"Li MSD = {curve[-1]:.1f}, frame MSD = {msd(pos[:, ~mob], 1000):.2f}")

blocks = [np.polyfit(t, [msd(b[:, mob], l) for l in lags], 1)[0] / 6 * 1e-4
          for b in np.array_split(pos, 3)]
print("D in three blocks:", ["%.2e" % b for b in blocks])