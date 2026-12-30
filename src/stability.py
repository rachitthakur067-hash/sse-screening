import os, json
from functools import lru_cache
from ase.filters import FrechetCellFilter
from ase.optimize import FIRE
from mace.calculators import mace_mp
from mp_api.client import MPRester
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry
import warnings
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

calc = mace_mp(model="medium-mpa-0", device="cuda", default_dtype="float64")
CACHE = "data/mace_energies.json"
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}

def relax(structure):
    atoms = AseAtomsAdaptor.get_atoms(structure)
    atoms.calc = calc
    opt = FIRE(FrechetCellFilter(atoms), logfile=None)
    converged = opt.run(fmax=0.02, steps=500)
    energy = atoms.get_potential_energy()
    return AseAtomsAdaptor.get_structure(atoms), energy, converged

@lru_cache(maxsize=None)
def competing(chemsys):
    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        entries = mpr.get_entries_in_chemsys(
            chemsys, additional_criteria={"thermo_types": ["GGA_GGA+U"]})
    dft = PhaseDiagram(entries)
    out = []
    best = {}
    for e in sorted(entries, key=dft.get_e_above_hull):
        if dft.get_e_above_hull(e) <= 0.03:
            best.setdefault(e.composition.reduced_formula, []).append(e)
    rivals = [e for group in best.values() for e in group[:3]]
    for i, e in enumerate(rivals, 1):
        print(f"{chemsys}: rival {i}/{len(rivals)} {e.composition.reduced_formula}",
              flush=True)
        key = str(e.entry_id)
        if key not in cache:
            _, energy, ok = relax(e.structure)
            if not ok:
                print("warning: not converged:", key)
            cache[key] = energy
            with open(CACHE, "w") as f:
                json.dump(cache, f)
        out.append(PDEntry(e.composition, cache[key]))
    return out

def ml_e_hull(structure):
    s, energy, ok = relax(structure)
    chemsys = "-".join(sorted(el.symbol for el in s.composition.elements))
    entry = PDEntry(s.composition, energy)
    pd = PhaseDiagram(competing(chemsys) + [entry])
    return pd.get_e_above_hull(entry), s, ok