from pymatgen.core import Structure
from src.stability import ml_e_hull

s = Structure.from_file("results/Li2ZnBr4_doped.cif")
hull, _, ok = ml_e_hull(s)
print(f"Doped hull: {hull:.3f} eV/atom, converged={ok}")