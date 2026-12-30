import os, torch
from ase.build import bulk
from mace.calculators import mace_mp
from mp_api.client import MPRester

assert torch.cuda.is_available(), "PyTorch cannot see the GPU"
print("GPU:", torch.cuda.get_device_name(0))

atoms = bulk("Si", "diamond", a=5.43)
atoms.calc = mace_mp(model="medium-mpa-0", device="cuda")
print("Si energy (eV/atom):", atoms.get_potential_energy() / len(atoms))

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    d = mpr.materials.summary.search(
        material_ids=["mp-1960"], fields=["formula_pretty", "band_gap"])[0]
print(d.formula_pretty, "band gap (eV):", d.band_gap)