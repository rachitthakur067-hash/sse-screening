import os, pickle
import pandas as pd
from mp_api.client import MPRester
from pymatgen.core import Composition

ANIONS = ["O", "S", "Se", "F", "Cl", "Br", "I", "N"]
EXCLUDE = set("H V Cr Mn Fe Co Ni Cu Mo W Ti Nb Ru Rh Pd Ag Re Os Ir Pt Au Hg "
              "Tl Pb Cd Be Tc Pm Po At Rn Fr Ra Ac Th Pa U Np Pu He Ne Ar Kr Xe".split())
FIELDS = ["material_id", "formula_pretty", "structure", "elements", "nsites",
          "energy_above_hull", "band_gap", "theoretical"]

found, seen = {}, set()
with MPRester(os.environ["MP_API_KEY"]) as mpr:
    for anion in ANIONS:
        docs = mpr.materials.summary.search(
            elements=["Li", anion], num_elements=(3, 5),
            energy_above_hull=(0, 0.10), band_gap=(2.0, 12.0), fields=FIELDS)
        for d in docs:
            mpid = str(d.material_id)
            seen.add(mpid)
            if {str(e) for e in d.elements} & EXCLUDE or d.nsites > 120:
                continue
            found[mpid] = dict(formula=d.formula_pretty, structure=d.structure,
                               e_hull=d.energy_above_hull, gap=d.band_gap,
                               theoretical=d.theoretical)

os.makedirs("data", exist_ok=True)
with open("data/candidates.pkl", "wb") as f:
    pickle.dump(found, f)
table = pd.DataFrame.from_dict(found, orient="index").drop(columns="structure")
table.sort_values("e_hull").to_csv("results/candidates.csv", index_label="material_id")

print("Passed API filters:", len(seen))
print("After local filters:", len(found))

# sanity check: do known electrolytes survive?
have = {Composition(r["formula"]).reduced_formula for r in found.values()}
for name in ["Li3PS4", "Li6PS5Cl", "Li10GeP2S12", "Li3YCl6", "Li7La3Zr2O12"]:
    print(name, Composition(name).reduced_formula in have)