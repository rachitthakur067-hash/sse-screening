import os, pickle, random, warnings
import pandas as pd
from mp_api.client import MPRester
from xgboost import XGBClassifier
from src.gap_model import featurize
from src.stability import relax, ml_e_hull
warnings.filterwarnings("ignore", message="logm result may be inaccurate")

SWAPS = [("Cl", "Br"), ("S", "Se"), ("Ge", "Sn"), ("Ge", "Si"),
         ("P", "Sb"), ("Y", "In")]
N = 30  # size of this first batch

data = pickle.load(open("data/candidates.pkl", "rb"))
parents = [(k, r) for k, r in data.items()
           if r["e_hull"] <= 0.05 and len(r["structure"]) <= 40]
random.seed(0)
random.shuffle(parents)

new, seen = [], set()
for mpid, r in parents:
    elements = {e.symbol for e in r["structure"].composition.elements}
    for old, sub in SWAPS:
        if old in elements and sub not in elements:
            s = r["structure"].copy()
            s.replace_species({old: sub})
            formula = s.composition.reduced_formula
            if formula not in seen:
                seen.add(formula)
                new.append((f"{mpid}_{old}to{sub}", formula, s))
new = new[:N]

model = XGBClassifier()
model.load_model("data/gap_xgb.json")

rows = []
with MPRester(os.environ["MP_API_KEY"]) as mpr:
    for i, (name, formula, s) in enumerate(new, 1):
        print(f"--- {i}/{len(new)} {formula}", flush=True)
        try:
            relaxed, _, ok = relax(s)
            p = float(model.predict_proba([featurize(relaxed)])[0, 1])
            hull = None
            if p >= 0.7:
                hull, relaxed, ok = ml_e_hull(relaxed)
                relaxed.to(filename=f"results/{name}.cif")
            known = len(mpr.materials.summary.search(
                formula=formula, fields=["material_id"])) > 0
            rows.append(dict(name=name, formula=formula, p_insulator=p,
                             e_hull=hull, converged=ok, in_MP=known))
            pd.DataFrame(rows).to_csv("results/substituted.csv", index=False)
        except Exception as err:
            print("skipped:", err)

df = pd.DataFrame(rows)
keep = df[(df.p_insulator >= 0.7) & (df.e_hull <= 0.05) & df.converged]
print(keep.sort_values("e_hull").to_string(index=False))
print("Tested:", len(df), "Kept:", len(keep))