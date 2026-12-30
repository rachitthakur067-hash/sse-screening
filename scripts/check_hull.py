import pickle
from src.stability import ml_e_hull

data = pickle.load(open("data/candidates.pkl", "rb"))
small = [k for k, r in data.items() if len(r["structure"]) <= 40]
sample = small[::max(1, len(small) // 10)][:10]

errors = []
for mpid in sample:
    r = data[mpid]
    pred, _, ok = ml_e_hull(r["structure"])
    errors.append(abs(pred - r["e_hull"]))
    print(f'{mpid:12s} {r["formula"]:16s} DFT {r["e_hull"]:.3f}  '
          f'MACE {pred:.3f}  converged={ok}')

print("Mean absolute error (eV/atom):", sum(errors) / len(errors))