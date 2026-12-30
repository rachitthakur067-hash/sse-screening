import os, numpy as np, pandas as pd
from tqdm import tqdm
from mp_api.client import MPRester
from matminer.featurizers.composition import ElementProperty
from matminer.featurizers.structure import DensityFeatures
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, matthews_corrcoef
from xgboost import XGBClassifier

comp_f = ElementProperty.from_preset("magpie")
dens_f = DensityFeatures()

def featurize(s):
    try:
        dens = dens_f.featurize(s)
    except TypeError:   # an element has no atomic radius
        dens = [s.density, s.volume / len(s), np.nan]
    return comp_f.featurize(s.composition) + dens

def main():
    docs = {}
    with MPRester(os.environ["MP_API_KEY"]) as mpr:
        for ion in ["Li", "Na"]:
            for d in mpr.materials.summary.search(
                    elements=[ion], num_elements=(2, 5),
                    fields=["material_id", "structure", "band_gap", "chemsys"]):
                docs[str(d.material_id)] = d
    docs = list(docs.values())

    X = np.array([featurize(d.structure) for d in tqdm(docs)], dtype=float)
    y = np.array([d.band_gap >= 2.0 for d in docs], dtype=int)
    groups = np.array([d.chemsys for d in docs])

    params = dict(n_estimators=800, max_depth=7, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.7,
                  tree_method="hist", device="cuda")
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, groups):
        model = XGBClassifier(**params).fit(X[tr], y[tr])
        oof[te] = model.predict_proba(X[te])[:, 1]

    print("Materials:", len(y))
    print("Base rate:", y.mean())
    print("PR-AUC:", average_precision_score(y, oof))
    print("MCC:", matthews_corrcoef(y, oof > 0.5))

    XGBClassifier(**params).fit(X, y).save_model("data/gap_xgb.json")
    pd.DataFrame({"y": y, "p": oof}).to_csv("results/gap_oof.csv", index=False)

if __name__ == "__main__":
    main()