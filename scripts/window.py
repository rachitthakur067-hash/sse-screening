import pandas as pd
from pymatgen.core import Structure
from pymatgen.analysis.phase_diagram import PhaseDiagram, PDEntry
from src.stability import relax, competing
from src.esw import stability_window

df = pd.read_csv("results/substituted.csv")
keep = df[(df.p_insulator >= 0.7) & (df.e_hull <= 0.05) & df.converged]

rows = []
for _, r in keep.iterrows():
    s, energy, _ = relax(Structure.from_file(f"results/{r['name']}.cif"))
    chemsys = "-".join(sorted(e.symbol for e in s.composition.elements))
    rivals = competing(chemsys)
    entry = PDEntry(s.composition, energy)
    hull = PhaseDiagram(rivals + [entry]).get_e_above_hull(entry)
    if hull > 0:   # assume a slightly metastable material survives as made
        entry = PDEntry(s.composition, energy - (hull + 0.001) * len(s))
    w = stability_window(rivals + [entry], s.composition.reduced_formula)
    rows.append(dict(formula=r["formula"],
                     V_low=w[0] if w else None, V_high=w[1] if w else None))

out = pd.DataFrame(rows)
out.to_csv("results/windows.csv", index=False)
print(out.to_string(index=False))