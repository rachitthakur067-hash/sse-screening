from pymatgen.core import Composition, Element
from pymatgen.analysis.phase_diagram import PhaseDiagram

def stability_window(entries, formula, ion="Li"):
    pd = PhaseDiagram(entries)
    el = Element(ion)
    mu0 = pd.el_refs[el].energy_per_atom          # lithium metal = 0 V
    prof = sorted(pd.get_element_profile(el, Composition(formula)),
                  key=lambda p: -p["chempot"])     # low to high voltage
    volts = [mu0 - p["chempot"] for p in prof]
    ok = [i for i, p in enumerate(prof) if abs(p["evolution"]) < 1e-6]
    if not ok:
        return None
    hi = ok[-1] + 1
    return max(volts[ok[0]], 0.0), (volts[hi] if hi < len(volts) else float("inf"))