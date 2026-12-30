import os
from mp_api.client import MPRester

with MPRester(os.environ["MP_API_KEY"]) as mpr:
    docs = mpr.materials.summary.search(
        formula="Li3YCl6",
        fields=["material_id", "energy_above_hull", "band_gap",
                "nsites", "theoretical"])

print("Entries found:", len(docs))
for d in docs:
    print(d.material_id, "hull:", d.energy_above_hull, "gap:", d.band_gap,
          "sites:", d.nsites, "theoretical:", d.theoretical)