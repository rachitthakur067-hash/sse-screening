"""Real MSD plot and Li movie from your own trajectories. Run: py -m scripts.make_real_figures"""
import os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

atoms = AseAtomsAdaptor.get_atoms(Structure.from_file("results/Li2ZnBr4_doped.cif"))
li = atoms.numbers == 3
os.makedirs("figures", exist_ok=True)

def load(T):
    pos = np.load(f"runs/Li2ZnBr4_{T}_long.npz")["pos"]
    return pos - pos[:, ~li].mean(axis=1, keepdims=True)

plt.figure()
for T in (600, 700, 800):
    x = load(T)[:, li]
    lags = np.arange(20, 1001, 20)              # 1 to 50 ps
    msd = [((x[l:] - x[:-l]) ** 2).sum(-1).mean() for l in lags]
    plt.loglog(lags * 0.05, msd, label=f"{T} K")
plt.xlabel("Lag time (ps)"); plt.ylabel("Li MSD (Å²)"); plt.legend(); plt.tight_layout()
plt.savefig("figures/msd_real.png", dpi=150); plt.close()

pos = load(800)
moved = ((pos[-1] - pos[0]) ** 2).sum(-1) * li
top = np.argsort(moved)[-4:]                    # the 4 Li that ended farthest away
fig, ax = plt.subplots(figsize=(6, 6))
frames = np.linspace(1, len(pos) - 1, 150).astype(int)
lo, hi = pos[..., :2].min((0, 1)), pos[..., :2].max((0, 1))

def draw(k):
    f = frames[k]
    ax.clear(); ax.set_aspect("equal"); ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.scatter(*pos[f][~li, :2].T, s=15, c="lightgray")
    ax.scatter(*pos[f][li, :2].T, s=25, c="#2563eb")
    for i in top:
        ax.plot(*pos[:f + 1:10, i, :2].T, lw=1, alpha=0.7)
        ax.scatter(*pos[f, i, :2], s=70, c="#f59e0b")
    ax.set_title(f"Li motion at 800 K, t = {f * 0.05:.0f} ps (top view)")

FuncAnimation(fig, draw, frames=len(frames)).save("figures/li_motion_real.gif",
                                                  writer=PillowWriter(fps=12))

with open("README.md", encoding="utf-8") as f:
    text = f.read()
text = text.replace("<!-- REAL_FIGURES -->",
    "![Real MSD curves](figures/msd_real.png)\n\n![Real Li motion](figures/li_motion_real.gif)")
with open("README.md", "w", encoding="utf-8") as f:
    f.write(text)
print("Done: figures/msd_real.png, figures/li_motion_real.gif, README.md updated")
