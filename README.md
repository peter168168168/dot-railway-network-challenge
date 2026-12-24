# Population-guided resilient railway (reconstructed checkpoint)

Original deterministic Python algorithm for the public practice benchmark of [Beat the slime mould](https://github.com/LordSecretive/beat-the-slime-mould). It reads only population cells and peak geometry. It builds a redundant geometric graph, removes costly redundant links subject to connectivity and detour constraints, then extends short tracks toward unserved population. 

Public benchmark performed 2026-12-24: 74.8, all 5 cities passed the three requirements; no certification of hidden-city result. The official baseline is 129.5. The code needs NumPy, SciPy, and NetworkX from the official environment. Run the official scorer with `python score.py --run /path/to/entry.py --out out`. No external data, location metadata, or real track information are read in the entry.

Validated artifact committed to this public repository. The practice benchmark is not a Taskmarket submission, award, or payout. 
