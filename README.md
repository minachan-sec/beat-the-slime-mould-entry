# Beat the slime mould — entry

`entry.py` reads a city (`people`, `peaks`) and writes a railway network
(`nodes`, `links`, `peaks`), run as `python entry.py city.json network.json`.

Recipe: the peaks plus the next most crowded spots become terminals; start
from their Delaunay/kNN graph, then greedily delete track whose removal costs
least in people-within-1km, peak-to-peak detour and bridge (cut-off) km per
km saved. Coverage/detour targets adapt to how densely people live. Then
relocate non-peak junctions (Weiszfeld + population attraction), re-prune,
add back shortcuts that pay for themselves, delete junctions a reconnected
neighbour tree beats, try edge swaps, and repair until the targets are met.
Deterministic: fixed steps, no randomness, no clock, no internet.
