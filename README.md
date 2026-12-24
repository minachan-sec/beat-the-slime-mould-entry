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
Practice score 73.8, real railway beaten in 5 of 5 cities (Berlin 43.7, Madrid 69.3, Seoul 77.5, Vienna 70.9, Warsaw 107.4).
The peaks plus the next most crowded spots become terminals on a Delaunay/kNN graph, then track is greedily deleted wherever removal costs least in people-within-1km, peak detour and bridge km per km saved, with coverage/detour targets adapted to how densely people live. Junctions are then relocated toward the people they serve, shortcuts that pay for themselves are added back, junctions a reconnected neighbour tree beats are deleted, edge swaps are tried, and the network is repaired until all three targets hold.
The change that saved the most track was pricing bridges (cut-off km) into every deletion instead of only guarding connectivity: it stops the greedy pass from stranding whole districts behind one link, which is what forced long repair loops before.
It will fail first on a city whose real railway already hugs dense corridors unusually well (Warsaw-like, where the real line is short and coverage is low), because my coverage target then overshoots and track length balloons past the real railway.
