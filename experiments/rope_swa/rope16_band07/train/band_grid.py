"""A: original full grid on 16 pairs. I: same coordinates, log-uniform on original 0..7."""
BASE=100000.
PAIR_COUNT=16
U=tuple(7*j/15. for j in range(PAIR_COUNT))
LOCAL=tuple(BASE**(-u/16.) for u in U)
GLOBAL=tuple(BASE**(-j/16.) for j in range(PAIR_COUNT))
def recipe():
    return dict(local_equivalent_indices=list(U),local_inv_freq=list(LOCAL),
                global_inv_freq=list(GLOBAL),local_grid='loguniform_0_to_7',
                local_effective_base=BASE**(7/15))
