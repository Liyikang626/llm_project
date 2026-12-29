"""Frozen local frequency table. The training window never enters the formula."""
SWEEP = dict(d480=480, d512=512, d544=544, r512=512)

def indices(mode):
    if mode not in SWEEP:
        raise ValueError(mode)
    band=[7.+k/12 for k in range(-6,3)]
    if mode=='r512':
        band.reverse()
    return [0.,1.,2.,3.,4.,5.,*band,8.]

def recipe_grid(mode):
    u=indices(mode)
    return dict(local_equivalent_indices=u,
                local_inv_freq=[100000.**(-v/16.) for v in u],
                global_inv_freq=[100000.**(-i/16.) for i in range(16)])
