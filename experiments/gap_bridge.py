"""Opt-in binary edge completion, with no changes to weights or score exports."""
import numpy as np

AXES = ((0, 1), (1, 0), (1, 1), (1, -1))


def bridge(score, threshold, margin, gap):
    """Fill 1 (or 2) weak pixels only between strong collinear anchors.

    Uses the original mask for all anchor tests (no chaining or wraparound).
    Diagonal gaps count pixels along the same 8-connected grid path.
    """
    if score.ndim != 2 or not (0 <= margin <= threshold <= 1) or gap not in (1, 2):
        raise ValueError("expected 2D scores, 0 <= margin <= threshold <= 1, gap 1 or 2")
    strong = score >= threshold
    weak = (score >= threshold-margin) & ~strong
    out = strong.copy()
    for dy, dx in AXES:
        for n in range(1, gap+1):
            # Number of possible starts for a full span of n+2 pixels.
            shp = (score.shape[0] - abs(dy)*(n+1), score.shape[1] - abs(dx)*(n+1))
            if min(shp) <= 0:
                continue
            y, x = max(0, -dy*(n+1)), max(0, -dx*(n+1))
            def at(k):
                yy, xx = y+k*dy, x+k*dx
                return np.s_[yy:yy+shp[0], xx:xx+shp[1]]
            add = strong[at(0)] & strong[at(n+1)]
            for k in range(1, n+1):
                add &= weak[at(k)]
            for k in range(1, n+1):
                out[at(k)] |= add
    return out


def equal_count(score, base, count):
    """Diagnostic comparator: add the same count, by score without geometry."""
    out = base.copy()
    if count:
        flat = np.flatnonzero(~base.ravel())
        values = score.ravel()[flat]
        # Resolve score ties in row-major order.
        cut = np.partition(values, len(flat)-count)[len(flat)-count]
        chosen = flat[values > cut]
        ties = flat[values == cut][:count-len(chosen)]
        out.flat[chosen] = True
        out.flat[ties] = True
    return out


def thin_bridge(score, threshold, margin):
    """One-pixel gap with two strong anchors per side and no lateral votes."""
    if score.ndim != 2 or not (0 <= margin <= threshold <= 1):
        raise ValueError("expected 2D scores and 0 <= margin <= threshold <= 1")
    strong = score >= threshold
    out = strong.copy()
    h,w=score.shape
    if min(h,w)<5:
        return out
    weak=(score[2:-2,2:-2]>=threshold-margin) & ~strong[2:-2,2:-2]
    for dy,dx in AXES:
        def at(y,x):
            return strong[2+y:h-2+y,2+x:w-2+x]
        add=weak & at(dy,dx) & at(-dy,-dx) & at(2*dy,2*dx) & at(-2*dy,-2*dx)
        for k in (-1,0,1):
            # For diagonals, the center's two perpendicular diagonal
            # neighbors alone miss thick stair-step clusters.
            taps=((-dx,dy),(dx,-dy))
            if dy and dx:
                taps+=((dy,0),(-dy,0),(0,dx),(0,-dx))
            for y,x in taps:
                add &= ~at(k*dy+y,k*dx+x)
        out[2:-2,2:-2] |= add
    return out
