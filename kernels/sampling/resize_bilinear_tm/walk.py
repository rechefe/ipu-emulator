"""resize_bilinear_tm's geometry and a word-by-word replay of its program
(resize_bilinear_tm.asm): the cycle count, the x reads and the y writes in
order. tables.py and the test load it by path.

Both axes map an output index o to the source N(o) / D = (A o + B) / D:
align_corners 0: A = 2 n_in, B = n_in - n_out, D = 2 n_out (torch's
(o + 0.5) n_in / n_out - 0.5); align_corners 1: A = n_in - 1, B = 0,
D = n_out - 1. u(o) = floor(N / D) is the left tap, unclamped.
"""

LANES = 128
CHUNK = 63  # outputs per R0 load of horizontal weights (lanes 1 .. 126)


def axis(n_in, n_out, align):
    """(A, B, D) of one axis."""
    if align:
        return n_in - 1, 0, n_out - 1
    return 2 * n_in, n_in - n_out, 2 * n_out


def geometry(p):
    """Every derived value kernel.toml binds, from the parameters."""
    hi, wi, ho, wo, al = p["h_in"], p["w_in"], p["h_out"], p["w_out"], p["align_corners"]
    ct = -(-p["channels"] // LANES)
    a, b, d = axis(wi, wo, al)
    ay, by, dy = axis(hi, ho, al)
    u0 = b // d
    m0 = u0 + 1
    nch = -(-wo // CHUNK)
    n0 = wo - CHUNK * (nch - 1)
    nv = wi * ct
    st0 = (1 - m0) * ct - 1
    kx0 = (wi + 3) * ct
    ky0 = kx0 + nch + 1
    return {
        "ct": ct,
        "a": a,
        "b": b,
        "d": d,
        "ay": ay,
        "by": by,
        "dy": dy,
        "m0": m0,
        "rem0": b - d * u0,
        "nch": nch,
        "n0": n0,
        "nv": nv,
        "st0": st0,
        "kx0": kx0,
        "ky0": ky0,
        "srows": ky0 + ho,
    }


def walk(p):
    """Replay the program: {"cycles", "x" (rows read), "y" (rows written)}."""
    g = geometry(p)
    hi, wo, ho = p["h_in"], p["w_out"], p["h_out"]
    ct, nv = g["ct"], g["nv"]
    cycles, xs, ys = 4, [], []
    big_p, big_q, p0, uc = g["by"], g["dy"], 0, 0
    for oy in range(ho):
        while True:  # row_loop: the vertical taps
            cycles += 1
            if big_p < big_q:
                break
            cycles += 1
            if uc >= hi - 2:
                break
            cycles += 1
            big_q, p0, uc = big_q + g["dy"], p0 + nv, uc + 1
        cycles += 2 * nv + 3  # row_go, v_loop, epilogue
        for n in range(nv):
            xs += [p0 + n, p0 + nv + n]
        for t in range(ct):
            cycles += 3  # h_start
            r, parity, ends_t = g["rem0"], 0, False
            for ox in range(wo):
                cycles += 2
                ys.append((oy * wo + ox) * ct + t)
                carry = r >= g["d"] - g["a"]
                r += g["a"] - (g["d"] if carry else 0)
                parity ^= carry
                ends_t = carry
            cycles += g["nch"]  # one exit word a chunk
            # the last exit falls into tile_end only from w2t_0 (ends a T at parity 0 -> 1)
            cycles += 0 if (ends_t and parity == 1) else 1
            cycles += 1  # tile_end
        cycles += 2  # row end
        big_p += g["ay"]
    cycles += 1  # HALT
    return {"cycles": cycles, "x": xs, "y": ys}
