E2M1_2X = [0, 1, 2, 3, 4, 6, 8, 12]


def dec_op(nib: int, kind: int) -> int:
    nib &= 0xF
    if kind == 0:
        mag = E2M1_2X[nib & 0x7]
        return -mag if (nib & 0x8) else mag
    if kind == 1:
        return nib - 16 if (nib & 0x8) else nib
    return nib


def pack_weights(weights: list[int]) -> list[int]:
    assert len(weights) == 16
    return [((weights[i] & 0xF) | ((weights[i + 1] & 0xF) << 4)) for i in range(0, 16, 2)]


def pack_activations(acts: list[list[int]]) -> list[int]:
    assert 1 <= len(acts) <= 8
    out = []
    for vec in acts:
        assert len(vec) == 4
        out.append((vec[0] & 0xF) | ((vec[1] & 0xF) << 4))
        out.append((vec[2] & 0xF) | ((vec[3] & 0xF) << 4))
    return out


def scale_16b_sat(val: int, shift: int, scale_en: int) -> tuple[int, int]:
    if not scale_en or shift == 0:
        return val, 0
    if shift < 0:
        return val >> (-shift), 0
    s = val << shift
    if s > 32767:
        return 32767, 1
    if s < -32768:
        return -32768, 1
    return s, 0


def gemm_4x4(weights: list[int], acts: list[list[int]], shift: int, fmt_mode: int = 0, scale_en: int = 1):
    w_kind = 0 if fmt_mode == 0 else (1 if fmt_mode in (1, 3) else 2)
    a_kind = 0 if fmt_mode == 0 else (1 if fmt_mode in (1, 4) else 2)

    acc = [0, 0, 0, 0]
    for vec in acts:
        for r in range(4):
            for c in range(4):
                acc[r] += dec_op(weights[r * 4 + c], w_kind) * dec_op(vec[c], a_kind)

    res = []
    ovf = 0
    for r in range(4):
        s, o = scale_16b_sat(acc[r], shift, scale_en)
        res.append(s)
        ovf |= o
    return res, ovf
