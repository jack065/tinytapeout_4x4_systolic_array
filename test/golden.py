E2M1_2X = [0, 1, 2, 3, 4, 6, 8, 12]


def dec_val(nib: int, prec_mode: int) -> int:
    nib &= 0xF
    if prec_mode == 2:
        return nib - 16 if (nib & 0x8) else nib
    mag = E2M1_2X[nib & 0x7]
    return -mag if (nib & 0x8) else mag


def pack_weights(weights: list[int]) -> list[int]:
    assert len(weights) == 9
    out = []
    for i in range(0, 8, 2):
        out.append((weights[i] & 0xF) | ((weights[i + 1] & 0xF) << 4))
    out.append(weights[8] & 0xF)
    return out


def pack_activations(acts: list[list[int]]) -> list[int]:
    nibs = []
    for vec in acts:
        assert len(vec) == 3
        nibs.extend([v & 0xF for v in vec])
    if len(nibs) % 2 == 1:
        nibs.append(0)
    out = []
    for i in range(0, len(nibs), 2):
        out.append((nibs[i] & 0xF) | ((nibs[i + 1] & 0xF) << 4))
    return out


def scale_16b_sat(val: int, shift: int, scale_en: int, prec_mode: int) -> tuple[int, int]:
    if not scale_en or prec_mode == 3 or shift == 0:
        return val, 0
    if shift < 0:
        return val >> (-shift), 0
    s = val << shift
    if s > 32767:
        return 32767, 1
    if s < -32768:
        return -32768, 1
    return s, 0


def gemm_3x3(
    weights: list[int],
    acts: list[list[int]],
    shift: int,
    prec_mode: int = 0,
    scale_en: int = 1,
) -> tuple[list[int], int]:
    acc = [0, 0, 0]
    for vec in acts:
        for r in range(3):
            for c in range(3):
                acc[r] += dec_val(weights[r * 3 + c], prec_mode) * dec_val(vec[c], prec_mode)

    res = []
    ovf = 0
    for r in range(3):
        s, o = scale_16b_sat(acc[r], shift, scale_en, prec_mode)
        res.append(s)
        ovf |= o
    return res, ovf
