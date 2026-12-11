import random
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

from golden import gemm_4x4, pack_activations, pack_weights

CMD_PING = 0x00
CMD_LOAD_WEIGHTS = 0x40
CMD_LOAD_ACT_RUN = 0x80
CMD_CLEAR_ACC = 0xC0
CMD_RERUN_ACT = 0xC1
CMD_SET_SCALE = 0xC2


def set_ui(dut, fmt_mode=0, bank_sel=0, scale_en=1, bus_dir=0, bus_strobe=0, scale_commit=0):
    dut.ui_in.value = (
        (fmt_mode & 0x7)
        | ((bank_sel & 1) << 3)
        | ((scale_en & 1) << 4)
        | ((bus_dir & 1) << 5)
        | ((bus_strobe & 1) << 6)
        | ((scale_commit & 1) << 7)
    )


async def reset_dut(dut):
    dut.ena.value = 1
    dut.uio_in.value = 0
    set_ui(dut)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 5)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)


async def send_byte(dut, val, fmt_mode=0, bank_sel=0, scale_en=1):
    dut.uio_in.value = val & 0xFF
    set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, bus_dir=0, bus_strobe=1)
    await ClockCycles(dut.clk, 1)


async def read_result_8b(dut, fmt_mode=0, bank_sel=0, scale_en=1):
    raw = []
    for _ in range(8):
        set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, bus_dir=1, bus_strobe=0)
        await ClockCycles(dut.clk, 1)
        assert int(dut.uio_oe.value) == 0xFF
        raw.append(int(dut.uio_out.value))
        set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, bus_dir=1, bus_strobe=1)
        await ClockCycles(dut.clk, 2)

    set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    assert int(dut.uio_oe.value) == 0x00

    res = []
    for r in range(4):
        u16 = raw[2 * r] | (raw[2 * r + 1] << 8)
        res.append(u16 - 65536 if u16 >= 32768 else u16)
    return res, raw


async def commit_and_read(dut, fmt_mode=0, bank_sel=0, scale_en=1):
    set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, scale_commit=1)
    await ClockCycles(dut.clk, 1)
    set_ui(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en, scale_commit=0)
    await ClockCycles(dut.clk, 6)
    uo = int(dut.uo_out.value)
    assert ((uo >> 3) & 1) == 1
    assert ((uo >> 4) & 1) == 0
    ovf = (uo >> 5) & 1
    perf = uo & 0x7
    res, _ = await read_result_8b(dut, fmt_mode=fmt_mode, bank_sel=bank_sel, scale_en=scale_en)
    return res, ovf, perf


@cocotb.test()
async def test_tensor_core_ping_and_all_formats(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    await send_byte(dut, CMD_PING)
    await ClockCycles(dut.clk, 1)
    assert ((int(dut.uo_out.value) >> 3) & 1) == 1
    res, raw = await read_result_8b(dut)
    assert raw == [0x5A, 0xA5, 0, 0, 0, 0, 0, 0]
    assert res == [-23206, 0, 0, 0]

    rng = random.Random(123)
    for fmt_mode in range(5):
        for n_vecs in (1, 4, 8):
            shift = -2 if fmt_mode == 0 else 0
            scale_en = 1 if fmt_mode == 0 else 0
            weights = [rng.randint(0, 15) for _ in range(16)]
            acts = [[rng.randint(0, 15) for _ in range(4)] for _ in range(n_vecs)]

            await send_byte(dut, CMD_CLEAR_ACC, fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            await send_byte(dut, CMD_SET_SCALE, fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            await send_byte(dut, shift & 0xF, fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            await send_byte(dut, CMD_LOAD_WEIGHTS, fmt_mode=fmt_mode, bank_sel=1, scale_en=scale_en)
            for b in pack_weights(weights):
                await send_byte(dut, b, fmt_mode=fmt_mode, bank_sel=1, scale_en=scale_en)

            await send_byte(dut, CMD_LOAD_ACT_RUN | (n_vecs - 1), fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            for b in pack_activations(acts):
                await send_byte(dut, b, fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            await ClockCycles(dut.clk, n_vecs * 4 + 2)

            res, ovf, perf = await commit_and_read(dut, fmt_mode=fmt_mode, bank_sel=0, scale_en=scale_en)
            exp_res, exp_ovf = gemm_4x4(weights, acts, shift, fmt_mode=fmt_mode, scale_en=scale_en)
            assert res == exp_res
            assert ovf == exp_ovf
            assert perf == (n_vecs & 0x7)


@cocotb.test()
async def test_tensor_core_dual_bank_rerun_and_sat(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    rng = random.Random(456)
    w_hi = [rng.randint(0, 15) for _ in range(16)]
    w_lo = [rng.randint(0, 15) for _ in range(16)]
    acts = [[rng.randint(0, 15) for _ in range(4)] for _ in range(4)]

    await send_byte(dut, CMD_LOAD_WEIGHTS, fmt_mode=1, bank_sel=1)
    for b in pack_weights(w_hi):
        await send_byte(dut, b, fmt_mode=1, bank_sel=1)

    await send_byte(dut, CMD_LOAD_WEIGHTS, fmt_mode=3, bank_sel=0)
    for b in pack_weights(w_lo):
        await send_byte(dut, b, fmt_mode=3, bank_sel=0)

    await send_byte(dut, CMD_CLEAR_ACC, fmt_mode=1, bank_sel=0, scale_en=0)
    await send_byte(dut, CMD_LOAD_ACT_RUN | 3, fmt_mode=1, bank_sel=0, scale_en=0)
    for b in pack_activations(acts):
        await send_byte(dut, b, fmt_mode=1, bank_sel=0, scale_en=0)
    await ClockCycles(dut.clk, 20)
    res_hh, _, _ = await commit_and_read(dut, fmt_mode=1, bank_sel=0, scale_en=0)
    exp_hh, _ = gemm_4x4(w_hi, acts, 0, fmt_mode=1, scale_en=0)
    assert res_hh == exp_hh

    await send_byte(dut, CMD_CLEAR_ACC, fmt_mode=3, bank_sel=1, scale_en=0)
    await send_byte(dut, CMD_RERUN_ACT, fmt_mode=3, bank_sel=1, scale_en=0)
    await ClockCycles(dut.clk, 20)
    res_hl, _, _ = await commit_and_read(dut, fmt_mode=3, bank_sel=1, scale_en=0)
    exp_hl, _ = gemm_4x4(w_lo, acts, 0, fmt_mode=3, scale_en=0)
    assert res_hl == exp_hl
