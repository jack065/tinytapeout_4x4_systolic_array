import importlib.util
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles

from golden import gemm_3x3, pack_activations, pack_weights

QUANT_GOLDEN = Path(__file__).resolve().parents[2] / "tinytapeout_MXFP4_Quantizer" / "test" / "golden.py"
if QUANT_GOLDEN.exists():
    spec = importlib.util.spec_from_file_location("quant_golden", QUANT_GOLDEN)
    quant_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(quant_mod)
    quantize_block = quant_mod.quantize_block
else:
    quantize_block = None

CMD_PING = 0x00
CMD_LOAD_W = 0x40
CMD_GEMM_STREAM = 0x80
CMD_CLEAR_ACC = 0xC0


def set_ui(dut, prec_mode=0, scale_en=1, bus_dir=0, bus_strobe=0, scale_commit=0):
    dut.ui_in.value = (
        (prec_mode & 0x3)
        | ((scale_en & 1) << 2)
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


async def send_byte(dut, val, prec_mode=0, scale_en=1):
    dut.uio_in.value = val & 0xFF
    set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=0, bus_strobe=1)
    await ClockCycles(dut.clk, 1)


async def read_result_6b(dut, prec_mode=0, scale_en=1):
    raw = []
    for _ in range(6):
        set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=1, bus_strobe=0)
        await ClockCycles(dut.clk, 1)
        assert int(dut.uio_oe.value) == 0xFF
        raw.append(int(dut.uio_out.value))
        set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=1, bus_strobe=1)
        await ClockCycles(dut.clk, 2)

    set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=0, bus_strobe=0)
    await ClockCycles(dut.clk, 1)
    assert int(dut.uio_oe.value) == 0x00

    res = []
    for r in range(3):
        u16 = raw[2 * r] | (raw[2 * r + 1] << 8)
        res.append(u16 - 65536 if u16 >= 32768 else u16)
    return res, raw


async def run_gemm(dut, weights, acts, shift, prec_mode=0, scale_en=1):
    await send_byte(dut, CMD_CLEAR_ACC, prec_mode=prec_mode, scale_en=scale_en)
    await send_byte(dut, CMD_LOAD_W, prec_mode=prec_mode, scale_en=scale_en)
    for b in pack_weights(weights):
        await send_byte(dut, b, prec_mode=prec_mode, scale_en=scale_en)
    await ClockCycles(dut.clk, 1)
    assert ((int(dut.uo_out.value) >> 6) & 0x3) == 0

    await send_byte(dut, CMD_GEMM_STREAM, prec_mode=prec_mode, scale_en=scale_en)
    await send_byte(dut, shift & 0xF, prec_mode=prec_mode, scale_en=scale_en)
    for b in pack_activations(acts):
        await send_byte(dut, b, prec_mode=prec_mode, scale_en=scale_en)

    set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=0, bus_strobe=0, scale_commit=1)
    await ClockCycles(dut.clk, 1)
    set_ui(dut, prec_mode=prec_mode, scale_en=scale_en, bus_dir=0, bus_strobe=0, scale_commit=0)
    await ClockCycles(dut.clk, 5)

    uo = int(dut.uo_out.value)
    assert ((uo >> 3) & 1) == 1
    assert ((uo >> 4) & 1) == 0
    assert ((uo >> 6) & 0x3) == 0
    ovf = (uo >> 5) & 1
    perf = uo & 0x7
    res, _ = await read_result_6b(dut, prec_mode=prec_mode, scale_en=scale_en)
    return res, ovf, perf


@cocotb.test()
async def test_systolic_reset_and_ping(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    assert int(dut.uio_oe.value) == 0x00
    assert int(dut.uo_out.value) == 0x00

    await send_byte(dut, CMD_PING)
    await ClockCycles(dut.clk, 1)
    assert ((int(dut.uo_out.value) >> 3) & 1) == 1

    res, raw = await read_result_6b(dut)
    assert raw == [0x5A, 0xA5, 0x00, 0x00, 0x00, 0x00]
    assert res == [-23206, 0, 0]


@cocotb.test()
async def test_systolic_mxfp4_and_nvfp4(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    rng = random.Random(101)
    for prec_mode in (0, 1):
        for k in (1, 2, 16, 32):
            for shift in (-3, 0, 2):
                weights = [rng.randint(0, 15) for _ in range(9)]
                acts = [[rng.randint(0, 15) for _ in range(3)] for _ in range(k)]
                exp_res, exp_ovf = gemm_3x3(weights, acts, shift, prec_mode=prec_mode, scale_en=1)
                res, ovf, perf = await run_gemm(dut, weights, acts, shift, prec_mode=prec_mode, scale_en=1)
                assert res == exp_res
                assert ovf == exp_ovf
                assert perf == (k & 0x7)


@cocotb.test()
async def test_systolic_int4_and_raw_bypass(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    weights = [0x8, 0x8, 0x8, 0x7, 0x8, 0x0, 0xF, 0x1, 0x8]
    acts = [[0x8, 0x8, 0x8], [0x7, 0xF, 0x8]]
    exp_res, exp_ovf = gemm_3x3(weights, acts, shift=1, prec_mode=2, scale_en=1)
    res, ovf, _ = await run_gemm(dut, weights, acts, shift=1, prec_mode=2, scale_en=1)
    assert res == exp_res
    assert ovf == exp_ovf

    exp_raw, exp_raw_ovf = gemm_3x3(weights, acts, shift=5, prec_mode=3, scale_en=1)
    res_raw, ovf_raw, _ = await run_gemm(dut, weights, acts, shift=5, prec_mode=3, scale_en=1)
    assert res_raw == exp_raw
    assert ovf_raw == exp_raw_ovf == 0

    exp_dis, exp_dis_ovf = gemm_3x3(weights, acts, shift=5, prec_mode=0, scale_en=0)
    res_dis, ovf_dis, _ = await run_gemm(dut, weights, acts, shift=5, prec_mode=0, scale_en=0)
    assert res_dis == exp_dis
    assert ovf_dis == exp_dis_ovf == 0


@cocotb.test()
async def test_systolic_saturation_and_e2e(dut):
    cocotb.start_soon(Clock(dut.clk, 40, unit="ns").start())
    await reset_dut(dut)

    w_sat = [0x7, 0x7, 0x7, 0xF, 0xF, 0xF, 0x1, 0x0, 0x0]
    a_sat = [[0x7, 0x7, 0x7]] * 20
    exp_res, exp_ovf = gemm_3x3(w_sat, a_sat, shift=4, prec_mode=0, scale_en=1)
    assert exp_res == [32767, -32768, 20 * 12 * 16]
    assert exp_ovf == 1
    res, ovf, _ = await run_gemm(dut, w_sat, a_sat, shift=4, prec_mode=0, scale_en=1)
    assert res == exp_res
    assert ovf == 1

    if quantize_block is not None:
        rng = random.Random(2026)
        samples = [rng.randint(-128, 127) for _ in range(30)]
        e_a, _, _, _, q_nibs, _ = quantize_block(samples, cfg_oas=1, cfg_rnd=0)
        e_w = 127
        shift = max(-8, min(7, e_a + e_w - 254))
        acts = [q_nibs[i : i + 3] for i in range(0, 30, 3)]
        weights = [rng.randint(0, 15) for _ in range(9)]
        exp_e2e, exp_e2e_ovf = gemm_3x3(weights, acts, shift=shift, prec_mode=0, scale_en=1)
        res_e2e, ovf_e2e, _ = await run_gemm(dut, weights, acts, shift=shift, prec_mode=0, scale_en=1)
        assert res_e2e == exp_e2e
        assert ovf_e2e == exp_e2e_ovf
