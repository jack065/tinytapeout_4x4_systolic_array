## How it works

`tt_um_mxfp4_tensor_core` is a unified `4×4` multi-format dual-bank tensor core for GF180MCU (`1x2` tile) at 25 MHz:

- **Dual-Bank Weight Cache:** Two `4×4` 4-bit weight banks (`w0`, `w1`) controlled by `bank_sel` (`ui_in[3]`) for zero-stall ping-pong preloading or `W_hi`/`W_lo` & `W_gate`/`W_up` reuse.
- **16-Byte Activation Buffer:** Streams 1–8 4-element vectors (`LOAD_ACT_AND_RUN`) and supports zero-restream re-execution (`RERUN_ACT_BUF`).
- **5 Native Formats (`fmt_mode[2:0]`):** `000`=MXFP4 (`E2M1×E2M1`), `001`=`INT4×INT4`, `010`=`UINT4×UINT4`, `011`=`INT4×UINT4`, `100`=`UINT4×INT4`.
- **Shared 16-Bit Barrel Shifter:** On `scale_commit`, scales all 4 accumulators across 4 cycles (`scale_en = 1`) or outputs raw 16-bit accumulators (`scale_en = 0`) for 8-byte little-endian readback.

## How to test

1. Drive 10–25 MHz on `clk` and reset with `rst_n`.
2. Load weights (`0x40` + 8 bytes), set scale (`0xC2` + `SCALE_BYTE`), and stream activations (`0x80 | vec_cnt_m1` + `(vec_cnt_m1+1)*2` bytes).
3. Pulse `scale_commit` (`ui_in[7]`), wait 4 cycles for `res_pkt_valid` (`uo_out[3]`), and read 8 bytes with `bus_dir = 1`.

## External hardware

None — controlled directly by the stock Tiny Tapeout demo board RP2040/RP2350 over USB.
