## How it works

`tt_um_mxfp4_systolic` is a zero-buffer streaming 3×3 MXFP4 (E2M1) tensor core.

1. **Command Protocol (`uio[7:0]`, `bus_dir = 0`):**
   - `2'b00` (`PING`): Latches `0xA55A` into result bytes `0..1` and `0` into bytes `2..5`, asserting `res_pkt_valid` (`uo_out[3]`).
   - `2'b01` (`LOAD_WEIGHTS`): Loads 9 4-bit weights (5 bytes, 2 nibbles/byte) into the 3×3 array.
   - `2'b10` (`GEMM_STREAM`): Accepts a signed 4-bit `SCALE_BYTE` (`bits[3:0]`, `-8..+7`), then streams packed 4-bit activation vectors (3 nibbles per step, 2 nibbles/byte) on `bus_strobe` rising edges into three 16-bit signed accumulators.
   - `2'b11` (`CLEAR_ACC`): Clears all three 16-bit accumulators and `ovf_flag`.
2. **Post-Accumulation Scaling (`scale_commit`):** Pulsing `ui_in[7]` runs a shared 16-bit saturating barrel shifter across the 3 rows over 3 cycles (`core_busy = 1`), then asserts `res_pkt_valid` (`uo_out[3]`) for 6-byte little-endian readback over `uio[7:0]` (`bus_dir = 1`).

## How to test

1. Drive a 10–25 MHz clock on `clk` and pulse `rst_n` low then high.
2. Send `CMD_CLEAR_ACC` (`0xC0`), `CMD_LOAD_WEIGHTS` (`0x40` + 5 weight bytes), and `CMD_GEMM_STREAM` (`0x80` + `SCALE_BYTE` + packed activation bytes) with `bus_strobe` pulses.
3. Pulse `scale_commit` (`ui_in[7]`) for 1 cycle and wait 3 cycles for `res_pkt_valid` (`uo_out[3]`).
4. Set `bus_dir = 1` (`ui_in[5] = 1`) and strobe `bus_strobe` 6 times to read the 3 × signed 16-bit little-endian results from `uio[7:0]`.

## External hardware

None
