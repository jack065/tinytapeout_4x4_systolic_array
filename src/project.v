`default_nettype none

module tt_um_mxfp4_systolic (
    input  wire [7:0] ui_in,
    output wire [7:0] uo_out,
    input  wire [7:0] uio_in,
    output wire [7:0] uio_out,
    output wire [7:0] uio_oe,
    input  wire       ena,
    input  wire       clk,
    input  wire       rst_n
);

  localparam [1:0] ST_IDLE       = 2'd0;
  localparam [1:0] ST_LOAD_W     = 2'd1;
  localparam [1:0] ST_STREAM_ACT = 2'd2;
  localparam [1:0] ST_SCALE_OUT  = 2'd3;

  localparam [1:0] CMD_PING        = 2'b00;
  localparam [1:0] CMD_LOAD_W      = 2'b01;
  localparam [1:0] CMD_GEMM_STREAM = 2'b10;
  localparam [1:0] CMD_CLEAR_ACC   = 2'b11;

  wire [1:0] prec_mode    = ui_in[1:0];
  wire       scale_en     = ui_in[2];
  wire       bus_dir      = ui_in[5];
  wire       bus_strobe   = ui_in[6];
  wire       scale_commit = ui_in[7];

  wire eff_scale_en = scale_en && (prec_mode != 2'b11);

  reg [3:0]         w [0:8];
  reg signed [15:0] acc [0:2];
  reg signed [3:0]  scale_shift;
  reg [3:0]         act_buf0;
  reg [1:0]         state;
  reg [1:0]         pack_phase;
  reg [1:0]         pend_col;
  reg [1:0]         scale_idx;
  reg [2:0]         byte_cnt;
  reg [2:0]         perf_cycle;
  reg               expect_scale;
  reg               commit_pend;
  reg               res_pkt_valid;
  reg               ovf_flag;
  reg               bus_strobe_d;
  reg               scale_commit_d;

  wire bus_strobe_rise   = bus_strobe && !bus_strobe_d;
  wire scale_commit_rise = scale_commit && !scale_commit_d;

  function [1:0] e2m1_exp;
    input [2:0] n;
    begin
      case (n)
        3'd2, 3'd5: e2m1_exp = 2'd1;
        3'd4, 3'd7: e2m1_exp = 2'd2;
        3'd6:       e2m1_exp = 2'd3;
        default:    e2m1_exp = 2'd0;
      endcase
    end
  endfunction

  function signed [8:0] mac_prod_e2m1;
    input [3:0] wn;
    input [3:0] an;
    reg         mw, ma;
    reg [2:0]   esum;
    reg [7:0]   base, pmag;
    begin
      if ((wn[2:0] == 3'd0) || (an[2:0] == 3'd0)) begin
        pmag = 8'd0;
      end else begin
        mw   = wn[0] && (wn[2] || wn[1]);
        ma   = an[0] && (an[2] || an[1]);
        esum = {1'b0, e2m1_exp(wn[2:0])} + {1'b0, e2m1_exp(an[2:0])};
        base = (mw && ma) ? 8'd9 : ((mw || ma) ? 8'd3 : 8'd1);
        pmag = base << esum;
      end
      mac_prod_e2m1 = (wn[3] ^ an[3]) ? -$signed({1'b0, pmag}) : $signed({1'b0, pmag});
    end
  endfunction

  wire mac_from_pend = (pend_col != 2'd0);
  wire [1:0] mac_col = mac_from_pend
                     ? ((pend_col == 2'd3) ? 2'd0 : pend_col)
                     : ((pack_phase == 2'd0) ? 2'd0 :
                        (pack_phase == 2'd1) ? 2'd2 : 2'd1);
  wire [3:0] mac_act = mac_from_pend ? act_buf0 : uio_in[3:0];

  wire [3:0] w_r0 = (mac_col == 2'd0) ? w[0] : ((mac_col == 2'd1) ? w[1] : w[2]);
  wire [3:0] w_r1 = (mac_col == 2'd0) ? w[3] : ((mac_col == 2'd1) ? w[4] : w[5]);
  wire [3:0] w_r2 = (mac_col == 2'd0) ? w[6] : ((mac_col == 2'd1) ? w[7] : w[8]);

  wire signed [8:0] p_r0 = mac_prod_e2m1(w_r0, mac_act);
  wire signed [8:0] p_r1 = mac_prod_e2m1(w_r1, mac_act);
  wire signed [8:0] p_r2 = mac_prod_e2m1(w_r2, mac_act);

  wire [3:0]         rsh       = 4'd0 - scale_shift[3:0];
  wire signed [22:0] shifted_l = {{7{acc[0][15]}}, acc[0]} << scale_shift[2:0];
  wire               left_ovf  = (shifted_l[22:15] != {8{acc[0][15]}});

  reg signed [15:0] scaled_out;
  reg               scaled_ovf;
  always @(*) begin
    if (!eff_scale_en || (scale_shift == 4'sd0)) begin
      scaled_out = acc[0];
      scaled_ovf = 1'b0;
    end else if (scale_shift[3]) begin
      scaled_out = acc[0] >>> rsh;
      scaled_ovf = 1'b0;
    end else if (left_ovf) begin
      scaled_out = acc[0][15] ? 16'sh8000 : 16'sh7FFF;
      scaled_ovf = 1'b1;
    end else begin
      scaled_out = shifted_l[15:0];
      scaled_ovf = 1'b0;
    end
  end

  integer i;
  always @(posedge clk) begin
    if (!rst_n) begin
      for (i = 0; i < 9; i = i + 1)
        w[i] <= 4'd0;
      acc[0]         <= 16'sd0;
      acc[1]         <= 16'sd0;
      acc[2]         <= 16'sd0;
      scale_shift    <= 4'sd0;
      act_buf0       <= 4'd0;
      state          <= ST_IDLE;
      pack_phase     <= 2'd0;
      pend_col       <= 2'd0;
      scale_idx      <= 2'd0;
      byte_cnt       <= 3'd0;
      perf_cycle     <= 3'd0;
      expect_scale   <= 1'b0;
      commit_pend    <= 1'b0;
      res_pkt_valid  <= 1'b0;
      ovf_flag       <= 1'b0;
      bus_strobe_d   <= 1'b0;
      scale_commit_d <= 1'b0;
    end else begin
      bus_strobe_d   <= bus_strobe;
      scale_commit_d <= scale_commit;

      if (state == ST_SCALE_OUT) begin
        acc[0] <= acc[1];
        acc[1] <= acc[2];
        acc[2] <= scaled_out;
        if (scaled_ovf)
          ovf_flag <= 1'b1;
        if (scale_idx == 2'd2) begin
          state         <= ST_IDLE;
          res_pkt_valid <= 1'b1;
          scale_idx     <= 2'd0;
        end else begin
          scale_idx <= scale_idx + 2'd1;
        end
      end else if (bus_dir) begin
        if (bus_strobe_rise) begin
          acc[0] <= {acc[1][7:0], acc[0][15:8]};
          acc[1] <= {acc[2][7:0], acc[1][15:8]};
          acc[2] <= {acc[0][7:0], acc[2][15:8]};
        end
      end else if (mac_from_pend) begin
        acc[0]   <= acc[0] + {{7{p_r0[8]}}, p_r0};
        acc[1]   <= acc[1] + {{7{p_r1[8]}}, p_r1};
        acc[2]   <= acc[2] + {{7{p_r2[8]}}, p_r2};
        if (pend_col == 2'd2)
          perf_cycle <= perf_cycle + 3'd1;
        pend_col <= 2'd0;
        if (commit_pend || scale_commit_rise) begin
          state         <= ST_SCALE_OUT;
          scale_idx     <= 2'd0;
          ovf_flag      <= 1'b0;
          res_pkt_valid <= 1'b0;
          commit_pend   <= 1'b0;
        end
      end else if (scale_commit_rise) begin
        state         <= ST_SCALE_OUT;
        scale_idx     <= 2'd0;
        ovf_flag      <= 1'b0;
        res_pkt_valid <= 1'b0;
      end else if (bus_strobe_rise) begin
        case (state)
          ST_IDLE: begin
            case (uio_in[7:6])
              CMD_PING: begin
                acc[0]        <= 16'hA55A;
                acc[1]        <= 16'sd0;
                acc[2]        <= 16'sd0;
                res_pkt_valid <= 1'b1;
              end
              CMD_LOAD_W: begin
                state         <= ST_LOAD_W;
                byte_cnt      <= 3'd0;
                res_pkt_valid <= 1'b0;
              end
              CMD_GEMM_STREAM: begin
                state         <= ST_STREAM_ACT;
                expect_scale  <= 1'b1;
                pack_phase    <= 2'd0;
                pend_col      <= 2'd0;
                commit_pend   <= 1'b0;
                res_pkt_valid <= 1'b0;
                perf_cycle    <= 3'd0;
              end
              CMD_CLEAR_ACC: begin
                acc[0]        <= 16'sd0;
                acc[1]        <= 16'sd0;
                acc[2]        <= 16'sd0;
                ovf_flag      <= 1'b0;
                perf_cycle    <= 3'd0;
                res_pkt_valid <= 1'b0;
              end
            endcase
          end

          ST_LOAD_W: begin
            case (byte_cnt)
              3'd0: begin
                w[0]     <= uio_in[3:0];
                w[1]     <= uio_in[7:4];
                byte_cnt <= 3'd1;
              end
              3'd1: begin
                w[2]     <= uio_in[3:0];
                w[3]     <= uio_in[7:4];
                byte_cnt <= 3'd2;
              end
              3'd2: begin
                w[4]     <= uio_in[3:0];
                w[5]     <= uio_in[7:4];
                byte_cnt <= 3'd3;
              end
              3'd3: begin
                w[6]     <= uio_in[3:0];
                w[7]     <= uio_in[7:4];
                byte_cnt <= 3'd4;
              end
              default: begin
                w[8]  <= uio_in[3:0];
                state <= ST_IDLE;
              end
            endcase
          end

          ST_STREAM_ACT: begin
            if (expect_scale) begin
              scale_shift  <= uio_in[3:0];
              expect_scale <= 1'b0;
            end else begin
              acc[0]   <= acc[0] + {{7{p_r0[8]}}, p_r0};
              acc[1]   <= acc[1] + {{7{p_r1[8]}}, p_r1};
              acc[2]   <= acc[2] + {{7{p_r2[8]}}, p_r2};
              act_buf0 <= uio_in[7:4];
              case (pack_phase)
                2'd0: begin
                  pend_col   <= 2'd1;
                  pack_phase <= 2'd1;
                end
                2'd1: begin
                  perf_cycle <= perf_cycle + 3'd1;
                  pend_col   <= 2'd3;
                  pack_phase <= 2'd2;
                end
                default: begin
                  pend_col   <= 2'd2;
                  pack_phase <= 2'd0;
                end
              endcase
            end
          end

          default: state <= ST_IDLE;
        endcase
      end
    end
  end

  assign uo_out[2:0] = perf_cycle;
  assign uo_out[3]   = res_pkt_valid;
  assign uo_out[4]   = (state == ST_SCALE_OUT);
  assign uo_out[5]   = ovf_flag;
  assign uo_out[7:6] = state;

  assign uio_out = acc[0][7:0];
  assign uio_oe  = {8{bus_dir}};

  wire _unused = &{ena, ui_in[4:3], 1'b0};

endmodule
