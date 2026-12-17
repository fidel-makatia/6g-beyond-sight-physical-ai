`timescale 1ns / 1ps
// =============================================================================
// Module : nlos_ekf_axis_dma_top
// Project: Deliverable 3 (`6g-beyond-sight-physical-ai`) — 12.0 GHz FR3
//          Blind-Corner NLOS Virtual-Mirror Kinematic Kalman Tracker &
//          Division-Free Time-to-Collision (`TTC`) Accelerator (`II = 1`, `Q4.11`)
// Target : Real Digital AUP-ZU3 (AMD Zynq UltraScale+ XCZU3EG-2SFVC784E)
//
// 1,024-Beat Frame Format on `s_axis` (128 bits = 8 x int16 Q4.11/beat):
//   - 32 independent 32-step blind-corner encounters per frame (`1,024` steps
//     = `8,192` int16 words), processed at full 128-bit `II = 1` (1 step/clock,
//     ~6.83 us for 32 encounters = ~0.21 us per 32-step encounter!).
//   - Automatic modulo-32 `track_rst_in` pulse on `step_idx[4:0] == 5'd0`.
// =============================================================================

module nlos_ekf_axis_dma_top #(
    parameter integer C_S_AXI_ADDR_WIDTH = 8,
    parameter integer C_S_AXI_DATA_WIDTH = 32
)(
    input  wire                          aclk,
    input  wire                          aresetn,

    input  wire [127:0]                  s_axis_tdata,
    input  wire [15:0]                   s_axis_tkeep,
    input  wire                          s_axis_tvalid,
    output wire                          s_axis_tready,
    input  wire                          s_axis_tlast,

    output wire [127:0]                  m_axis_tdata,
    output wire [15:0]                   m_axis_tkeep,
    output wire                          m_axis_tvalid,
    input  wire                          m_axis_tready,
    output wire                          m_axis_tlast,

    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                          S_AXI_AWVALID,
    output reg                           S_AXI_AWREADY,
    input  wire [C_S_AXI_DATA_WIDTH-1:0] S_AXI_WDATA,
    input  wire [3:0]                    S_AXI_WSTRB,
    input  wire                          S_AXI_WVALID,
    output reg                           S_AXI_WREADY,
    output wire [1:0]                    S_AXI_BRESP,
    output reg                           S_AXI_BVALID,
    input  wire                          S_AXI_BREADY,
    input  wire [C_S_AXI_ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                          S_AXI_ARVALID,
    output reg                           S_AXI_ARREADY,
    output reg  [C_S_AXI_DATA_WIDTH-1:0] S_AXI_RDATA,
    output wire [1:0]                    S_AXI_RRESP,
    output reg                           S_AXI_RVALID,
    input  wire                          S_AXI_RREADY,

    output wire [3:0]                    pl_led
);

    assign S_AXI_BRESP  = 2'b00;
    assign S_AXI_RRESP  = 2'b00;
    assign m_axis_tkeep = 16'hFFFF;

    reg [15:0] cfg_out_beats;
    reg        soft_clear_pulse;

    reg [127:0] fifo_mem [0:63];
    reg [5:0]   fifo_wptr;
    reg [5:0]   fifo_rptr;
    reg [6:0]   fifo_count;

    wire fifo_almost_full = (fifo_count >= 7'd48);
    assign s_axis_tready  = aresetn && (!fifo_almost_full);

    wire s_fire = s_axis_tvalid && s_axis_tready;
    wire m_fire = m_axis_tvalid && m_axis_tready;

    // -------------------------------------------------------------------------
    // 1. 128-Bit II=1 Input Stage & Modulo-32 Encounter Track Reset Generator
    // -------------------------------------------------------------------------
    reg [11:0]        step_idx;
    reg               dut_valid_in_r;
    reg               dut_trk_rst_r;
    reg signed [15:0] in_w0, in_w1, in_w2, in_w3, in_w4, in_w5, in_w6, in_w7;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            step_idx       <= 12'd0;
            dut_valid_in_r <= 1'b0;
            dut_trk_rst_r  <= 1'b0;
            in_w0 <= 16'sd0; in_w1 <= 16'sd0; in_w2 <= 16'sd0; in_w3 <= 16'sd0;
            in_w4 <= 16'sd0; in_w5 <= 16'sd0; in_w6 <= 16'sd0; in_w7 <= 16'sd0;
        end else begin
            dut_valid_in_r <= 1'b0;
            dut_trk_rst_r  <= 1'b0;
            if (s_fire) begin
                dut_valid_in_r <= 1'b1;
                dut_trk_rst_r  <= (step_idx[4:0] == 5'd0);
                in_w0 <= $signed(s_axis_tdata[ 15:  0]);
                in_w1 <= $signed(s_axis_tdata[ 31: 16]);
                in_w2 <= $signed(s_axis_tdata[ 47: 32]);
                in_w3 <= $signed(s_axis_tdata[ 63: 48]);
                in_w4 <= $signed(s_axis_tdata[ 79: 64]);
                in_w5 <= $signed(s_axis_tdata[ 95: 80]);
                in_w6 <= $signed(s_axis_tdata[111: 96]);
                in_w7 <= $signed(s_axis_tdata[127:112]);
                if (s_axis_tlast || (step_idx == (cfg_out_beats[11:0] - 12'd1)))
                    step_idx <= 12'd0;
                else
                    step_idx <= step_idx + 12'd1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Simulink HDL Coder Generated Division-Free Q4.11 NLOS EKF + TTC Core
    // -------------------------------------------------------------------------
    wire               dut_ce_out;
    wire               dut_valid_out;
    wire signed [15:0] out_w0, out_w1, out_w2, out_w3, out_w4, out_w5, out_w6, out_w7;

    NLOS_EKF_TTC_DUT u_nlos_ekf_ttc_core (
        .clk           (aclk),
        .reset         ((!aresetn) || soft_clear_pulse),
        .clk_enable    (1'b1),
        .valid_in      (dut_valid_in_r),
        .track_rst_in  (dut_trk_rst_r),
        .ego_y_q11     (in_w0),
        .ego_vy_q11    (in_w1),
        .mirror_w_q11  (in_w2),
        .r_nlos_q11    (in_w3),
        .sin_az_q11    (in_w4),
        .cos_az_q11    (in_w5),
        .vr_nlos_q11   (in_w6),
        .snr_valid_q11 (in_w7),
        .ce_out        (dut_ce_out),
        .valid_out     (dut_valid_out),
        .x_est_q11     (out_w0),
        .y_est_q11     (out_w1),
        .vx_est_q11    (out_w2),
        .x_meas_q11    (out_w3),
        .y_meas_q11    (out_w4),
        .risk_q11      (out_w5),
        .brake_q11     (out_w6),
        .hits_q11      (out_w7)
    );

    wire [127:0] dut_word128 = {out_w7, out_w6, out_w5, out_w4, out_w3, out_w2, out_w1, out_w0};

    // -------------------------------------------------------------------------
    // 3. 64-Deep 128-Bit Elastic Output FIFO
    // -------------------------------------------------------------------------
    reg [15:0] pkt_out_cnt;
    assign m_axis_tvalid = (fifo_count != 7'd0);
    assign m_axis_tdata  = fifo_mem[fifo_rptr];
    assign m_axis_tlast  = m_axis_tvalid && (pkt_out_cnt == (cfg_out_beats - 16'd1));

    wire fifo_push = dut_valid_out && (fifo_count < 7'd64);
    wire fifo_pop  = m_fire;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            fifo_wptr   <= 6'd0;
            fifo_rptr   <= 6'd0;
            fifo_count  <= 7'd0;
            pkt_out_cnt <= 16'd0;
        end else begin
            if (fifo_push) begin
                fifo_mem[fifo_wptr] <= dut_word128;
                fifo_wptr <= fifo_wptr + 6'd1;
            end
            if (fifo_pop) begin
                fifo_rptr <= fifo_rptr + 6'd1;
                if (pkt_out_cnt == (cfg_out_beats - 16'd1))
                    pkt_out_cnt <= 16'd0;
                else
                    pkt_out_cnt <= pkt_out_cnt + 16'd1;
            end
            case ({fifo_push, fifo_pop})
                2'b10: fifo_count <= fifo_count + 7'd1;
                2'b01: fifo_count <= fifo_count - 7'd1;
                default: fifo_count <= fifo_count;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 4. Registered 128-Bit/Clock GF(2) Linear IEEE 802.3 Streaming CRC-32
    // -------------------------------------------------------------------------
    function [31:0] next_crc32_128b;
        input [31:0]  crc_in;
        input [127:0] data_128;
        reg   [31:0]  c;
        reg   [7:0]   b_val;
        integer       bi, ki;
        begin
            c = crc_in;
            for (bi = 0; bi < 16; bi = bi + 1) begin
                b_val = data_128[bi*8 +: 8];
                c = c ^ {24'd0, b_val};
                for (ki = 0; ki < 8; ki = ki + 1)
                    c = c[0] ? ((c >> 1) ^ 32'hEDB88320) : (c >> 1);
            end
            next_crc32_128b = c;
        end
    endfunction

    reg [31:0] in_beats_cnt, out_beats_cnt, active_cycles_cnt, crc32_state;
    reg        timer_run, done_sticky;
    reg        crc_v_r;
    reg [127:0] crc_d_r;

    always @(posedge aclk) begin
        if (!aresetn || soft_clear_pulse) begin
            in_beats_cnt      <= 32'd0;
            out_beats_cnt     <= 32'd0;
            active_cycles_cnt <= 32'd0;
            timer_run         <= 1'b0;
            done_sticky       <= 1'b0;
            crc_v_r           <= 1'b0;
            crc_d_r           <= 128'd0;
            crc32_state       <= 32'hFFFF_FFFF;
        end else begin
            crc_v_r <= dut_valid_out;
            crc_d_r <= dut_word128;
            if (crc_v_r) begin
                crc32_state <= next_crc32_128b(crc32_state, crc_d_r);
            end
            if (s_fire) begin
                in_beats_cnt <= in_beats_cnt + 32'd1;
                if (!timer_run && !done_sticky) begin
                    timer_run         <= 1'b1;
                    active_cycles_cnt <= 32'd1;
                end
            end
            if (timer_run) begin
                if (m_fire && m_axis_tlast) begin
                    timer_run   <= 1'b0;
                    done_sticky <= 1'b1;
                end else if (!(s_fire && (in_beats_cnt == 32'd0))) begin
                    active_cycles_cnt <= active_cycles_cnt + 32'd1;
                end
            end
            if (m_fire) begin
                out_beats_cnt <= out_beats_cnt + 32'd1;
            end
        end
    end

    wire [31:0] stream_crc32_final = ~crc32_state;

    // -------------------------------------------------------------------------
    // 5. AXI4-Lite Slave Register Map (@ 0x8000_0000)
    // -------------------------------------------------------------------------
    reg [C_S_AXI_ADDR_WIDTH-1:0] awaddr_lat;
    reg                          aw_got, w_got;
    reg [C_S_AXI_DATA_WIDTH-1:0] wdata_lat;

    always @(posedge aclk) begin
        if (!aresetn) begin
            S_AXI_AWREADY <= 1'b0; S_AXI_WREADY <= 1'b0; S_AXI_BVALID <= 1'b0;
            S_AXI_ARREADY <= 1'b0; S_AXI_RVALID <= 1'b0; S_AXI_RDATA  <= 32'd0;
            aw_got <= 1'b0; w_got <= 1'b0; awaddr_lat <= 8'd0; wdata_lat <= 32'd0;
            soft_clear_pulse <= 1'b0;
            cfg_out_beats    <= 16'd1024;
        end else begin
            soft_clear_pulse <= 1'b0;
            S_AXI_AWREADY    <= 1'b0;
            S_AXI_WREADY     <= 1'b0;

            if (S_AXI_AWVALID && !aw_got && !S_AXI_BVALID) begin
                S_AXI_AWREADY <= 1'b1; awaddr_lat <= S_AXI_AWADDR; aw_got <= 1'b1;
            end
            if (S_AXI_WVALID && !w_got && !S_AXI_BVALID) begin
                S_AXI_WREADY <= 1'b1; wdata_lat <= S_AXI_WDATA; w_got <= 1'b1;
            end
            if (aw_got && w_got && !S_AXI_BVALID) begin
                case (awaddr_lat[7:2])
                    6'h00: soft_clear_pulse <= wdata_lat[0];
                    6'h02: cfg_out_beats    <= wdata_lat[15:0];
                    default: ;
                endcase
                aw_got <= 1'b0; w_got <= 1'b0; S_AXI_BVALID <= 1'b1;
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end

            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[7:2])
                    6'h00: S_AXI_RDATA <= 32'd0;
                    6'h01: S_AXI_RDATA <= {17'd0, fifo_count, 5'd0, done_sticky, s_axis_tready, timer_run};
                    6'h02: S_AXI_RDATA <= {16'd0, cfg_out_beats};
                    6'h03: S_AXI_RDATA <= active_cycles_cnt;
                    6'h04: S_AXI_RDATA <= 32'h6B51_1200;
                    6'h05: S_AXI_RDATA <= in_beats_cnt;
                    6'h06: S_AXI_RDATA <= out_beats_cnt;
                    6'h07: S_AXI_RDATA <= stream_crc32_final;
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end

    reg [23:0] hb_cnt;
    always @(posedge aclk) begin
        if (!aresetn) hb_cnt <= 24'd0;
        else          hb_cnt <= hb_cnt + 24'd1;
    end
    assign pl_led = {hb_cnt[23], done_sticky, timer_run, (stream_crc32_final != 32'd0)};

endmodule
