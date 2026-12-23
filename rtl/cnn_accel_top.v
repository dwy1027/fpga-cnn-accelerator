// MNIST CNN inference accelerator.
// 8x8 int8 systolic MAC array, on-chip activation/weight buffers,
// layer FSM, and AXI4-Lite host interface.

module cnn_accel_top #(
    parameter ARRAY_N = 8
) (
    input  wire        clk,
    input  wire        rst_n,

    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,

    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    output wire        irq
);
    localparam ACT_DEPTH = 8192;
    localparam WGT_DEPTH = 16384;
    localparam BIAS_DEPTH = 64;

    localparam REG_CTRL           = 8'h00;
    localparam REG_STATUS         = 8'h04;
    localparam REG_IMG_ADDR       = 8'h08;
    localparam REG_IMG_DATA       = 8'h0C;
    localparam REG_WGT_ADDR       = 8'h10;
    localparam REG_WGT_DATA       = 8'h14;
    localparam REG_BIAS_ADDR      = 8'h18;
    localparam REG_BIAS_DATA      = 8'h1C;
    localparam REG_RQ_CONV1_MULT  = 8'h20;
    localparam REG_RQ_CONV1_SHIFT = 8'h24;
    localparam REG_RQ_CONV2_MULT  = 8'h28;
    localparam REG_RQ_CONV2_SHIFT = 8'h2C;
    localparam REG_RESULT         = 8'h30;
    localparam REG_CYCLES         = 8'h34;
    localparam REG_LOGIT_IDX      = 8'h38;
    localparam REG_LOGIT_DATA     = 8'h3C;
    localparam REG_VERSION        = 8'h40;

    localparam S_IDLE       = 5'd0;
    localparam S_GEMM_CLEAR = 5'd1;
    localparam S_GEMM_RUN   = 5'd2;
    localparam S_GEMM_NEXTK = 5'd3;
    localparam S_GEMM_WB    = 5'd4;
    localparam S_GEMM_NEXTN = 5'd5;
    localparam S_GEMM_NEXTM = 5'd6;
    localparam S_POOL_RD    = 5'd7;
    localparam S_POOL_WR    = 5'd8;
    localparam S_ARGMAX     = 5'd9;
    localparam S_DONE       = 5'd10;
    localparam S_LAYER_NEXT = 5'd11;

    wire        reg_we, reg_re;
    wire [7:0]  reg_addr;
    wire [31:0] reg_wdata;
    reg  [31:0] reg_rdata;

    axi_lite_slave #(.ADDR_W(8)) u_axi (
        .clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(s_axi_awaddr), .s_axi_awvalid(s_axi_awvalid), .s_axi_awready(s_axi_awready),
        .s_axi_wdata(s_axi_wdata), .s_axi_wstrb(s_axi_wstrb), .s_axi_wvalid(s_axi_wvalid), .s_axi_wready(s_axi_wready),
        .s_axi_bresp(s_axi_bresp), .s_axi_bvalid(s_axi_bvalid), .s_axi_bready(s_axi_bready),
        .s_axi_araddr(s_axi_araddr), .s_axi_arvalid(s_axi_arvalid), .s_axi_arready(s_axi_arready),
        .s_axi_rdata(s_axi_rdata), .s_axi_rresp(s_axi_rresp), .s_axi_rvalid(s_axi_rvalid), .s_axi_rready(s_axi_rready),
        .reg_we(reg_we), .reg_re(reg_re), .reg_addr(reg_addr), .reg_wdata(reg_wdata), .reg_rdata(reg_rdata)
    );

    reg        busy, done;
    reg [31:0] cycle_cnt;
    reg [3:0]  result_cls;
    reg [12:0] img_addr;
    reg [13:0] wgt_addr;
    reg [5:0]  bias_addr;
    reg [3:0]  logit_idx;
    reg [31:0] rq_conv1_mult, rq_conv2_mult;
    reg [7:0]  rq_conv1_shift, rq_conv2_shift;
    reg        start_pulse;

    assign irq = done;

    // Activation buffers (ping-pong), weights, biases, logits.
    reg               act0_we, act1_we, wgt_we, bias_we, logit_we;
    reg  [12:0]       act0_waddr, act0_raddr, act1_waddr, act1_raddr;
    reg  [13:0]       wgt_waddr, wgt_raddr;
    reg  [5:0]        bias_waddr, bias_raddr;
    reg  [3:0]        logit_waddr, logit_raddr;
    reg  signed [7:0] act0_wdata, act1_wdata, wgt_wdata;
    reg  signed [31:0] bias_wdata, logit_wdata;
    wire signed [7:0] act0_rdata, act1_rdata, wgt_rdata;
    wire signed [31:0] bias_rdata, logit_rdata;

    sp_ram #(.WIDTH(8), .DEPTH(ACT_DEPTH), .ADDR_W(13)) u_act0 (
        .clk(clk), .we(act0_we), .waddr(act0_waddr), .wdata(act0_wdata),
        .raddr(act0_raddr), .rdata(act0_rdata)
    );
    sp_ram #(.WIDTH(8), .DEPTH(ACT_DEPTH), .ADDR_W(13)) u_act1 (
        .clk(clk), .we(act1_we), .waddr(act1_waddr), .wdata(act1_wdata),
        .raddr(act1_raddr), .rdata(act1_rdata)
    );
    sp_ram #(.WIDTH(8), .DEPTH(WGT_DEPTH), .ADDR_W(14)) u_wgt (
        .clk(clk), .we(wgt_we), .waddr(wgt_waddr), .wdata(wgt_wdata),
        .raddr(wgt_raddr), .rdata(wgt_rdata)
    );
    sp_ram #(.WIDTH(32), .DEPTH(BIAS_DEPTH), .ADDR_W(6)) u_bias (
        .clk(clk), .we(bias_we), .waddr(bias_waddr), .wdata(bias_wdata),
        .raddr(bias_raddr), .rdata(bias_rdata)
    );
    sp_ram #(.WIDTH(32), .DEPTH(16), .ADDR_W(4)) u_logit (
        .clk(clk), .we(logit_we), .waddr(logit_waddr), .wdata(logit_wdata),
        .raddr(logit_raddr), .rdata(logit_rdata)
    );

    // Host register writes / reads.
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            img_addr <= 13'd0;
            wgt_addr <= 14'd0;
            bias_addr <= 6'd0;
            logit_idx <= 4'd0;
            rq_conv1_mult <= 32'd0;
            rq_conv2_mult <= 32'd0;
            rq_conv1_shift <= 8'd0;
            rq_conv2_shift <= 8'd0;
            start_pulse <= 1'b0;
        end else begin
            start_pulse <= 1'b0;
            if (reg_we && !busy) begin
                case (reg_addr)
                    REG_CTRL: if (reg_wdata[0]) start_pulse <= 1'b1;
                    REG_IMG_ADDR: img_addr <= reg_wdata[12:0];
                    REG_WGT_ADDR: wgt_addr <= reg_wdata[13:0];
                    REG_BIAS_ADDR: bias_addr <= reg_wdata[5:0];
                    REG_LOGIT_IDX: logit_idx <= reg_wdata[3:0];
                    REG_RQ_CONV1_MULT: rq_conv1_mult <= reg_wdata;
                    REG_RQ_CONV1_SHIFT: rq_conv1_shift <= reg_wdata[7:0];
                    REG_RQ_CONV2_MULT: rq_conv2_mult <= reg_wdata;
                    REG_RQ_CONV2_SHIFT: rq_conv2_shift <= reg_wdata[7:0];
                    REG_IMG_DATA: img_addr <= img_addr + 13'd1;
                    REG_WGT_DATA: wgt_addr <= wgt_addr + 14'd1;
                    REG_BIAS_DATA: bias_addr <= bias_addr + 6'd1;
                    default: ;
                endcase
            end
        end
    end

    always @(*) begin
        case (reg_addr)
            REG_CTRL:           reg_rdata = 32'd0;
            REG_STATUS:         reg_rdata = {30'd0, done, busy};
            REG_IMG_ADDR:       reg_rdata = {19'd0, img_addr};
            REG_IMG_DATA:       reg_rdata = {{24{act0_rdata[7]}}, act0_rdata};
            REG_WGT_ADDR:       reg_rdata = {18'd0, wgt_addr};
            REG_WGT_DATA:       reg_rdata = {{24{wgt_rdata[7]}}, wgt_rdata};
            REG_BIAS_ADDR:      reg_rdata = {26'd0, bias_addr};
            REG_BIAS_DATA:      reg_rdata = bias_rdata;
            REG_RQ_CONV1_MULT:  reg_rdata = rq_conv1_mult;
            REG_RQ_CONV1_SHIFT: reg_rdata = {24'd0, rq_conv1_shift};
            REG_RQ_CONV2_MULT:  reg_rdata = rq_conv2_mult;
            REG_RQ_CONV2_SHIFT: reg_rdata = {24'd0, rq_conv2_shift};
            REG_RESULT:         reg_rdata = {28'd0, result_cls};
            REG_CYCLES:         reg_rdata = cycle_cnt;
            REG_LOGIT_IDX:      reg_rdata = {28'd0, logit_idx};
            REG_LOGIT_DATA:     reg_rdata = logit_rdata;
            REG_VERSION:        reg_rdata = 32'h0008_0001;
            default:            reg_rdata = 32'd0;
        endcase
    end

    // Layer / GEMM state.
    reg [4:0]  state;
    reg [2:0]  layer; // 0 conv1, 1 pool1, 2 conv2, 3 pool2, 4 fc
    reg        src_is_act1;
    reg        dst_is_act1;
    reg        is_fc;
    reg        relu_en;
    reg [5:0]  img_h, img_w, img_c_in, img_c_out;
    reg [12:0] gemm_m, gemm_k, gemm_n;
    reg [13:0] w_base;
    reg [5:0]  b_base;
    reg [12:0] m0, n0, k0;
    reg [3:0]  ktile;
    reg [7:0]  run_t, run_tmax;
    reg [3:0]  wb_i, wb_j;
    reg        sa_clear;
    wire       sa_en = (state == S_GEMM_RUN);
    reg [2:0]  pool_phase;
    reg signed [7:0] pool_max;
    reg [5:0]  pool_c, pool_oh, pool_ow;
    reg [3:0]  arg_i;
    reg signed [31:0] arg_best;
    reg [3:0]  arg_cls;
    reg        fill_primed, pool_primed, wb_primed, arg_primed;

    wire signed [8*ARRAY_N-1:0] a_left;
    wire signed [8*ARRAY_N-1:0] b_top;
    wire signed [32*ARRAY_N*ARRAY_N-1:0] acc_out;

    systolic_array #(.N(ARRAY_N)) u_sa (
        .clk(clk), .rst_n(rst_n),
        .clear(sa_clear), .en(sa_en),
        .a_left(a_left), .b_top(b_top),
        .acc_out(acc_out)
    );

    // Feeding is done from registered gather buffers filled before RUN.
    reg signed [7:0] a_tile [0:7][0:7];
    reg signed [7:0] b_tile [0:7][0:7];
    reg [3:0] fill_i, fill_k;
    reg       fill_is_b;
    localparam S_GEMM_FILL = 5'd12;

    wire [7:0] run_t_w = run_t;
    reg signed [8*ARRAY_N-1:0] a_left_r, b_top_r;
    assign a_left = a_left_r;
    assign b_top  = b_top_r;

    integer fi;
    always @(*) begin
        a_left_r = {8*ARRAY_N{1'b0}};
        b_top_r  = {8*ARRAY_N{1'b0}};
        if (state == S_GEMM_RUN) begin
            for (fi = 0; fi < ARRAY_N; fi = fi + 1) begin
                if ((run_t_w >= fi[7:0]) && ((run_t_w - fi[7:0]) < ktile) && ((m0 + fi) < gemm_m))
                    a_left_r[8*fi +: 8] = a_tile[fi][run_t_w - fi[7:0]];
                if ((run_t_w >= fi[7:0]) && ((run_t_w - fi[7:0]) < ktile) && ((n0 + fi) < gemm_n))
                    b_top_r[8*fi +: 8] = b_tile[run_t_w - fi[7:0]][fi];
            end
        end
    end

    // Fill address generation for current (fill_i, fill_k).
    wire [12:0] fill_m = m0 + fill_i;
    wire [5:0]  fill_oh = fill_m / img_w;
    wire [5:0]  fill_ow = fill_m % img_w;
    wire [12:0] fill_kidx = k0 + fill_k;
    wire [5:0]  fill_kw = fill_kidx % 6'd3;
    wire [5:0]  fill_kh = (fill_kidx / 6'd3) % 6'd3;
    wire [5:0]  fill_ic = fill_kidx / 6'd9;
    wire signed [6:0] fill_ih = $signed({1'b0, fill_oh}) + $signed({1'b0, fill_kh}) - 7'sd1;
    wire signed [6:0] fill_iw = $signed({1'b0, fill_ow}) + $signed({1'b0, fill_kw}) - 7'sd1;
    wire fill_inb = (fill_ih >= 0) && (fill_iw >= 0) &&
                    (fill_ih < $signed({1'b0, img_h})) && (fill_iw < $signed({1'b0, img_w}));
    wire fill_a_valid = ((m0 + {9'd0, fill_i}) < gemm_m) && ((k0 + {9'd0, fill_k}) < gemm_k);
    wire [12:0] fill_act_addr = (!fill_a_valid) ? 13'd0 :
        (is_fc ? fill_kidx :
        (fill_inb ? (fill_ic * img_h * img_w + fill_ih[5:0] * img_w + fill_iw[5:0]) : 13'd0));
    wire [13:0] fill_wgt_addr = is_fc ? (w_base + (n0 + fill_i) * gemm_k + fill_kidx)
        : (w_base + (((n0 + fill_i) * img_c_in + fill_ic) * 6'd3 + fill_kh) * 6'd3 + fill_kw);

    // Writeback helpers.
    wire wb_m_ok = ((m0 + {9'd0, wb_i}) < gemm_m);
    wire wb_n_ok = ((n0 + {9'd0, wb_j}) < gemm_n);
    wire signed [31:0] wb_acc = acc_out[32*(wb_i*ARRAY_N+wb_j) +: 32];
    wire signed [31:0] wb_sum = wb_acc + bias_rdata;
    wire [31:0] wb_mult = (layer == 3'd0) ? rq_conv1_mult : rq_conv2_mult;
    wire [7:0]  wb_shift = (layer == 3'd0) ? rq_conv1_shift : rq_conv2_shift;
    wire signed [7:0] wb_q;
    requant_relu u_rq (
        .acc(wb_sum),
        .multiplier(wb_mult),
        .shift(wb_shift),
        .relu_en(relu_en),
        .q_out(wb_q)
    );
    wire [12:0] wb_m = m0 + wb_i;
    wire [5:0]  wb_oh = wb_m / img_w;
    wire [5:0]  wb_ow = wb_m % img_w;
    wire [5:0]  wb_oc = n0 + wb_j;
    wire [12:0] wb_dst_addr = is_fc ? {9'd0, wb_j} : (wb_oc * img_h * img_w + wb_oh * img_w + wb_ow);

    // Pool address helpers.
    wire [5:0] pool_h = img_h;
    wire [5:0] pool_w = img_w;
    wire [5:0] pool_ih = pool_oh * 6'd2 + pool_phase[1];
    wire [5:0] pool_iw = pool_ow * 6'd2 + pool_phase[0];
    wire [12:0] pool_src_addr = pool_c * pool_h * pool_w + pool_ih * pool_w + pool_iw;
    wire [5:0] pool_oh_max = img_h >> 1;
    wire [5:0] pool_ow_max = img_w >> 1;
    wire [12:0] pool_dst_addr = pool_c * pool_oh_max * pool_ow_max + pool_oh * pool_ow_max + pool_ow;
    wire signed [7:0] pool_src_val = src_is_act1 ? act1_rdata : act0_rdata;

    // Address mux is separate from write-data mux so RAM reads cannot
    // combinationally feed back into the address that produced them.
    always @(*) begin
        act0_waddr = img_addr; act1_waddr = 13'd0;
        wgt_waddr = wgt_addr;
        bias_waddr = bias_addr;
        logit_waddr = 4'd0;
        act0_raddr = img_addr; act1_raddr = 13'd0;
        wgt_raddr = wgt_addr; bias_raddr = bias_addr; logit_raddr = logit_idx;

        if (reg_we && !busy && reg_addr == REG_IMG_DATA)
            act0_waddr = img_addr;
        if (reg_we && !busy && reg_addr == REG_WGT_DATA)
            wgt_waddr = wgt_addr;
        if (reg_we && !busy && reg_addr == REG_BIAS_DATA)
            bias_waddr = bias_addr;

        if (busy) begin
            if (state == S_GEMM_FILL) begin
                if (!fill_is_b) begin
                    if (src_is_act1) act1_raddr = fill_act_addr;
                    else             act0_raddr = fill_act_addr;
                end else begin
                    wgt_raddr = fill_wgt_addr;
                end
            end else if (state == S_GEMM_WB) begin
                bias_raddr = b_base + n0[5:0] + {2'd0, wb_j};
                if (is_fc)
                    logit_waddr = n0[3:0] + wb_j;
                else if (dst_is_act1)
                    act1_waddr = wb_dst_addr;
                else
                    act0_waddr = wb_dst_addr;
            end else if (state == S_POOL_RD) begin
                if (src_is_act1) act1_raddr = pool_src_addr;
                else             act0_raddr = pool_src_addr;
            end else if (state == S_POOL_WR) begin
                if (dst_is_act1) act1_waddr = pool_dst_addr;
                else             act0_waddr = pool_dst_addr;
            end else if (state == S_ARGMAX) begin
                logit_raddr = arg_i;
            end
        end
    end

    always @(*) begin
        act0_we = 1'b0; act1_we = 1'b0; wgt_we = 1'b0; bias_we = 1'b0; logit_we = 1'b0;
        act0_wdata = reg_wdata[7:0]; act1_wdata = 8'sd0;
        wgt_wdata = reg_wdata[7:0];
        bias_wdata = reg_wdata;
        logit_wdata = 32'sd0;

        if (reg_we && !busy && reg_addr == REG_IMG_DATA)
            act0_we = 1'b1;
        if (reg_we && !busy && reg_addr == REG_WGT_DATA)
            wgt_we = 1'b1;
        if (reg_we && !busy && reg_addr == REG_BIAS_DATA)
            bias_we = 1'b1;

        if (busy) begin
            if (state == S_POOL_WR) begin
                if (dst_is_act1) begin
                    act1_we = 1'b1;
                    act1_wdata = pool_max;
                end else begin
                    act0_we = 1'b1;
                    act0_wdata = pool_max;
                end
            end
            if (state == S_GEMM_WB && wb_primed && wb_m_ok && wb_n_ok) begin
                if (is_fc) begin
                    logit_we = 1'b1;
                    logit_wdata = wb_sum;
                end else if (dst_is_act1) begin
                    act1_we = 1'b1;
                    act1_wdata = wb_q;
                end else begin
                    act0_we = 1'b1;
                    act0_wdata = wb_q;
                end
            end
        end
    end

    // Main FSM.
    integer zi, zk;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;
            busy <= 1'b0;
            done <= 1'b0;
            cycle_cnt <= 32'd0;
            result_cls <= 4'd0;
            layer <= 3'd0;
            sa_clear <= 1'b0;
            m0 <= 13'd0; n0 <= 13'd0; k0 <= 13'd0;
            ktile <= 4'd0;
            run_t <= 8'd0; run_tmax <= 8'd0;
            wb_i <= 4'd0; wb_j <= 4'd0;
            fill_i <= 4'd0; fill_k <= 4'd0; fill_is_b <= 1'b0;
            pool_phase <= 3'd0; pool_max <= 8'sd0;
            pool_c <= 6'd0; pool_oh <= 6'd0; pool_ow <= 6'd0;
            arg_i <= 4'd0; arg_best <= 32'sd0; arg_cls <= 4'd0;
            fill_primed <= 1'b0; pool_primed <= 1'b0; wb_primed <= 1'b0; arg_primed <= 1'b0;
            src_is_act1 <= 1'b0; dst_is_act1 <= 1'b1;
            is_fc <= 1'b0; relu_en <= 1'b1;
            img_h <= 6'd28; img_w <= 6'd28; img_c_in <= 6'd1; img_c_out <= 6'd8;
            gemm_m <= 13'd784; gemm_k <= 13'd9; gemm_n <= 13'd8;
            w_base <= 14'd0; b_base <= 6'd0;
            for (zi = 0; zi < 8; zi = zi + 1)
                for (zk = 0; zk < 8; zk = zk + 1) begin
                    a_tile[zi][zk] <= 8'sd0;
                    b_tile[zk][zi] <= 8'sd0;
                end
        end else begin
            sa_clear <= 1'b0;

            if (busy)
                cycle_cnt <= cycle_cnt + 32'd1;

            case (state)
                S_IDLE: begin
                    if (start_pulse) begin
                        busy <= 1'b1;
                        done <= 1'b0;
                        cycle_cnt <= 32'd0;
                        layer <= 3'd0;
                        // conv1 setup
                        src_is_act1 <= 1'b0;
                        dst_is_act1 <= 1'b1;
                        is_fc <= 1'b0;
                        relu_en <= 1'b1;
                        img_h <= 6'd28; img_w <= 6'd28;
                        img_c_in <= 6'd1; img_c_out <= 6'd8;
                        gemm_m <= 13'd784; gemm_k <= 13'd9; gemm_n <= 13'd8;
                        w_base <= 14'd0; b_base <= 6'd0;
                        m0 <= 13'd0; n0 <= 13'd0; k0 <= 13'd0;
                        state <= S_GEMM_CLEAR;
                    end
                end

                S_GEMM_CLEAR: begin
                    sa_clear <= 1'b1;
                    k0 <= 13'd0;
                    fill_i <= 4'd0;
                    fill_k <= 4'd0;
                    fill_is_b <= 1'b0;
                    fill_primed <= 1'b0;
                    for (zi = 0; zi < 8; zi = zi + 1)
                        for (zk = 0; zk < 8; zk = zk + 1) begin
                            a_tile[zi][zk] <= 8'sd0;
                            b_tile[zk][zi] <= 8'sd0;
                        end
                    state <= S_GEMM_FILL;
                end

                S_GEMM_FILL: begin
                    // Registered RAM read: first cycle presents the address,
                    // second cycle captures rdata.
                    if (!fill_primed) begin
                        fill_primed <= 1'b1;
                    end else begin
                    fill_primed <= 1'b0;
                    if (!fill_is_b) begin
                        if ((m0 + fill_i) < gemm_m && (k0 + fill_k) < gemm_k) begin
                            if (is_fc)
                                a_tile[fill_i][fill_k] <= src_is_act1 ? act1_rdata : act0_rdata;
                            else if (fill_inb)
                                a_tile[fill_i][fill_k] <= src_is_act1 ? act1_rdata : act0_rdata;
                            else
                                a_tile[fill_i][fill_k] <= 8'sd0;
                        end else begin
                            a_tile[fill_i][fill_k] <= 8'sd0;
                        end
                        if (fill_k == 4'd7) begin
                            fill_k <= 4'd0;
                            if (fill_i == 4'd7) begin
                                fill_i <= 4'd0;
                                fill_is_b <= 1'b1;
                            end else
                                fill_i <= fill_i + 4'd1;
                        end else
                            fill_k <= fill_k + 4'd1;
                    end else begin
                        if ((n0 + fill_i) < gemm_n && (k0 + fill_k) < gemm_k)
                            b_tile[fill_k][fill_i] <= wgt_rdata;
                        else
                            b_tile[fill_k][fill_i] <= 8'sd0;
                        if (fill_k == 4'd7) begin
                            fill_k <= 4'd0;
                            if (fill_i == 4'd7) begin
                                fill_i <= 4'd0;
                                fill_is_b <= 1'b0;
                                // start systolic run
                                if ((gemm_k - k0) > 13'd8)
                                    ktile <= 4'd8;
                                else
                                    ktile <= gemm_k - k0;
                                run_t <= 8'd0;
                                if ((gemm_k - k0) > 13'd8)
                                    run_tmax <= 8'd8 + 8'd14;
                                else
                                    run_tmax <= (gemm_k - k0) + 8'd14;
                                state <= S_GEMM_RUN;
                            end else
                                fill_i <= fill_i + 4'd1;
                        end else
                            fill_k <= fill_k + 4'd1;
                    end
                    end
                end

                S_GEMM_RUN: begin
                    if (run_t + 8'd1 >= run_tmax) begin
                        state <= S_GEMM_NEXTK;
                    end else
                        run_t <= run_t + 8'd1;
                end

                S_GEMM_NEXTK: begin
                    if (k0 + 13'd8 >= gemm_k) begin
                        wb_i <= 4'd0;
                        wb_j <= 4'd0;
                        wb_primed <= 1'b0;
                        state <= S_GEMM_WB;
                    end else begin
                        k0 <= k0 + 13'd8;
                        fill_i <= 4'd0;
                        fill_k <= 4'd0;
                        fill_is_b <= 1'b0;
                        fill_primed <= 1'b0;
                        for (zi = 0; zi < 8; zi = zi + 1)
                            for (zk = 0; zk < 8; zk = zk + 1) begin
                                a_tile[zi][zk] <= 8'sd0;
                                b_tile[zk][zi] <= 8'sd0;
                            end
                        state <= S_GEMM_FILL;
                    end
                end

                S_GEMM_WB: begin
                    if (!wb_primed) begin
                        wb_primed <= 1'b1;
                    end else begin
                        wb_primed <= 1'b0;
                        if (wb_j == 4'd7) begin
                            wb_j <= 4'd0;
                            if (wb_i == 4'd7)
                                state <= S_GEMM_NEXTN;
                            else
                                wb_i <= wb_i + 4'd1;
                        end else
                            wb_j <= wb_j + 4'd1;
                    end
                end

                S_GEMM_NEXTN: begin
                    if (n0 + 13'd8 >= gemm_n) begin
                        n0 <= 13'd0;
                        state <= S_GEMM_NEXTM;
                    end else begin
                        n0 <= n0 + 13'd8;
                        state <= S_GEMM_CLEAR;
                    end
                end

                S_GEMM_NEXTM: begin
                    if (m0 + 13'd8 >= gemm_m) begin
                        state <= S_LAYER_NEXT;
                    end else begin
                        m0 <= m0 + 13'd8;
                        n0 <= 13'd0;
                        state <= S_GEMM_CLEAR;
                    end
                end

                S_LAYER_NEXT: begin
                    if (layer == 3'd0) begin
                        // pool1: act1 8x28x28 -> act0 8x14x14
                        layer <= 3'd1;
                        src_is_act1 <= 1'b1;
                        dst_is_act1 <= 1'b0;
                        img_h <= 6'd28; img_w <= 6'd28; img_c_in <= 6'd8;
                        pool_c <= 6'd0; pool_oh <= 6'd0; pool_ow <= 6'd0;
                        pool_phase <= 3'd0;
                        pool_primed <= 1'b0;
                        pool_max <= -8'sd128;
                        state <= S_POOL_RD;
                    end else if (layer == 3'd1) begin
                        // conv2
                        layer <= 3'd2;
                        src_is_act1 <= 1'b0;
                        dst_is_act1 <= 1'b1;
                        is_fc <= 1'b0;
                        relu_en <= 1'b1;
                        img_h <= 6'd14; img_w <= 6'd14;
                        img_c_in <= 6'd8; img_c_out <= 6'd16;
                        gemm_m <= 13'd196; gemm_k <= 13'd72; gemm_n <= 13'd16;
                        w_base <= 14'd72; b_base <= 6'd8;
                        m0 <= 13'd0; n0 <= 13'd0;
                        state <= S_GEMM_CLEAR;
                    end else if (layer == 3'd2) begin
                        // pool2: act1 16x14x14 -> act0 16x7x7
                        layer <= 3'd3;
                        src_is_act1 <= 1'b1;
                        dst_is_act1 <= 1'b0;
                        img_h <= 6'd14; img_w <= 6'd14; img_c_in <= 6'd16;
                        pool_c <= 6'd0; pool_oh <= 6'd0; pool_ow <= 6'd0;
                        pool_phase <= 3'd0;
                        pool_primed <= 1'b0;
                        pool_max <= -8'sd128;
                        state <= S_POOL_RD;
                    end else if (layer == 3'd3) begin
                        // fc
                        layer <= 3'd4;
                        src_is_act1 <= 1'b0;
                        dst_is_act1 <= 1'b0;
                        is_fc <= 1'b1;
                        relu_en <= 1'b0;
                        img_h <= 6'd7; img_w <= 6'd7;
                        img_c_in <= 6'd16; img_c_out <= 6'd10;
                        gemm_m <= 13'd1; gemm_k <= 13'd784; gemm_n <= 13'd10;
                        w_base <= 14'd1224; b_base <= 6'd24;
                        m0 <= 13'd0; n0 <= 13'd0;
                        state <= S_GEMM_CLEAR;
                    end else begin
                        arg_i <= 4'd0;
                        arg_best <= 32'sh8000_0000;
                        arg_cls <= 4'd0;
                        arg_primed <= 1'b0;
                        state <= S_ARGMAX;
                    end
                end

                S_POOL_RD: begin
                    if (!pool_primed) begin
                        pool_primed <= 1'b1;
                    end else begin
                        pool_primed <= 1'b0;
                        if (pool_phase == 3'd0)
                            pool_max <= pool_src_val;
                        else if (pool_src_val > pool_max)
                            pool_max <= pool_src_val;
                        if (pool_phase == 3'd3)
                            state <= S_POOL_WR;
                        else
                            pool_phase <= pool_phase + 3'd1;
                    end
                end

                S_POOL_WR: begin
                    pool_phase <= 3'd0;
                    pool_max <= -8'sd128;
                    if (pool_ow + 6'd1 >= pool_ow_max) begin
                        pool_ow <= 6'd0;
                        if (pool_oh + 6'd1 >= pool_oh_max) begin
                            pool_oh <= 6'd0;
                            if (pool_c + 6'd1 >= img_c_in)
                                state <= S_LAYER_NEXT;
                            else
                                pool_c <= pool_c + 6'd1;
                        end else
                            pool_oh <= pool_oh + 6'd1;
                    end else
                        pool_ow <= pool_ow + 6'd1;
                    if (!(pool_ow + 6'd1 >= pool_ow_max &&
                          pool_oh + 6'd1 >= pool_oh_max &&
                          pool_c + 6'd1 >= img_c_in)) begin
                        pool_primed <= 1'b0;
                        state <= S_POOL_RD;
                    end
                end

                S_ARGMAX: begin
                    if (!arg_primed) begin
                        arg_primed <= 1'b1;
                    end else if (arg_i == 4'd0) begin
                        arg_best <= logit_rdata;
                        arg_cls <= 4'd0;
                        arg_i <= 4'd1;
                        arg_primed <= 1'b0;
                    end else begin
                        if (logit_rdata > arg_best) begin
                            arg_best <= logit_rdata;
                            arg_cls <= arg_i;
                        end
                        if (arg_i == 4'd9) begin
                            result_cls <= (logit_rdata > arg_best) ? arg_i : arg_cls;
                            state <= S_DONE;
                        end else begin
                            arg_i <= arg_i + 4'd1;
                            arg_primed <= 1'b0;
                        end
                    end
                end

                S_DONE: begin
                    busy <= 1'b0;
                    done <= 1'b1;
                    state <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
