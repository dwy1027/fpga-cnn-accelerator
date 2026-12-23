// Minimal AXI4-Lite slave wrapping a 32-bit register file.
// Register reads are combinational from reg_addr. Two wait cycles are
// inserted so a registered RAM read can settle before rdata is captured.

module axi_lite_slave #(
    parameter ADDR_W = 8
) (
    input  wire                 clk,
    input  wire                 rst_n,

    input  wire [ADDR_W-1:0]    s_axi_awaddr,
    input  wire                 s_axi_awvalid,
    output reg                  s_axi_awready,
    input  wire [31:0]          s_axi_wdata,
    input  wire [3:0]           s_axi_wstrb,
    input  wire                 s_axi_wvalid,
    output reg                  s_axi_wready,
    output reg  [1:0]           s_axi_bresp,
    output reg                  s_axi_bvalid,
    input  wire                 s_axi_bready,

    input  wire [ADDR_W-1:0]    s_axi_araddr,
    input  wire                 s_axi_arvalid,
    output reg                  s_axi_arready,
    output reg  [31:0]          s_axi_rdata,
    output reg  [1:0]           s_axi_rresp,
    output reg                  s_axi_rvalid,
    input  wire                 s_axi_rready,

    output reg                  reg_we,
    output reg                  reg_re,
    output reg  [ADDR_W-1:0]    reg_addr,
    output reg  [31:0]          reg_wdata,
    input  wire [31:0]          reg_rdata
);
    localparam RD_IDLE  = 2'd0;
    localparam RD_WAIT  = 2'd1;
    localparam RD_WAIT2 = 2'd2;
    localparam RD_RESP  = 2'd3;

    reg aw_hold;
    reg w_hold;
    reg [ADDR_W-1:0] awaddr_hold;
    reg [31:0] wdata_hold;
    reg [1:0] rd_state;

    wire write_fire = (aw_hold | (s_axi_awvalid & s_axi_awready)) &
                      (w_hold  | (s_axi_wvalid  & s_axi_wready)) &
                      ~s_axi_bvalid;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s_axi_awready <= 1'b0;
            s_axi_wready  <= 1'b0;
            s_axi_bresp   <= 2'b00;
            s_axi_bvalid  <= 1'b0;
            s_axi_arready <= 1'b0;
            s_axi_rdata   <= 32'd0;
            s_axi_rresp   <= 2'b00;
            s_axi_rvalid  <= 1'b0;
            aw_hold       <= 1'b0;
            w_hold        <= 1'b0;
            awaddr_hold   <= {ADDR_W{1'b0}};
            wdata_hold    <= 32'd0;
            rd_state      <= RD_IDLE;
            reg_we        <= 1'b0;
            reg_re        <= 1'b0;
            reg_addr      <= {ADDR_W{1'b0}};
            reg_wdata     <= 32'd0;
        end else begin
            reg_we <= 1'b0;
            reg_re <= 1'b0;

            s_axi_awready <= ~aw_hold & ~s_axi_bvalid;
            s_axi_wready  <= ~w_hold  & ~s_axi_bvalid;

            if (s_axi_awvalid && s_axi_awready) begin
                aw_hold     <= 1'b1;
                awaddr_hold <= s_axi_awaddr;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                w_hold     <= 1'b1;
                wdata_hold <= s_axi_wdata;
            end

            if (write_fire) begin
                reg_we       <= 1'b1;
                reg_addr     <= (aw_hold ? awaddr_hold : s_axi_awaddr);
                reg_wdata    <= (w_hold  ? wdata_hold  : s_axi_wdata);
                aw_hold      <= 1'b0;
                w_hold       <= 1'b0;
                s_axi_bvalid <= 1'b1;
                s_axi_bresp  <= 2'b00;
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid <= 1'b0;
            end

            case (rd_state)
                RD_IDLE: begin
                    s_axi_arready <= 1'b1;
                    if (s_axi_arvalid && s_axi_arready) begin
                        s_axi_arready <= 1'b0;
                        reg_re        <= 1'b1;
                        reg_addr      <= s_axi_araddr;
                        rd_state      <= RD_WAIT;
                    end
                end
                RD_WAIT: begin
                    s_axi_arready <= 1'b0;
                    rd_state      <= RD_WAIT2;
                end
                RD_WAIT2: begin
                    s_axi_arready <= 1'b0;
                    s_axi_rdata   <= reg_rdata;
                    s_axi_rresp   <= 2'b00;
                    s_axi_rvalid  <= 1'b1;
                    rd_state      <= RD_RESP;
                end
                RD_RESP: begin
                    s_axi_arready <= 1'b0;
                    if (s_axi_rvalid && s_axi_rready) begin
                        s_axi_rvalid <= 1'b0;
                        rd_state     <= RD_IDLE;
                    end
                end
                default: rd_state <= RD_IDLE;
            endcase
        end
    end
endmodule
