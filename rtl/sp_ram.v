// Simple dual-port RAM: synchronous write and synchronous read.
// Registered read maps cleanly onto FPGA block RAM in Yosys.

module sp_ram #(
    parameter WIDTH  = 8,
    parameter DEPTH  = 1024,
    parameter ADDR_W = 10
) (
    input  wire                 clk,
    input  wire                 we,
    input  wire [ADDR_W-1:0]    waddr,
    input  wire [WIDTH-1:0]     wdata,
    input  wire [ADDR_W-1:0]    raddr,
    output reg  [WIDTH-1:0]     rdata
);
    reg [WIDTH-1:0] mem [0:DEPTH-1];
    integer init_i;

    initial begin
        for (init_i = 0; init_i < DEPTH; init_i = init_i + 1)
            mem[init_i] = {WIDTH{1'b0}};
        rdata = {WIDTH{1'b0}};
    end

    always @(posedge clk) begin
        if (we)
            mem[waddr] <= wdata;
        rdata <= mem[raddr];
    end
endmodule
