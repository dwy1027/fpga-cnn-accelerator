`timescale 1ns/1ps

module tb_sp_ram;
    reg clk, we;
    reg [3:0] waddr, raddr;
    reg [7:0] wdata;
    wire [7:0] rdata;
    integer errors;

    sp_ram #(.WIDTH(8), .DEPTH(16), .ADDR_W(4)) dut (
        .clk(clk), .we(we), .waddr(waddr), .wdata(wdata),
        .raddr(raddr), .rdata(rdata)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; we = 0; waddr = 0; raddr = 0; wdata = 0; errors = 0;
        @(posedge clk);
        we = 1; waddr = 4'd3; wdata = 8'hA5;
        @(posedge clk);
        we = 0; raddr = 4'd3;
        @(posedge clk);
        #1;
        if (rdata !== 8'hA5) begin
            $display("FAIL rdata=%h", rdata);
            errors = errors + 1;
        end
        if (errors == 0) $display("PASS tb_sp_ram");
        else $display("FAIL tb_sp_ram errors=%0d", errors);
        $finish;
    end
endmodule
