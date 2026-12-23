`timescale 1ns/1ps

module tb_mac_pe;
    reg clk, rst_n, clear, en;
    reg signed [7:0] a_in, b_in;
    wire signed [7:0] a_out, b_out;
    wire signed [31:0] acc;
    integer errors;

    mac_pe dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .en(en),
        .a_in(a_in), .b_in(b_in), .a_out(a_out), .b_out(b_out), .acc(acc)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; clear = 0; en = 0; a_in = 0; b_in = 0; errors = 0;
        repeat (3) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        clear = 1; @(posedge clk); clear = 0;

        a_in = 8'sd7; b_in = -8'sd3; en = 1;
        @(posedge clk);
        a_in = -8'sd8; b_in = -8'sd8;
        @(posedge clk);
        en = 0;
        @(posedge clk);

        if (acc !== 32'sd43) begin
            $display("FAIL acc=%0d expected 43", acc);
            errors = errors + 1;
        end
        if (a_out !== -8'sd8 || b_out !== -8'sd8) begin
            $display("FAIL pass-through a_out=%0d b_out=%0d", a_out, b_out);
            errors = errors + 1;
        end

        if (errors == 0) $display("PASS tb_mac_pe");
        else $display("FAIL tb_mac_pe errors=%0d", errors);
        $finish;
    end
endmodule
