`timescale 1ns/1ps

module tb_requant_relu;
    reg signed [31:0] acc;
    reg [31:0] multiplier;
    reg [7:0] shift;
    reg relu_en;
    wire signed [7:0] q_out;
    integer errors;

    requant_relu dut (
        .acc(acc), .multiplier(multiplier), .shift(shift),
        .relu_en(relu_en), .q_out(q_out)
    );

    task check;
        input signed [7:0] exp;
        begin
            #1;
            if (q_out !== exp) begin
                $display("FAIL acc=%0d mult=%0d shift=%0d relu=%0d got=%0d exp=%0d",
                         acc, multiplier, shift, relu_en, q_out, exp);
                errors = errors + 1;
            end
        end
    endtask

    initial begin
        errors = 0;
        // Identity-like: multiplier = 2^30, shift = 0 => divide by 2 after *2^30? 
        // total_shift = 31, so (acc * 2^30 + 2^30) >> 31 ~= acc/2 rounded.
        multiplier = 32'd1073741824; // 2^30
        shift = 8'd0;
        relu_en = 1'b0;

        acc = 32'sd10; check(8'sd5);
        acc = -32'sd10; check(-8'sd5);
        acc = 32'sd1; check(8'sd1);  // 0.5 rounds away from zero -> 1
        acc = -32'sd1; check(-8'sd1);

        relu_en = 1'b1;
        acc = -32'sd10; check(8'sd0);

        // Saturation
        relu_en = 1'b0;
        multiplier = 32'd2147483647;
        shift = 8'd0;
        acc = 32'sd1000; check(8'sd127);
        acc = -32'sd1000; check(-8'sd128);

        if (errors == 0) $display("PASS tb_requant_relu");
        else $display("FAIL tb_requant_relu errors=%0d", errors);
        $finish;
    end
endmodule
