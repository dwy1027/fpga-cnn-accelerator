`timescale 1ns/1ps

module tb_requant_rand;
    reg signed [31:0] acc;
    reg [31:0] multiplier;
    reg [7:0] shift;
    reg relu_en;
    wire signed [7:0] q_out;
    integer fd, r, errors, n;
    integer acc_i, mult_i, shift_i, relu_i, exp_i;
    reg signed [7:0] exp;

    requant_relu dut (
        .acc(acc), .multiplier(multiplier), .shift(shift),
        .relu_en(relu_en), .q_out(q_out)
    );

    initial begin
        errors = 0; n = 0;
        fd = $fopen("build/requant_vectors.txt", "r");
        if (fd == 0) begin
            $display("FAIL cannot open vectors");
            $finish;
        end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%d %d %d %d %d\n", acc_i, mult_i, shift_i, relu_i, exp_i);
            if (r == 5) begin
                acc = acc_i;
                multiplier = mult_i;
                shift = shift_i[7:0];
                relu_en = relu_i[0];
                exp = exp_i[7:0];
                #1;
                n = n + 1;
                if (q_out !== exp) begin
                    $display("FAIL acc=%0d mult=%0d shift=%0d relu=%0d got=%0d exp=%0d",
                             acc, multiplier, shift, relu_en, q_out, exp);
                    errors = errors + 1;
                    if (errors > 10) begin
                        $display("FAIL tb_requant_rand too many errors");
                        $finish;
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("PASS tb_requant_rand n=%0d", n);
        else $display("FAIL tb_requant_rand errors=%0d", errors);
        $finish;
    end
endmodule
