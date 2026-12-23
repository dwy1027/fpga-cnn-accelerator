`timescale 1ns/1ps

module tb_systolic_array;
    localparam N = 8;
    reg clk, rst_n, clear, en;
    reg signed [8*N-1:0] a_left, b_top;
    wire signed [32*N*N-1:0] acc_out;

    integer i, j, k, t, errors;
    integer A [0:7][0:7];
    integer B [0:7][0:7];
    integer C [0:7][0:7];
    integer got;
    reg signed [7:0] aval, bval;

    systolic_array #(.N(N)) dut (
        .clk(clk), .rst_n(rst_n), .clear(clear), .en(en),
        .a_left(a_left), .b_top(b_top), .acc_out(acc_out)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0; rst_n = 0; clear = 0; en = 0; a_left = 0; b_top = 0; errors = 0;
        for (i = 0; i < N; i = i + 1)
            for (j = 0; j < N; j = j + 1) begin
                A[i][j] = (i * 3 + j * 5) % 9 - 4;
                B[i][j] = (i * 7 + j * 2) % 11 - 5;
                C[i][j] = 0;
            end
        for (i = 0; i < N; i = i + 1)
            for (j = 0; j < N; j = j + 1)
                for (k = 0; k < N; k = k + 1)
                    C[i][j] = C[i][j] + A[i][k] * B[k][j];

        repeat (3) @(posedge clk);
        rst_n = 1;
        @(posedge clk);
        clear = 1; en = 0; @(posedge clk); clear = 0;

        for (t = 0; t < N + 16; t = t + 1) begin
            a_left = 0; b_top = 0;
            for (i = 0; i < N; i = i + 1) begin
                if (t >= i && (t - i) < N) begin
                    aval = A[i][t-i];
                    a_left[8*i +: 8] = aval;
                end
            end
            for (j = 0; j < N; j = j + 1) begin
                if (t >= j && (t - j) < N) begin
                    bval = B[t-j][j];
                    b_top[8*j +: 8] = bval;
                end
            end
            en = 1;
            @(posedge clk);
        end
        en = 0;
        @(posedge clk);

        for (i = 0; i < N; i = i + 1)
            for (j = 0; j < N; j = j + 1) begin
                got = $signed(acc_out[32*(i*N+j) +: 32]);
                if (got !== C[i][j]) begin
                    $display("FAIL C[%0d][%0d] got %0d exp %0d", i, j, got, C[i][j]);
                    errors = errors + 1;
                end
            end

        if (errors == 0) $display("PASS tb_systolic_array");
        else $display("FAIL tb_systolic_array errors=%0d", errors);
        $finish;
    end
endmodule
