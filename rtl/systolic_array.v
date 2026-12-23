// Parameterizable NxN output-stationary systolic MAC array.
// Left edge injects A, top edge injects B. Accumulators stay in the PEs.

module systolic_array #(
    parameter N = 8
) (
    input  wire                    clk,
    input  wire                    rst_n,
    input  wire                    clear,
    input  wire                    en,
    input  wire signed [8*N-1:0]   a_left,
    input  wire signed [8*N-1:0]   b_top,
    output wire signed [32*N*N-1:0] acc_out
);
    wire signed [7:0] a_bus [0:N-1][0:N];
    wire signed [7:0] b_bus [0:N][0:N-1];

    genvar i, j;
    generate
        for (i = 0; i < N; i = i + 1) begin : gen_a_left
            assign a_bus[i][0] = a_left[8*i +: 8];
        end
        for (j = 0; j < N; j = j + 1) begin : gen_b_top
            assign b_bus[0][j] = b_top[8*j +: 8];
        end
        for (i = 0; i < N; i = i + 1) begin : gen_row
            for (j = 0; j < N; j = j + 1) begin : gen_col
                wire signed [31:0] acc_ij;
                mac_pe u_pe (
                    .clk   (clk),
                    .rst_n (rst_n),
                    .clear (clear),
                    .en    (en),
                    .a_in  (a_bus[i][j]),
                    .b_in  (b_bus[i][j]),
                    .a_out (a_bus[i][j+1]),
                    .b_out (b_bus[i+1][j]),
                    .acc   (acc_ij)
                );
                assign acc_out[32*(i*N+j) +: 32] = acc_ij;
            end
        end
    endgenerate
endmodule
