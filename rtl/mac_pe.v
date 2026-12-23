// Output-stationary processing element: signed int8 MAC into int32.
// a flows left-to-right, b flows top-to-bottom (Kung systolic style).

module mac_pe (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear,
    input  wire               en,
    input  wire signed [7:0]  a_in,
    input  wire signed [7:0]  b_in,
    output reg  signed [7:0]  a_out,
    output reg  signed [7:0]  b_out,
    output reg  signed [31:0] acc
);
    wire signed [15:0] prod = a_in * b_in;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            a_out <= 8'sd0;
            b_out <= 8'sd0;
            acc   <= 32'sd0;
        end else begin
            a_out <= a_in;
            b_out <= b_in;
            if (clear)
                acc <= 32'sd0;
            else if (en)
                acc <= acc + {{16{prod[15]}}, prod};
        end
    end
endmodule
