// Requantize int32 accumulator to int8 with optional ReLU.
// Matches python/quant.py: round-half-away-from-zero after
// (acc * multiplier) with total right shift of (shift + 31).

module requant_relu (
    input  wire signed [31:0] acc,
    input  wire        [31:0] multiplier,
    input  wire        [7:0]  shift,
    input  wire               relu_en,
    output reg  signed [7:0]  q_out
);
    wire signed [63:0] prod = acc * $signed({1'b0, multiplier});
    wire [7:0] total_shift = shift + 8'd31;

    reg signed [63:0] rounded;
    reg signed [63:0] shifted;
    reg signed [63:0] offset;

    always @(*) begin
        offset = 64'sd0;
        if (total_shift != 8'd0)
            offset = 64'sd1 <<< (total_shift - 8'd1);

        // Round half away from zero, matching python/quant.py.
        if (total_shift == 8'd0)
            shifted = prod;
        else if (prod >= 64'sd0)
            shifted = (prod + offset) >>> total_shift;
        else
            shifted = -(((-prod) + offset) >>> total_shift);

        if (shifted > 64'sd127)
            q_out = 8'sd127;
        else if (shifted < -64'sd128)
            q_out = -8'sd128;
        else
            q_out = shifted[7:0];

        if (relu_en && q_out[7])
            q_out = 8'sd0;
    end
endmodule
