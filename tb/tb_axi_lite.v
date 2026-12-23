`timescale 1ns/1ps

module tb_axi_lite;
    reg clk, rst_n;
    reg [7:0] awaddr, araddr;
    reg awvalid, wvalid, bready, arvalid, rready;
    reg [31:0] wdata;
    reg [3:0] wstrb;
    wire awready, wready, bvalid, arready, rvalid, irq;
    wire [1:0] bresp, rresp;
    wire [31:0] rdata;
    integer errors;

    cnn_accel_top dut (
        .clk(clk), .rst_n(rst_n),
        .s_axi_awaddr(awaddr), .s_axi_awvalid(awvalid), .s_axi_awready(awready),
        .s_axi_wdata(wdata), .s_axi_wstrb(wstrb), .s_axi_wvalid(wvalid), .s_axi_wready(wready),
        .s_axi_bresp(bresp), .s_axi_bvalid(bvalid), .s_axi_bready(bready),
        .s_axi_araddr(araddr), .s_axi_arvalid(arvalid), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(rresp), .s_axi_rvalid(rvalid), .s_axi_rready(rready),
        .irq(irq)
    );

    always #5 clk = ~clk;

    task axi_write;
        input [7:0] addr;
        input [31:0] data;
        begin
            @(posedge clk);
            awaddr <= addr; awvalid <= 1'b1;
            wdata <= data; wvalid <= 1'b1; wstrb <= 4'hF; bready <= 1'b1;
            while (!(awready && wready)) @(posedge clk);
            @(posedge clk);
            awvalid <= 1'b0; wvalid <= 1'b0;
            while (!bvalid) @(posedge clk);
            @(posedge clk);
        end
    endtask

    task axi_read;
        input [7:0] addr;
        output [31:0] data;
        begin
            @(posedge clk);
            araddr <= addr; arvalid <= 1'b1; rready <= 1'b1;
            while (!arready) @(posedge clk);
            @(posedge clk);
            arvalid <= 1'b0;
            while (!rvalid) @(posedge clk);
            data = rdata;
            @(posedge clk);
        end
    endtask

    reg [31:0] rd;
    initial begin
        clk = 0; rst_n = 0; errors = 0;
        awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
        awaddr = 0; araddr = 0; wdata = 0; wstrb = 0;
        repeat (4) @(posedge clk);
        rst_n = 1;
        repeat (2) @(posedge clk);

        axi_read(8'h40, rd);
        if (rd !== 32'h0008_0001) begin
            $display("FAIL VERSION got %h", rd);
            errors = errors + 1;
        end

        axi_write(8'h08, 32'd3);
        axi_read(8'h08, rd);
        if (rd !== 32'd3) begin
            $display("FAIL IMG_ADDR got %0d", rd);
            errors = errors + 1;
        end

        if (errors == 0) $display("PASS tb_axi_lite");
        else $display("FAIL tb_axi_lite errors=%0d", errors);
        $finish;
    end
endmodule
