// Verilator host for cnn_accel_top. Loads hex weights/images over AXI4-Lite,
// runs inference, and prints class, cycle count, and logits.

#include "Vcnn_accel_top.h"
#include "verilated.h"

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static vluint64_t main_time = 0;
double sc_time_stamp() { return main_time; }

static void tick(Vcnn_accel_top* top) {
    top->clk = 0;
    top->eval();
    top->clk = 1;
    top->eval();
    main_time++;
}

static void axi_idle(Vcnn_accel_top* top) {
    top->s_axi_awvalid = 0;
    top->s_axi_wvalid = 0;
    top->s_axi_bready = 1;
    top->s_axi_arvalid = 0;
    top->s_axi_rready = 1;
}

static void axi_write(Vcnn_accel_top* top, uint8_t addr, uint32_t data) {
    top->s_axi_awaddr = addr;
    top->s_axi_awvalid = 1;
    top->s_axi_wdata = data;
    top->s_axi_wstrb = 0xF;
    top->s_axi_wvalid = 1;
    top->s_axi_bready = 1;
    for (int i = 0; i < 64; i++) {
        tick(top);
        if (top->s_axi_bvalid) {
            top->s_axi_awvalid = 0;
            top->s_axi_wvalid = 0;
            tick(top);
            return;
        }
    }
    std::cerr << "AXI write timeout addr=0x" << std::hex << int(addr) << std::dec << "\n";
    std::exit(2);
}

static uint32_t axi_read(Vcnn_accel_top* top, uint8_t addr) {
    top->s_axi_araddr = addr;
    top->s_axi_arvalid = 1;
    top->s_axi_rready = 1;
    for (int i = 0; i < 64; i++) {
        tick(top);
        if (top->s_axi_rvalid) {
            uint32_t v = top->s_axi_rdata;
            top->s_axi_arvalid = 0;
            tick(top);
            return v;
        }
    }
    std::cerr << "AXI read timeout addr=0x" << std::hex << int(addr) << std::dec << "\n";
    std::exit(2);
}

static std::vector<uint32_t> load_hex(const std::string& path, bool as32) {
    std::ifstream in(path);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        std::exit(2);
    }
    std::vector<uint32_t> vals;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        uint32_t v = std::stoul(line, nullptr, 16);
        if (!as32) v &= 0xFF;
        vals.push_back(v);
    }
    return vals;
}

static uint32_t load_hex_u32_file_line(const std::string& path, int line_idx) {
    auto v = load_hex(path, true);
    return v.at(line_idx);
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    std::string weight_dir = "weights";
    std::string image_hex;
    int max_cycles = 5000000;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--weights" && i + 1 < argc) weight_dir = argv[++i];
        else if (a == "--image" && i + 1 < argc) image_hex = argv[++i];
        else if (a == "--max-cycles" && i + 1 < argc) max_cycles = std::stoi(argv[++i]);
    }
    if (image_hex.empty()) {
        std::cerr << "usage: Vcnn_accel_top --image img.hex [--weights dir]\n";
        return 2;
    }

    Vcnn_accel_top* top = new Vcnn_accel_top;
    top->rst_n = 0;
    top->clk = 0;
    axi_idle(top);
    top->eval();
    for (int i = 0; i < 4; i++) tick(top);
    top->rst_n = 1;
    for (int i = 0; i < 2; i++) tick(top);

    auto weights = load_hex(weight_dir + "/weights.hex", false);
    auto biases = load_hex(weight_dir + "/biases.hex", true);
    uint32_t c1m = load_hex_u32_file_line(weight_dir + "/requant.hex", 0);
    uint32_t c1s = load_hex_u32_file_line(weight_dir + "/requant.hex", 1);
    uint32_t c2m = load_hex_u32_file_line(weight_dir + "/requant.hex", 2);
    uint32_t c2s = load_hex_u32_file_line(weight_dir + "/requant.hex", 3);
    auto image = load_hex(image_hex, false);

    axi_write(top, 0x10, 0);
    for (uint32_t w : weights) axi_write(top, 0x14, w);
    axi_write(top, 0x18, 0);
    for (uint32_t b : biases) axi_write(top, 0x1C, b);
    axi_write(top, 0x20, c1m);
    axi_write(top, 0x24, c1s);
    axi_write(top, 0x28, c2m);
    axi_write(top, 0x2C, c2s);
    axi_write(top, 0x08, 0);
    for (uint32_t p : image) axi_write(top, 0x0C, p);

    axi_write(top, 0x00, 1);

    int waited = 0;
    uint32_t status = 0;
    while (waited < max_cycles) {
        status = axi_read(top, 0x04);
        if (status & 0x2) break;
        waited++;
    }
    if (!(status & 0x2)) {
        std::cerr << "inference timeout status=" << status << "\n";
        return 3;
    }

    uint32_t pred = axi_read(top, 0x30) & 0xF;
    uint32_t cycles = axi_read(top, 0x34);
    std::cout << "pred " << pred << " cycles " << cycles << " logits";
    for (int i = 0; i < 10; i++) {
        axi_write(top, 0x38, i);
        uint32_t logit = axi_read(top, 0x3C);
        std::cout << " " << int32_t(logit);
    }
    std::cout << "\n";

    top->final();
    delete top;
    return 0;
}
