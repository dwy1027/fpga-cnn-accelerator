#!/usr/bin/env bash
# Yosys resource estimates. Board place-and-route, timing, and power are not measured.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${ROOT}/results"
mkdir -p "${OUT}" "${ROOT}/build/yosys"

RTL="${ROOT}/rtl/mac_pe.v ${ROOT}/rtl/systolic_array.v ${ROOT}/rtl/requant_relu.v ${ROOT}/rtl/sp_ram.v ${ROOT}/rtl/axi_lite_slave.v ${ROOT}/rtl/cnn_accel_top.v"

{
  echo "command: yosys RTL elaboration stat (proc/opt/memory -nomap)"
  yosys -p "read_verilog ${RTL}; hierarchy -top cnn_accel_top; proc; opt; memory -nomap; opt; stat"
} > "${OUT}/yosys_rtl_stat.txt" 2>&1

{
  echo "command: yosys synth_ice40 -top cnn_accel_top"
  yosys -p "read_verilog ${RTL}; hierarchy -top cnn_accel_top; synth_ice40 -top cnn_accel_top; stat"
} > "${OUT}/yosys_ice40_stat.txt" 2>&1

# Keep a compact copy of the final statistics blocks for the README.
python3 - <<'PY'
from pathlib import Path
for name in ("yosys_rtl_stat.txt", "yosys_ice40_stat.txt"):
    p = Path("results") / name
    text = p.read_text(errors="replace")
    idx = text.rfind("Printing statistics.")
    summary = Path("results") / name.replace("_stat.txt", "_summary.txt")
    header = text.splitlines()[0] if text else ""
    body = text[idx:] if idx >= 0 else text[-4000:]
    summary.write_text(header + "\n" + body)
    print(f"wrote {summary}")
PY

echo "FPGA board timing and power: not measured"
