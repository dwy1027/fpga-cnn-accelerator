# FPGA CNN Inference Accelerator

An int8 convolutional neural network inference accelerator in Verilog, built around a parameterizable 8×8 systolic MAC array. The repository includes a small MNIST CNN trained in PyTorch, a bit-exact integer golden model, RTL simulation, unit tests, and Yosys resource estimates.

## Motivation

Convolution and fully connected layers are dominated by multiply-accumulate (MAC) work. A systolic array keeps those MACs busy by streaming operands through a regular mesh of processing elements, which is the structure described by Kung and later used in CNN accelerators such as Eyeriss and the Google TPU. This project is a compact, simulatable version of that idea: int8 arithmetic, on-chip buffers, a layer controller, and a host register interface.

## Architecture

```
                 AXI4-Lite host
                      |
              +-------v--------+
              | Register file  |
              | CTRL / STATUS  |
              +-------+--------+
                      |
              +-------v--------+
              | Layer FSM      |
              | conv / pool/FC |
              +--+-----+----+--+
                 |     |    |
        +--------v-+ +-v--+ +v---------+
        | Act SRAM | |Wgt | | Bias/    |
        | pingpong | |SRAM| | logits   |
        +----+-----+ +--+-+ +----+-----+
             |          |        |
        +----v----------v--------v----+
        | 8x8 systolic MAC array      |
        | int8 x int8 -> int32 acc    |
        +--------------+--------------+
                       |
              +--------v--------+
              | Requant + ReLU  |
              | 2x2 max-pool    |
              +-----------------+
```

Dataflow:

1. The host writes int8 weights, int32 biases, requantization parameters, and a quantized 28×28 image over AXI4-Lite.
2. Convolution and the final classifier are mapped to tiled GEMM. Each 8×8 output tile is gathered into local A/B buffers, then streamed through the systolic array with Kung-style skew.
3. Accumulators stay in the processing elements (output-stationary). After the K dimension is finished, the controller adds bias, requantizes to int8, and optionally applies ReLU.
4. Max-pool and argmax run as separate FSM passes. The predicted class and cycle count are read back from registers.

Network mapped onto the accelerator:

| Stage | Shape |
| --- | --- |
| Input | 1×28×28 int8 |
| Conv1 3×3 pad 1, ReLU, 2×2 pool | 8×14×14 |
| Conv2 3×3 pad 1, ReLU, 2×2 pool | 16×7×7 |
| FC | 10 int32 logits |

Quantization follows the integer-arithmetic-only scheme of Jacob et al.: symmetric int8 activations and weights, int32 bias and accumulators, and a fixed-point multiplier plus right shift for requantization.

## Repository layout

```
rtl/                 Verilog modules
tb/                  Icarus Verilog unit testbenches
sim/verilator_main.cpp
python/              training, quantization, golden model, evaluation
scripts/synth_yosys.sh
results/             measured outputs from the commands below
.github/workflows/ci.yml
Makefile
```

Datasets, trained weights, and simulation binaries are generated locally and are not committed.

## Build, run, and test

Install the HDL tools and create a Python environment:

```bash
sudo apt-get install -y verilator iverilog yosys
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# CPU wheels, if needed:
# .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

Common targets:

```bash
make train          # download MNIST, train, export hex weights
make lint           # Verilator lint
make test           # Icarus unit tests
make sim            # Verilator inference on a test subset
make synth          # Yosys resource estimates
make results        # full measured flow
make ci             # lint, tests, short train, 8-image RTL check, synth
```

`make train` writes `weights/*.hex` and `weights/quant_params.json`. `make sim` rebuilds the Verilator model, exports quantized test images, and checks RTL logits against the golden model.

## Results

Every number below was produced in this environment. Raw command output is stored under `results/`.

Training and full-test accuracy (`results/train_metrics.txt`, `results/fp32_accuracy.txt`, `results/golden_accuracy.txt`):

| Model | Test images | Accuracy |
| --- | --- | --- |
| FP32 PyTorch CNN | 10000 | 0.984200 (9842/10000) |
| Bit-exact int8 golden model | 10000 | 0.983800 (9838/10000) |

RTL simulation on the first 100 MNIST test images (`results/rtl_sim.txt`):

| Check | Result |
| --- | --- |
| Bit-exact logit mismatches vs golden model | 0 |
| RTL accuracy | 0.990000 (99/100) |
| Accelerator cycles / image | 275050 |
| Host wall time for 100 images | 12.114 s |

The cycle count is identical for every image because the controller schedule is data-independent.

CPU reference on 1000 test images, batch size 1 (`results/cpu_reference.txt`):

| Implementation | Accuracy | Time / image | Throughput |
| --- | --- | --- | --- |
| NumPy int8 golden model | 0.980000 | 5.186092 ms | 192.823425 images/s |
| PyTorch FP32 | 0.981000 | 0.711255 ms | 1405.964816 images/s |

The accelerator is reported in cycles, not images/s, because the FPGA clock was not measured. At a clock frequency `f`, throughput would be `f / 275050` images/s. That conversion is left for a board measurement.

Yosys iCE40 synthesis of `cnn_accel_top` (`results/yosys_ice40_summary.txt`):

| Resource | Count |
| --- | --- |
| SB_LUT4 | 27641 |
| SB_DFF / SB_DFFR / SB_DFFES / SB_DFFER / SB_DFFS / SB_DFFSR | 4638 |
| SB_CARRY | 4853 |
| SB_RAM40_4K | 68 |
| SB_MAC16 | 0 (multipliers mapped to logic in this flow) |

RTL elaboration (`results/yosys_rtl_summary.txt`) reports 64 `mac_pe` instances, each with one `$mul`, plus five `$mem_v2` memories. Those 64 array multipliers are the DSP-equivalent MAC count of the 8×8 engine.

FPGA board timing and power: **not measured**. See `results/not_measured.txt`.

## Limitations

- The controller is specialized to this MNIST topology (two 3×3 convolutions, 2×2 pools, one FC layer).
- GEMM tiles are gathered serially from single-port RAMs, so utilization of the 64 MACs is well below peak.
- There is no board wrapper, pin constraint file, or measured Fmax.
- Host traffic uses AXI4-Lite register writes rather than a DMA engine.
- Yosys iCE40 mapping did not pack the int8 multipliers into `SB_MAC16` cells.

## Tech Stack

- Verilog RTL for the MAC array, buffers, controller, and AXI4-Lite slave
- Python, PyTorch, and NumPy for training, quantization, and the golden model
- Verilator for lint and cycle-accurate inference simulation
- Icarus Verilog for unit testbenches
- Yosys for generic elaboration and iCE40 resource estimates
- GNU Make and GitHub Actions for the build and CI entry points

## References

1. H. T. Kung, “Why Systolic Architectures?,” *IEEE Computer*, vol. 15, no. 1, pp. 37–46, Jan. 1982. [https://doi.org/10.1109/MC.1982.1653825](https://doi.org/10.1109/MC.1982.1653825)
2. Y.-H. Chen, T. Krishna, J. S. Emer, and V. Sze, “Eyeriss: An Energy-Efficient Reconfigurable Accelerator for Deep Convolutional Neural Networks,” *IEEE Journal of Solid-State Circuits*, vol. 52, no. 1, pp. 127–138, Jan. 2017. [https://doi.org/10.1109/JSSC.2016.2616357](https://doi.org/10.1109/JSSC.2016.2616357)
3. N. P. Jouppi et al., “In-Datacenter Performance Analysis of a Tensor Processing Unit,” *Proceedings of the 44th Annual International Symposium on Computer Architecture (ISCA)*, 2017. [https://doi.org/10.1145/3079856.3080246](https://doi.org/10.1145/3079856.3080246)
4. B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, “Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference,” *CVPR*, 2018, pp. 2704–2713. [https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)
5. Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, “Gradient-Based Learning Applied to Document Recognition,” *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, Nov. 1998. [https://doi.org/10.1109/5.726791](https://doi.org/10.1109/5.726791)
6. Y. LeCun, C. Cortes, and C. J. C. Burges, “The MNIST Database of Handwritten Digits.” [http://yann.lecun.com/exdb/mnist/](http://yann.lecun.com/exdb/mnist/)
7. Verilator. [https://verilator.org](https://verilator.org)
8. Icarus Verilog. [https://steveicarus.github.io/iverilog/](https://steveicarus.github.io/iverilog/)
9. Yosys Open SYnthesis Suite. [https://yosyshq.net/yosys/](https://yosyshq.net/yosys/)
10. PyTorch. [https://pytorch.org](https://pytorch.org)
11. ARM AMBA AXI and ACE Protocol Specification, AXI4-Lite. [https://developer.arm.com/documentation/ihi0022/latest](https://developer.arm.com/documentation/ihi0022/latest)

## License

MIT License. Copyright (c) 2026 Wenyu Dong.
