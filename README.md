<div align="center">

# Energy Is All We Need
### Beyond FLOPs in Model-Heterogeneous Federated Learning

Prototype-aware pruning ? Energy-aware local training

<img src="assets/overview.svg" alt="Heterogeneous clients exchange prototypes with an energy-aware server" width="900">

</div>

A compact research implementation combining **PASP**, which prunes channels using prototype alignment, with **EATS**, which allocates local epochs using measured GPU energy and prototype contribution.

## Setup

Use Python 3.11 and an NVIDIA GPU with CUDA and NVML energy-counter support. Install a matching CUDA build of PyTorch and torchvision, then:

```bash
pip install -r requirements.txt
python prepare_data.py --download
python run.py --check
```

The preparation script downloads public data and reconstructs the fixed client partition from an image-free index manifest. Downloaded images and generated training files stay local.

## Run

```bash
python run.py --method all          # component ablation, sequentially
python run.py --method all --resume # continue an interrupted run
python plot.py                     # accuracy versus measured GPU energy
```

For one method, use `--method pasp_eats` (the default), `fedproto`, `pasp`, or `eats` with a fresh `--output` directory. Use `--device-id` to select a GPU, `--data-root` for prepared data, and `--output` for a new result directory. Settings live in [`configs/default.json`](configs/default.json).

Each method saves round logs, immutable checkpoints, validation history, and a final held-out evaluation. Runs refuse to overwrite completed outputs. The plot uses the energy coordinate at each validation evaluation. Dashed segments mark provisional observations after the last completed checkpoint.

## Implementation notes

- Clients use different model architectures and exchange class prototypes. PASP operates on supported batch-normalized channel groups; the CNN without batch normalization is unchanged.
- Local training uses cross-entropy plus per-example prototype MSE. PASP scoring uses class-mean squared L2 distances. The package preserves these objectives from the current experimental implementation.
- EATS uses signed cosine/distance alignment, exponential moving averages, measured energy, and bounded epoch allocation. All methods share the same data, initialization rule, and evaluation split.
- The fixed partition pools the source training and test collections before client allocation. Its validation/test subsets are disjoint from client training. This partition **differs from the source benchmark's official train/test split**.
- Energy covers measured GPU windows for local training, pruning, server operations, and validation. CPU, network, checkpoint I/O, and unmetered work are excluded. A minimum measurement window is applied consistently; background GPU activity can affect measurements.

## Layout

```text
configs/         default settings and evaluation indices
runtime/         training, scheduling, pruning, and measurement
prepare_data.py  reconstruct the client partition
run.py           training and checkpoint continuation
plot.py          observed accuracy?energy curves
```

The bundled configuration covers the included implementation and its component ablations. See [NOTICE](NOTICE) for upstream attribution and licensing.
