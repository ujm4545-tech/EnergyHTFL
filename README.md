<div align="center">

<h1>Energy Is All We Need</h1>
<h3>Beyond FLOPs in Model-Heterogeneous Federated Learning</h3>

<p><strong>NeurIPS 2026 &middot; Poster</strong></p>

<p>
Sercan Yesilkoy<sup>*</sup> &middot; Yunseok Kang<sup>*</sup> &middot; Yoon-Ho Choi<br>
<sup>*</sup> Equal contribution (co-first authors).<br>
Pusan National University
</p>

<p>
<a href="https://neurips.cc/virtual/2026/poster/151795"><img src="https://img.shields.io/badge/NeurIPS-2026%20Poster-684EA6" alt="NeurIPS 2026 Poster"></a>
<img src="https://img.shields.io/badge/Paper-Coming%20soon-lightgrey" alt="Paper: coming soon">
</p>

<p>
<a href="#framework">Framework</a> &nbsp;|&nbsp;
<a href="#quick-start">Quick Start</a> &nbsp;|&nbsp;
<a href="#citation">Citation</a>
</p>

</div>

Research code for **Energy Is All We Need: Beyond FLOPs in Model-Heterogeneous Federated Learning**, accepted as a **NeurIPS 2026 Poster**.

> **PASP adapts model structure. EATS adapts local training effort.** Together, they coordinate heterogeneous clients through shared prototypes and measured GPU energy.

## Framework

Clients keep their local data and train models with different architectures. They share class prototypes with the server, which aggregates a common reference. Our framework combines two complementary components:

| Component | Where it acts | What it controls |
| --- | --- | --- |
| **PASP** | Local client | Which structural units to retain |
| **EATS** | Server | How many local epochs to allocate |

### PASP: Prototype-Aware Structured Pruning

<p align="center">
  <a href="assets/pasp-framework.png"><img src="assets/pasp-framework.png" alt="PASP: prototype alignment, importance scoring, ranking, and dependency-aware structural removal" width="1100"></a>
</p>

PASP uses the shared prototype reference to identify structural units that matter for representation alignment. It measures the sensitivity of a prototype-alignment loss to each unit's gate, ranks the resulting importance scores, and physically removes low-scoring units together with their dependent tensors.

For a structural gate $`g_j`$, the importance principle illustrated above is

```math
S_j = \lvert g_j\rvert\left\lvert\frac{\partial\mathcal{L}_{\mathrm{proto}}}{\partial g_j}\right\rvert.
```

The released channel-pruning implementation uses batch-normalization scales as gates and accumulates absolute gradients across scoring batches:

```math
S_j = \lvert\gamma_j\rvert\sum_b\left\lvert\frac{\partial\mathcal{L}_{\mathrm{proto}}^{(b)}}{\partial\gamma_j}\right\rvert.
```

The alignment objective compares class-mean features with their corresponding global prototypes. Structural removal follows each architecture's channel dependencies so that the remaining tensors form a valid model.

*The figure illustrates the broader structural-pruning framework. The bundled runtime supports FedAvgCNN, GoogLeNet, MobileNetV2, and ResNet101; pruning acts on supported batch-normalized groups. The CNN without batch normalization is unchanged, and ViT pruning is not included in this release.*

### EATS: Energy-Aware Training Scheduling

<p align="center">
  <a href="assets/eats-framework.png"><img src="assets/eats-framework.png" alt="EATS: EMA profile memory, feasible epoch ranking, prefix selection, and local epoch allocation" width="1000"></a>
</p>

EATS assigns local training effort using historical prototype alignment and measured GPU energy. The four steps in the figure form a feedback loop:

1. **Maintain EMA profiles.** Track prototype-alignment quality $`q_k(e)`$ and measured energy $`c_k(e)`$ for each observed client-epoch pair.
2. **Rank feasible additional epochs.** Reserve one mandatory epoch for each profiled client. Repeatedly select the highest-utility next epoch while preserving each client's epoch order.
3. **Select a prefix.** Build the cumulative curve of quality and log-transformed energy cost and retain a prefix using the normalized separation threshold.
4. **Allocate and update.** Train clients for the selected numbers of epochs, aggregate their prototypes, and update the profiles for the next round.

For round $`t`$, EATS uses only profiles available through round $`t-1`$:

```math
U_k^t(e) = \frac{\bar{q}_k^{t-1}(e)}{\log\left(1+\bar{c}_k^{t-1}(e)\right)}.
```

Given normalized cumulative quality $`\widetilde Q_s`$ and log-transformed energy cost $`\widetilde C_s`$, it selects the longest qualifying prefix:

```math
d_s = \widetilde{Q}_s - \widetilde{C}_s.
```

```math
s^* = \max\left\lbrace s : d_s \geq \rho\max_{j} d_j\right\rbrace.
```

The alignment score preserves signed cosine similarity and accounts for prototype distance. Initial profiling supplies the epoch-level observations needed for subsequent allocation.

## Quick Start

Use **Python 3.11** and an **NVIDIA GPU with CUDA and NVML energy-counter support**. Install a matching CUDA build of PyTorch and torchvision, then run:

```bash
pip install -r requirements.txt
python prepare_data.py --download
python run.py --check
```

The preparation script reconstructs the fixed client partition from an image-free index manifest. Downloaded images and generated client files stay local.

### Train and evaluate

```bash
python run.py                       # PASP + EATS
python plot.py                     # observed accuracy versus GPU energy
```

To run all four component configurations in a separate output directory:

```bash
python run.py --method all --output outputs/ablation
python plot.py --input outputs/ablation
```

To continue an interrupted run:

```bash
python run.py --method all --output outputs/ablation --resume
```

Available methods are `fedproto`, `pasp`, `eats`, and `pasp_eats`. Use `--device-id` to select a GPU and `--data-root` to locate prepared data. The experiment configuration is in [`configs/default.json`](configs/default.json).

<details>
<summary><strong>Implementation and measurement details</strong></summary>

- Local training uses cross-entropy plus per-example prototype MSE. PASP importance scoring uses a separate class-mean squared-L2 objective.
- All component configurations share the same data, initialization rule, and evaluation split.
- The fixed partition pools the source training and test collections before client allocation. Its held-out subsets are disjoint from client training; this differs from the source benchmark's official train/test split.
- Energy covers measured GPU windows for local training, pruning, server operations, and validation. CPU, network, checkpoint I/O, and unmetered work are excluded. The same minimum measurement window is used across configurations; background GPU activity can affect readings.
- Outputs include round logs, immutable checkpoints, validation history, and a final held-out evaluation. The plotting script pairs each accuracy with its evaluation-time energy coordinate and marks provisional live points with dashed lines.

</details>

## Citation

Provisional citation; final proceedings metadata will be added when available:

```bibtex
@inproceedings{yesilkoy2026energy,
  title     = {Energy Is All We Need: Beyond FLOPs in Model-Heterogeneous Federated Learning},
  author    = {Yesilkoy, Sercan and Kang, Yunseok and Choi, Yoon-Ho},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/poster/151795}
}
```

## Acknowledgments and License

The federated-learning runtime builds on HtFLlib. See [NOTICE](NOTICE), [LICENSE](LICENSE), and the retained [HtFLlib license](licenses/HtFLlib-Apache-2.0.txt) for attribution and licensing. Public benchmark data is downloaded separately and retains its own terms.
