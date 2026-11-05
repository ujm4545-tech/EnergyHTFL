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

The released channel-pruning implementation uses batch-normalization scales as gates. It sums signed gradients across scoring batches before taking their absolute value:

```math
S_j = \lvert\gamma_j\rvert\left\lvert\sum_b\frac{\partial\mathcal{L}_{\mathrm{proto}}^{(b)}}{\partial\gamma_j}\right\rvert.
```

The scoring loss uses per-example prototype MSE, averaged over feature coordinates and the classes present in the reference. Scoring retains the original training-mode behavior, including batch-normalization updates. Structural removal follows each architecture's channel dependencies so that the remaining tensors form a valid model.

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

The reference environment is **Linux, Python 3.10, PyTorch 2.5.1 with CUDA 12.1**, and an **NVIDIA GPU with NVML energy-counter support**. Start from a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
python prepare_data.py --download
python run.py --check
```

The preparation script reconstructs the fixed client partition from an image-free index manifest. Downloaded images and generated client files stay local.

### Train and evaluate

```bash
python run.py                       # PASP + EATS
python plot.py                     # original evaluation pool versus GPU energy
```

To run all four component configurations sequentially on the same GPU:

```bash
python run.py --method all --device-id 0 --output outputs/ablation
python plot.py --input outputs/ablation
```

To continue an interrupted run:

```bash
python run.py --method all --output outputs/ablation --resume
```

Available methods are `fedproto`, `pasp`, `eats`, and `pasp_eats`. Use `--device-id` to select a GPU and `--data-root` to locate prepared data. The experiment configuration is in [`configs/default.json`](configs/default.json).

The default protocol uses a learning rate of `0.04`, batch size `256`, and 50 rounds with full participation. EATS uses EMA coefficient `0.7`, prefix threshold `0.4`, two profiling rounds, and 1–5 local epochs. PASP scores five batches and removes 10% of remaining eligible channels every two rounds starting at round 2. All methods retain the original local training loss.

After training, `run.py` evaluates frozen checkpoints at rounds 3, 10, 20, 30, 40, and 50 on the original evaluation pool and writes `comparison.csv`. The final held-out result is retained separately. To plot validation progress during training, use `python plot.py --input outputs/ablation --split validation`.

<details>
<summary><strong>Implementation and measurement details</strong></summary>

- Local training uses cross-entropy plus per-example prototype MSE. PASP importance scoring also uses per-example MSE. Its channel floor is `max(8, original_channels // 4)`, with the original average-sparsity stopping check.
- All component configurations share the same data and evaluation split. The runner verifies initial model hashes, records runtime versions and source hashes, and rejects incompatible checkpoint resumes. Use a fresh output directory when moving from an older code/configuration version.
- The fixed partition pools the source training and test collections before client allocation. Its held-out subsets are disjoint from client training; this differs from the source benchmark's official train/test split.
- Energy covers measured GPU windows for local training, pruning, server operations, and validation. CPU, network, checkpoint I/O, and unmetered work are excluded. The same minimum measurement window is used across configurations; background GPU activity can affect readings.
- Outputs include round logs, immutable checkpoints, validation history, a final held-out evaluation, and separate original-pool evaluations. The default plot pairs each frozen checkpoint's original-pool accuracy with its cumulative training/validation energy; extra re-evaluation energy is recorded separately. Preserve checkpoint `.pt` files together with their `.pt.assets` directories.
- EATS depends on measured energy. GPU model, runtime versions, temperature, and background load can change epoch allocations and results, even with fixed data and seeds. The reference configuration does not guarantee identical numerical results on different hardware.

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
