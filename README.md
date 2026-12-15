<div align="center">

<h1>Energy Is All We Need 🎉</h1>
<h3>Beyond FLOPs in Model-Heterogeneous Federated Learning</h3>

<p>Sercan Yeşilköy<sup>*</sup> · Yunseok Kang<sup>*</sup> · Yoon-Ho Choi<sup>†</sup><br>
Pusan National University · <sup>*</sup>Equal contribution · <sup>†</sup>Corresponding author</p>

<p>
<a href="https://neurips.cc/virtual/2026/poster/151795"><img src="https://img.shields.io/badge/NeurIPS-2026%20Poster-684EA6" alt="NeurIPS 2026 Poster"></a>
<a href="https://openreview.net/forum?id=XyElCGNMrd"><img src="https://img.shields.io/badge/Paper-OpenReview-B31B1B" alt="Paper on OpenReview"></a>
</p>

<p><a href="#quick-start">🚀 Quick start</a> &nbsp;·&nbsp; <a href="#citation">📖 Citation</a></p>

</div>

## Why measure GPU energy?

In our measurements, MobileNetV2-0.35 used **85% fewer FLOPs** per training epoch than a two-layer CNN, yet consumed **9.2× as much GPU energy**. That gap matters in federated learning, where each client can train a different architecture.

Clients share *class prototypes*, the mean feature vectors for each class. The server aggregates them across clients. We use alignment with these shared prototypes to decide which channels a client should keep and how many local epochs are worth their energy cost.

## Method

**1. Which channels should a client keep?** Prototype-Aware Structured Pruning (PASP) scores channels by how sensitive prototype alignment is to each channel. Before local training, it removes low-scoring channels and their dependent weights, reducing the work in subsequent epochs. [Pruning code](runtime/flcore/pruner/criteria.py)

<p align="center">
  <a href="assets/pasp-framework.png"><img src="assets/pasp-framework.png" width="880" alt="PASP scores how each channel affects prototype alignment, then removes low-scoring channels and their dependent weights."></a>
</p>

**2. How many epochs should each client run?** Energy-Aware Training Scheduling (EATS) records prototype alignment and GPU joules for each client and local epoch. After profiling, the server assigns one epoch per client, ranks each client's next eligible epoch using past alignment and energy cost, then chooses how far to extend that ranked sequence. [Scheduler code](runtime/flcore/servers/protopru_scheduler.py)

## Results

On CIFAR-10, PASP and EATS together used **29.3% less total GPU energy** than FedProto and **39.2% less energy to reach 65% accuracy**. Pruning alone reduced the total cost of the run, but took slightly more energy to reach 65%. Scheduling changed that outcome.

| Method | Best accuracy (%) ↑ | Total GPU energy (kJ) ↓ | GPU energy to 65% accuracy (kJ) ↓ |
| :--- | ---: | ---: | ---: |
| FedProto | 71.30 ± 1.35 | 339.46 ± 19.73 | 181.70 ± 23.45 |
| + PASP | **71.82 ± 1.31** | 279.19 ± 12.77 | 188.79 ± 5.33 |
| + EATS | 71.08 ± 0.89 | 298.04 ± 13.30 | 162.56 ± 10.13 |
| + PASP and EATS | 71.55 ± 1.02 | **239.85 ± 11.14** | **110.55 ± 10.20** |

From Table 3 of the [paper](https://openreview.net/forum?id=XyElCGNMrd). Each row reports the mean ± standard deviation across three seeds, with 50 clients and 50 rounds. The release below includes one fixed partition and defaults to seed 0.

## Quick start

The reference setup uses Linux, Python 3.10, PyTorch 2.5.1 with CUDA 12.1, and an NVIDIA GPU with an NVML energy counter. Run these commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python prepare_data.py --download
python run.py --check
```

Train with PASP and EATS and plot accuracy against cumulative GPU energy.

```bash
python run.py
python plot.py
```

Run all four methods sequentially on the same GPU for the ablation.

```bash
python run.py --method all --device-id 0 --output outputs/ablation
python plot.py --input outputs/ablation
```

To continue an interrupted run, repeat its training command with `--resume`. Individual methods are `fedproto`, `pasp`, `eats`, and `pasp_eats`. The [default configuration](configs/default.json) sets the learning rate, epoch limits, profiling schedule, and pruning parameters.

<details>
<summary><strong>Data, evaluation, and measurement details</strong></summary>

- **Data.** The preparation script downloads CIFAR-10 and reconstructs the fixed client partition from an index manifest. The partition pools the original training and test collections before assigning images to clients. Client training, validation, and held-out examples are disjoint.
- **Models.** The release includes FedAvgCNN, GoogLeNet, MobileNetV2, and ResNet101. PASP prunes supported batch-normalized channel groups. The bundled FedAvgCNN has no such groups and keeps its original structure.
- **Training.** Clients optimize cross-entropy and a per-example prototype alignment loss. By default, EATS profiles two rounds and assigns 1–5 epochs per client. PASP scores up to five batches every two rounds starting at round 2.
- **Accuracy.** After training, the runner evaluates frozen checkpoints at rounds 3, 10, 20, 30, 40, and 50 on the original client evaluation pool and writes `comparison.csv`. Each method also saves its final held-out score in `final_test.json`. Use `python plot.py --input outputs/ablation --split validation` for the training-time validation curve.
- **Energy.** The plots count GPU energy measured during local training, pruning, server operations, and validation. CPU and network energy are outside this measurement. Post-training evaluation energy is recorded separately. Hardware and background GPU load can affect both energy readings and the schedule that EATS selects.
- **Checkpoints.** Keep each `.pt` file with its matching `.pt.assets` directory when resuming or evaluating a saved run.

</details>

## Citation

```bibtex
@inproceedings{yesilkoy2026energy,
  title     = {Energy Is All We Need: Beyond FLOPs in Model-Heterogeneous Federated Learning},
  author    = {Yeşilköy, Sercan and Kang, Yunseok and Choi, Yoon-Ho},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=XyElCGNMrd}
}
```

## Acknowledgments and license

The federated learning runtime builds on HtFLlib. See the [project license](LICENSE), [attribution notice](NOTICE), and [HtFLlib license](licenses/HtFLlib-Apache-2.0.txt). CIFAR-10 is distributed separately under its own terms.
