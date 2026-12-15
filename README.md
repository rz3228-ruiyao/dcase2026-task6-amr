# Audio Moment Retrieval · DCASE 2026 Task 6

CS-GY 6933 Machine Listening · Xiaoyi Xu, Ruiyao Zhang, Haosen Sun, Haoyu Chen

Given a recording and a text query, the system ranks candidate time intervals. We study feature gating, boundary refinement and reranking on KAIST System 3 with Saliency Reuse.

| Location | Contents |
|---|---|
| [upstream/kaist](upstream/kaist/) | Released KAIST implementation and [license](upstream/kaist/LICENSE) |
| [features](features/) and [configs](configs/) | Audio and text extraction, dataset paths and detector settings |
| [detector](detector/) and [runner](runner/) | Feature gating, training and candidate generation |
| [dualscale_refiner](dualscale_refiner/) | Dual-scale boundary refinement |
| [reranker](reranker/) and [pipeline.py](pipeline.py) | Candidate features, reranking and system combinations |
| [tools](tools/) | Evaluation and report table checks |
| [docs](docs/) | [Figures](docs/figures/), [experiments](docs/experiments.md) and [results](docs/results/single_detector/) |

Run `python tools/report_tables.py --check` with NumPy to verify the six result files. Audio, model weights and training caches are external.
