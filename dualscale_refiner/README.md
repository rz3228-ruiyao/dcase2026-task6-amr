# `dualscale_refiner`: Pure-160ms Dual-Scale Boundary Contrast Refiner (`±0.5 s & ±1.2 s`)

> 这里保留独立的三种子实验和原始结果。报告使用本地统一特征与配对种子，见[完整系统与消融结果](../docs/RESULTS.md)和[联合实验说明](../refiner_study/README.md)。两套实验的基线和特征缓存不同，请在各自的实验内比较。

独立插入式后置边界精修模块（**577,285 可训练参数 / 0.58 M**），**不修改 `dcase2026-task6-amr` 任何已有文件或哈希校验**，直接复用本仓库的 `reranker/common.py`、`reranker/final_dedup.py` 与 `upstream/kaist/src/span_utils.py`。

## 目录内容

- `model.py`：`MinimalDualScaleRefiner` 网络定义（13 个组件，纯 160 ms 双尺度边界对比，零 1 Hz BiMamba 依赖）
- `refine.py`：面向 `dcase2026-task6-amr` 候选池的非侵入推理接口 `refine_pool(...)`（精修 KAIST `source ∈ {0, 1}` 框，自动保持额外检测器 `source >= 2` 框不动）
- `train_and_eval.py`：独立训练与全量 1,347 CASTELLA dev-test 评测脚本（默认 3 个标准 seed：`2023 / 42 / 17`）
- `checkpoints/`：3 个已训练权重 `minimal_dualscale_s{2023,42,17}.pth`（受仓库 `.gitignore` 忽略）
- `cache/`：输入缓存 `memory_w2.0_{train,val,test}.pt` 与 `txt256_{train,val,test}.pt`（受仓库 `.gitignore` 忽略）
- `results/`：3-seed 实测结果 `dualscale_3seeds_report.json`

## 快速运行（在仓库根目录执行）

运行前需在本地准备输入缓存及细粒度音频特征。仅评估时还需要三个模型权重。Git 仓库中只包含脚本和结果摘要。

```bash
# 1. 一键复现 3-seed 全量 1,347 测试集指标（约 50 秒）：
python -B dualscale_refiner/train_and_eval.py --eval-only

# 2. 从头重新训练全部 3 个 seed（约 8 分钟）：
python -B dualscale_refiner/train_and_eval.py
```

如需指定外部路径，可通过 `--dcase-root`、`--fine-dir`（或环境变量 `DCASE_ROOT` / `FINE_160MS_DIR`）传入。

## 作为模块嵌入推理流水线

```python
from dualscale_refiner import refine_pool

refined_items = refine_pool(
    items=pool_items,  # 与 memory_w2.0_*.pt / frozen_kaist.py 同格式
    ckpt_path="dualscale_refiner/checkpoints/minimal_dualscale_s2023.pth",
    txt_map=txt_map,   # {qid: Tensor(L, 256)}
    fine_dir=fine_dir, # 含 {vid}.npz 160 ms 特征的目录
)
```

## 全量 1,347 条 CASTELLA Dev-Test 实测结果（3-Seed 均值 ± 标准差）

| 口径 | First (of 1,347) | R1@0.7 (%) | R1@0.5 (%) | Top-10 | Pool Cover | mAP |
|---|---:|---:|---:|---:|---:|---:|
| System 3-G 基线（raw / dedup） | 446.0 | 33.11 | 50.04 | 818.0 / 820.0 | 859.0 | 28.77 / 29.04 |
| **本模块（Rule G raw）** | **494.3 ± 2.1（+48.3）** | **36.70 ± 0.15（+3.59）** | **51.13 ± 0.35** | **849.7 ± 1.7（+31.7）** | **890.3 ± 1.3（+31.3）** | **31.25 ± 0.02** |
| **本模块（Rule G + 精确去重）** | **494.3 ± 2.1（+48.3）** | **36.70 ± 0.15（+3.59）** | **51.13 ± 0.35** | **853.7 ± 1.3（+33.7）** | **890.3 ± 1.3（+31.3）** | **31.94 ± 0.03** |
| **本模块 + 原 Re-ranker（零重训，去重）** | **547.3（+25.6）** | **40.63（+1.90）** | — | **870.0（+35.0）** | **890.3（+31.3）** | **33.41（+2.81）** |
