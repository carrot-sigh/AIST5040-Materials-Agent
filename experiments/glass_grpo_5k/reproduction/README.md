# Reproduction notes

These are source snapshots of the isolated experiment. Checkpoints, full datasets and CUDA environments are external dependencies. All commands below start in this directory.

## Flow-GRPO

Use the [GLASS](https://github.com/henk789/glass), [Chemeleon2](https://github.com/hspark1212/chemeleon2) and [MatterGen](https://github.com/microsoft/mattergen) packages and their checkpoints. The worker loads the Chemeleon2 MP-20 VAE, MACE energy model and reward reference assets under `weights/chemeleon2`, with the Chemeleon2 checkout at `sources/chemeleon2` and its Python at `envs/chemeleon2/bin/python`. The MatterGen evaluation wrapper uses `envs/mattergen/bin/python` and expects the MatterSim 1M potential and `reference_MP2020correction.gz` in `weights/`.

GLASS and Chemeleon2 were pinned to `279130c` and `9183780`, respectively. The 5k recipe starts from `weights/glass/flow_1m.pt` on one GPU.

```bash
python -m glass_grpo.train \
  --checkpoint weights/glass/flow_1m.pt --output runs/glass-grpo-5k \
  --gpus 0 --updates 5000 --groups 1 --group-size 64 --rollout-steps 24 \
  --epochs 2 --transition-batch-size 256 --noise-level 0.3 \
  --lr 1e-4 --kl-beta 0.1 --clip-range 0.2 --seed 20261125 \
  --validation-samples 0 --checkpoint-interval 500 \
  --reward-backend chemeleon2 --chemeleon-reward-term creativity-energy
```

The recorded run used staged continuations with `--start-checkpoint` and `--continue-training` to restore the optimizer and RNG. For the learning-rate comparison, run each rate for 256 updates and continue for 744 more. The evaluation used 32-step midpoint GLASS sampling, seed 42 and batch size 512. For example, with the GLASS source at `sources/glass`:

```bash
python adapters/sample_glass.py --checkpoint runs/glass-grpo-5k/checkpoint-5000.pt \
  --config sources/glass/configs/mp20.yaml --n 1024 --seed 42 --batch-size 512 \
  --output runs/sun-5k/samples.extxyz
MATTERSIM_MAX_RELAX_STEPS=500 bash run_evaluation.sh runs/sun-5k 0
```

| Checkpoint | SHA-256 |
|---|---|
| GLASS 1M | `b219e181a5b59b61901333f28ad2c0eda5edb89ff96bf5e7569c51720f5e7c8f` |
| Flow-GRPO 5k | `31b66dfb5418cb872ac398759027c27aa7a4f58f66da13a0d0b45f6ed2880a76` |

## Conditional and AIST runs

Use `glass_conditional.train` for the global residuals and `glass_conditional.train_systems` for the single-system runs. The latter used `--single-step-composition --composition-weight 2`. The paired sampler and reporter are `glass_conditional.sample` and `glass_conditional.conditional_eval`.

Use the snapshot's `sample_mattergen_conditioned.py` to generate the native AIST reference arm. The [AIST adapter snapshot](integrations/aist5040-glass-20261203) expects the pinned AIST checkout as its `upstream/` sibling, the verified CHGNet 0.3.0 weights and packages in `python_deps/`, and the MatterSim 1M checkpoint in the top-level `weights/`. The included four-system index comes from Microsoft's [TRI2024-corrected Alex-MP reference](https://huggingface.co/microsoft/mattergen/blob/5244495dd9a979ff71abc7548a0b14b9deb0069a/data-release/alex-mp/reference_TRI2024correction.gz). For this pilot, the AIST scorer used CHGNet 0.4.2, MatterSim 1.1.2, PyTorch 2.7.1+cu128, and ASE 3.25.0. Run the candidate adapters before the `search` and `final` stages. The original reference hashes and candidate seals are checked by the runner.
