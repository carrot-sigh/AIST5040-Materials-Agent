# 分阶段复现命令

本轮只冻结方案。在仓库根目录运行。设置 `GLASS_GPU_UUID`、`GLASS_PYTHON`、`MATTERGEN_PYTHON` 及宿主机共享租约目录 `GLASS_GPU_LEASE_DIR`。脚本检查实体 UUID、共享租约及当前 compute clients，遇到占用直接退出。

模型和参考数据按清单中的相对路径放置。GLASS 上游检出于 `data/glass_m5_pair/upstream`。MatterGen 评估环境使用清单中的上游提交。checkpoint 与参考数据分别从 [GLASS 模型仓库](https://huggingface.co/henk789/glass)、[Flow-GRPO-5K release](https://github.com/carrot-sigh/AIST5040-Materials-Agent/releases/tag/glass-grpo-5k-v1) 和下方 MP2020 参考链接获取，使用清单校验。 GPU 烟测尚未执行。

```bash
study=experiments/glass_native_multicomponent_study
python3 -B "$study/run_study.py" smoke --gpu-uuid "$GLASS_GPU_UUID" \
  --glass-python "$GLASS_PYTHON" --evaluation-python "$MATTERGEN_PYTHON" --lease-dir "$GLASS_GPU_LEASE_DIR"
"$MATTERGEN_PYTHON" -B "$study/analyze_native.py" smoke
python3 -B "$study/run_study.py" formal --gpu-uuid "$GLASS_GPU_UUID" \
  --glass-python "$GLASS_PYTHON" --evaluation-python "$MATTERGEN_PYTHON" --lease-dir "$GLASS_GPU_LEASE_DIR"
"$MATTERGEN_PYTHON" -B "$study/analyze_native.py" formal
```

`sampling_manifest.json` 冻结两份 checkpoint、原始评估脚本、MatterSim 权重、上游 GLASS 的 flow 与 decoder 代码、参考 SHA-256、种子和预算。烟测种子 94300 各 64 抽，最多 128 次 MatterSim 弛豫。正式种子 94301–94305 各 200 抽，每臂 1,000，最多 2,000 次 MatterSim 弛豫。烟测须两臂有可评分样本并保存配对噪声哈希，且与正式清单哈希一致，方可进入正式阶段。两阶段分目录保存。每臂/种子只使用一个 FP32 批次，直接对 decoder logits 取 argmax，不修改元素。生成失败留在尝试清单。有效原始 CIF、native tensors、EXTXYZ、失败原因、评分及可用参考状态保留。

评分用归档的 MatterSim 1M、500 步 FIRE 上限、MatterGen 1.0.3 evaluator、官方 Alex-MP MP2020 校正参考和 DefaultDisorderedStructureMatcher。评估内唯一性按臂与种子的已评分集合计算。发布的每臂单池是 1,024 抽，新的单池是 200 抽，池大小对重复率有影响。五个种子的配对差、配对均值和描述性 t 区间单列。四元及以上按全体抽样的产出与类别内 SUN 分开报告。分解式用两臂组占比均值乘类别内 SUN 率差，以及类别内 SUN 率均值乘组占比差。缺失某臂该组时分解留空。

参考资产固定版本的公开源见 [MatterGen MP2020 LFS 对象](https://media.githubusercontent.com/media/microsoft/mattergen/92423660a8bd70e83679086e88f88596d484dc16/data-release/alex-mp/reference_MP2020correction.gz)。SHA-256 必须为 `c722f72c7d0cd398fc382870f0b731425b54bd4492b089ca36e3119e49f469b5`。不能用 TRI2024 文件替换。当前图 4 显示已发表的原生评测汇总；正式分析通过后才生成原生复杂度分组图 1–3 和对应的新组分图 4。

## 预先指定的读数

首要读数是四元及以上 SUN 每 100 次原始生成尝试的配对种子差，辅助读数是该组占比、该组 SUN 率和同组的 N/S/U。分解的两个加项分别对应组频率变化和组内已观察 SUN 率变化。小组、参考缺失和未评分样本须与计数同时展示。化学家族采用含指定元素的多元结构标签，可交叉，Other 收纳无这些标签的已知结构。按实际组成与 CIF 哈希保留成功证据。

五个配对种子的 95% t 区间用来展示种子间波动。即便五个种子方向完全一致，双侧配对符号检验的最小 p 值仍为 0.0625，因此不可把有限配对或事后化学家族筛选当作确证。原生 SUN 的改善也需要单独验证能否在 Agent 工作流中复现。
