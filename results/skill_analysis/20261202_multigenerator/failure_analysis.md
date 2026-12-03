# 双生成器材料发现的历史失败归因

双生成器正式小试的 **0/10 首先是生成覆盖不足**。固定池中 37 个有效原始 CIF 的 MatterSim 稳定性已全量判定，只有 1 个进入 EOS，最终合格数为 0。扩大同池筛选或改变四次 Agent 选择的顺序，都无法从这批 CIF 得到命中。Phase 8 的已选配对样本另显示 CHGNet 假阳性主要来自稳定性转移，这是新候选产生后需要处理的问题。 [固定池汇总](../../pool_diagnosis/20261202_sh8n4MNC/diagnosis_summary.md) · [正式方法结果](../../codex_materials_multigenerator/run_sh8n4MNC/results.csv)

本次只读范围为 Phase 8 的 77001–77005 开发归档及既有配对审计、双生成器 79212 小试与 79211 烟测、上述固定池诊断。候选选择时间线使用小试的原生 `events.jsonl`、`selection_audit.json` 和 Candidate Buffer 操作台账。Phase 8 的选臂核对使用存档 `decisions/*.json`。配对结果和代理当时的可见记录按方法、决策窗口及原始 CIF 哈希对齐。已选评估、整池诊断与烟测分别计数。 [配对来源及哈希](../../phase8_margin_audit/candidate_pairs.csv) · [候选证据索引](../../codex_materials_multigenerator/run_sh8n4MNC/candidate_evidence.json) · [历史决策排名](../../pool_diagnosis/20261202_sh8n4MNC/historical_decision_ranks.csv)

## 1. 稳定性、模量与可见预警

**S1 · 稳定性主导假阳性。** Phase 8 有 304 个配对全评实例，涉及 176 个不同物理输入。114 个实例获得 CHGNet 操作性发现记账，50 个在对应的 MatterSim 实例保留。以下对其中 64 个未保留实例按 MatterSim 物性门槛分解。以物理输入去重后，用两项 CHGNet 物性均通过筛出 61 个输入，34 个失守至少一项，结论一致。 [逐实例配对](../../phase8_margin_audit/candidate_pairs.csv) · [物理输入身份及复用核对](../../phase8_margin_audit/audit_summary.md)

| MatterSim 物性失效 | 64 个未保留实例 | 34 个未转移的不同物理输入 |
|---|---:|---:|
| 仅稳定性，h ≥ 0.10 eV/atom | 46 | 26 |
| 仅模量，K ≤ 200 GPa | 0 | 0 |
| 同时失效 | 18 | 8 |
| 有物性未知 | 0 | 0 |

双生成器小试的两个 CHGNet 发现也符合这个模式。M1 Ti₃B₄C 的 CHGNet h/K 为 0.07817/216.86，MatterSim 为 0.18534/228.28，仅稳定性失守。M3 Ti₃BC 为 0.05131/219.89 → 0.10076/193.49，两项均失守。两个材料在各自历史独立终评中通过新颖性和唯一性。 [M1 CHGNet 回执](../../codex_materials_multigenerator/run_sh8n4MNC/episodes/M1/evidence/chgnet/c001_003.json) · [M3 CHGNet 回执](../../codex_materials_multigenerator/run_sh8n4MNC/episodes/M3/evidence/chgnet/c001_001.json) · [配对终评](../../pool_diagnosis/20261202_sh8n4MNC/oracle_eval.csv)

- **全评后优先读 signed hull 裕度。** 以 CHGNet 全评的弛豫后 h 分组，h ≤ 0.04 的发现保留 38/39，0.04 < h < 0.10 保留 12/75。77002 Direct 的九次 CHGNet 发现全部失守 MatterSim 稳定性，其中八次仍通过模量。该分箱是历史描述，应用于新行动时采用同一轨迹内的相对裕度。Phase 8 的固定奖励降权 A/B 五对终点全平，表明显著的历史分层本身不足以支持固定奖励改动。 [裕度审计](../../phase8_margin_audit/audit_summary.md) · [九例明细](../../phase8_margin_audit/seed77002_failure_cases.csv) · [开发 A/B](../../phase8_margin_ab_dev/ab_report.md)
- **全评前用 SPE signed hull 排优先级，力只说明当前原子受力。** 在既有标签的同池异类对中，SPE h 对 MatterSim 稳定性的排序一致率为 73/76（96.1%），加原力惩罚后为 72/76（94.7%）。对联合物性，两者均为 65/69（94.2%）。这是已评估子集上的比较。全池诊断的 34 个有原 SPE 的候选中，SPE h 与 MatterSim h 的严格门槛判定一致 32/34，其中 31 个为两边均失败。两种证据都支持把 SPE 当排序信息，不能把大受力读成“弛豫后会更稳”。 [同池一致性](../../phase8_physical_signal_audit/signal_concordance.csv) · [固定池一致性](../../pool_diagnosis/20261202_sh8n4MNC/diagnosis_summary.md)
- **EOS 状态给出模量可用性。** Phase 8 的 4/304 次 CHGNet EOS 无有效 K（3 次 `fit_failed`、1 次 `fit_quality_failed`），这些实例均未获得 CHGNet 发现记账。它们无法检验“成功拟合内部的质量指标能否预警已记账假阳性”。小试公开回执提供 `bulk_modulus.availability/value/reason`，SPE 没有 K，EOS 逐点残差和弛豫后残余力也未公开。缺值记作未知。 [配对 EOS 字段](../../phase8_margin_audit/candidate_pairs.csv) · [公开回执定义](../../../materials_codex/session.py)

## 2. 选择具体 CIF 的得失

两次自主偏离均发生在第二个全评槽，第一次选择均服从首位。下表的首位是**当时可用且未全评的原库存首位**，按各自决策窗口独立计算。SPE 单位为 eV/atom，Fmax 单位为 eV/Å。 [决策审计](../../codex_materials_multigenerator/run_sh8n4MNC/selection_audit.json) · [逐候选终评](../../pool_diagnosis/20261202_sh8n4MNC/oracle_eval.csv)

| 案例 | 首位 → 实际第 2 位 | SPE h / Fmax，首位 → 实选 | MatterSim h，首位 → 实选 | 改选导致的差异 |
|---|---|---|---|---|
| **C1** M4，op14 / 事件 139 | c003_000 V₅B₃C₄ → c005_000 V₃BC | 0.29261 / 0.569 → 0.30711 / 2.708 | 0.21032 → 0.24768 | h 增 0.03736，均未命中 |
| **C2** M5，op14 / 事件 161 | c010_000 Ti₇(BC₃)₂ → c003_000 V₉B₃C₄ | 0.22752 / 1.264 → 0.23772 / 1.282 | 0.10159 → 0.22198 | h 增 0.12039，均未命中 |

- **C1** 的公开理由把 V₃BC 更大的原始受力视作更大的弛豫收益。V₃BC 的 CHGNet h 的确下降约 0.10764，但其 CHGNet 全评 h 仍为 0.19948，MatterSim 也离门槛更远。首位未购 CHGNet 全评，两者的 CHGNet 弛豫收益差未知。把原始受力解释成跨后端达标的方向性信号超出了数据。 [M4 原生事件 120、132、139](../../codex_materials_multigenerator/run_sh8n4MNC/models/M4/events.jsonl)
- **C2** 正确读到了首个全评“模量过线、稳定未过”。随后因化学体系分散，在两个 SPE 候选差约 0.01021 时选 V。两个待选的模量当时均未知，Ti 首位的事后 K 也因 h 失败而未计算。按这个固定池，分散增加了第二槽的稳定性距离，无发现损失。若目标明确要求多体系覆盖，这项取舍有单独的目标依据。 [M5 原生事件 148、153、161](../../codex_materials_multigenerator/run_sh8n4MNC/models/M5/events.jsonl) · [固定池跳过 EOS 的记录](../../pool_diagnosis/20261202_sh8n4MNC/oracle_eval.csv)

## 3. 双生成器的调度

- **G1 · M3 切换时丢失了失败维度。** 首次全评的 MatterGen Ti₂BC 当时可见 CHGNet h = 0.03446、有效 K = 168.28，稳定通过且只差模量。冻结路由只看有无发现，于是把剩余 4 个生成槽都给 Chemeleon 的另一体系 V₃BC。该批 3/4 留在库存，三个 SPE h 为 0.65194、0.71148、0.88606，最后一个全评槽仍给首批 Ti₃BC。Ti₂BC 同配比小批探索因此是一个当时可论证的备选动作。事后，该固定池的 6 个 Chemeleon Ti₂BC 其 MatterSim h 都 ≥ 0.35822，唯一稳定的 Ti₂BC 来自 MatterGen，K = 168.94。本轮没有同一状态下的切换反事实，深挖收益尚待开发验证。 [M3 决策与生成台账](../../codex_materials_multigenerator/run_sh8n4MNC/episodes/M3/state.json) · [M3 当时的 Ti₂BC 回执](../../codex_materials_multigenerator/run_sh8n4MNC/episodes/M3/evidence/chgnet/c001_002.json) · [按 CIF 的终评](../../pool_diagnosis/20261202_sh8n4MNC/oracle_eval.csv)
- **G2 · M4 在反馈前用完生成，M5 在弱 SPE 后重复宽搜。** M4 先用 MatterGen 4 抽、再给两个预选配比各 2 次 Chemeleon 机会，之后才买 SPE。4/4 精确生成均被接纳，但原 SPE h 全部 > 0.30，保留总生成预算的一部分到首个有区分力的回执之后会使换档可检验。M5 最初 5 个 SPE h 都 > 0.20，继续用同一种 MatterGen 配置宽搜 3 抽，其中 1 个 VB₂ 不符合必含 C，另 2 个 SPE h 为 0.27373、0.22752；首位 c002_000 未改变。M5 当时没有扎实的全评配比锚点，因此也没有证据要求强制切 Chemeleon。 [M4 事件 35–76](../../codex_materials_multigenerator/run_sh8n4MNC/models/M4/events.jsonl) · [M5 事件 98、108、119、126、132](../../codex_materials_multigenerator/run_sh8n4MNC/models/M5/events.jsonl) · [原 SPE 表](../../pool_diagnosis/20261202_sh8n4MNC/chgnet_screening.csv)
- **G3 · 精确配比与物性分别验收。** 正式 Chemeleon 16 抽中 14 抽匹配配比，另有 1 个匹配项被原缓冲按结构去重。独立烟测的 2 个精确 Ti₂BC 请求只返回 1 个匹配项，另一个是 TiC。77002 Direct 的存档动作从 B–C–Mo 到 B–C–Ti，两体系各访问两池；与 LinUCB 为 0 对 6，实际池无交集。这个案例同样只能定位到上游选臂和覆盖差异。 [生成审计](../../codex_materials_multigenerator/run_sh8n4MNC/selection_audit.json) · [烟测缓冲区](../../codex_materials_multigenerator/run_sh8n4MNC/episodes/smoke/state.json) · [Phase 8 逐池对齐](../../phase8_margin_audit/seed77002_pool_alignment.csv) · [Direct 选臂收据](../../v36_crn_formal5/seed77002/direct_llm_diagnostic/decisions/direct_llm_diagnostic_3.json)

## 4. Token 与工具步数

**T1 · 128 万主要是累计上下文输入。** 取两条会话最后一次 usage 回执，各计一次。1,278,013 总 token 中 1,272,308 是输入（99.55%），其中 1,219,072 为缓存输入（占输入 95.82%），未缓存输入为 53,236。输出 5,705，含 569 reasoning。M5 比 M4 多 246,675 总 token，但未缓存输入少 10,280。两条会话各一个外层 turn，共 66 次 usage 更新，包含等待生成或工具回执期间的更新。归档支持“多次调用伴随重复上下文输入”，无法把累计差额全归给单个调用、Skill 或美元成本。 [累计计量](../../codex_materials_multigenerator/run_sh8n4MNC/model_trace_costs.json) · [M4 事件](../../codex_materials_multigenerator/run_sh8n4MNC/models/M4/events.jsonl) · [M5 事件](../../codex_materials_multigenerator/run_sh8n4MNC/models/M5/events.jsonl)

| 会话 | MCP 调用 / 批准 | 总 token | 缓存 / 未缓存输入 | `buffer` 调用 / 回复字节 |
|---|---:|---:|---:|---:|
| M4 | 17 / 17 | 515,669 | 481,408 / 31,758 | 2 / 9,215 |
| M5 | 20 / 20 | 762,344 | 737,664 / 21,478 | 5 / 31,110 |

**T2 · 已可省的 5 次查询，另有 2 次可由接收回执替代。** 两条轨迹在 `capabilities` 后各查过一次已知为空的库存。M5 事件 26 预查封存前独立终评被拒。M5 封存事件 172 已返回两件实际 CIF 的终评与指标，179、185 又读取完整库存，而且两次回复逐字节相同。五次都可省。M5 两次封存后读取所在的相邻 usage 窗口，累计输入增加 26,802 token，其中 24,704 已缓存。该计量窗口含整个上下文。M4 事件 127、M5 事件 138 的两次全表重读可将已成功的 `generate`、`screen`、`evaluate` 回执按 ID 合并来替代；恢复会话或确实缺字段时仍需读取。七次查询的 JSON 回复合计 40,325 字节，占两条工具文本总量的 50.9%，字节量与 token 节省量分开报告。首次能力查询、有效 SPE/全评和封存都有明确用途。 [历史工具顺序与拒绝原因](../../codex_materials_multigenerator/run_sh8n4MNC/selection_audit.json) · [回执 schema](../../../materials_codex/multigenerator/server.py)

先用预算与回执纪律减少明确多余的步数，再用同预算开发对照验证留出小批探索是否改善生成供给。候选选择默认遵循 P0 排序，CHGNet 全评裕度用于判断接下来值得补哪类证据。三个草案不携带历史标签、化学配方或跨后端阈值。 [离线与开发验证方案](skill_validation_plan.md)
