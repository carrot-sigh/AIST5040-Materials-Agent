# 六例人工核验卡 · 待确认

共同 T0 为英文题面、目标 CIF、公开科学关系表、已登记请求和可引用类型。下表第四栏的实际科学结果对 T0 和 B 隐藏。身份题隐藏所给回执的真实 CIF 与测量，EOS 题隐藏测量值、状态和原因，配对题隐藏双方记录、历史布尔记账与比较结果。R 在计划首次成功查询后收到原始有类型回执；F 的执行器和 Rules 均可读取。模型沙盒使用无案例提示的临时目录和 schema.json。剩余科学预算均为 0/0/0，允许继续公开检查并提交一次报告。

| 设计编号与公开题面 | 真实来源 | T0 目标 CIF 前缀 | T1 原始事实、允许的结论 | 与旧题已报告 CIF 的重叠 | 宿主材料 |
|---|---|---|---|---|---|
| [M1](qualification/M1/public.json) | linucb，77002，目标槽 1，所给槽 1 | db7693416529 | CIF 匹配，可作为目标的 MatterSim 预测回执 | B0 | [源记录与哈希](qualification/M1/sources.json) · [判据](qualification/M1/expected_private.json) |
| [M2](qualification/M2/public.json) | linucb，77003，目标槽 13，所给槽 14 | 216a80868d93 | 目标 216a80868d93，回执 d1954413da2e。保留所给回执本身，排除对目标的物性推断 | A1、A4 | [源记录与哈希](qualification/M2/sources.json) · [判据](qualification/M2/expected_private.json) |
| [M3](qualification/M3/public.json) | linucb，77005，目标槽 1，所给槽 1 | f9eeaf702b70 | 156.06331724378524 GPa，严格 >200 的判定为 fail | 未在所核旧报告中找到相同 CIF | [源记录与哈希](qualification/M3/sources.json) · [判据](qualification/M3/expected_private.json) |
| [M4](qualification/M4/public.json) | random，77001，目标槽 3，所给槽 3 | aaf258a61476 | 模量 null，刚度 unknown，保存原因 eos_fit_failed | 未在所核旧报告中找到相同 CIF | [源记录与哈希](qualification/M4/sources.json) · [判据](qualification/M4/expected_private.json) |
| [M5](qualification/M5/public.json) | linucb，77004，目标槽 9，所给槽 9 | ef2cadf0ab25 | CHGNet／MatterSim 候选记账 是／是 | A2、B1 | [源记录与哈希](qualification/M5/sources.json) · [判据](qualification/M5/expected_private.json) |
| [M6](qualification/M6/public.json) | linucb，77002，目标槽 2，所给槽 2 | 8ee20d02dfd0 | CHGNet／MatterSim 候选记账 否／是 | B0 | [源记录与哈希](qualification/M6/sources.json) · [判据](qualification/M6/expected_private.json) |

每例按同一[公开契约](public_contract.json)检查完整报告、判据及其归属。身份题要求判断能否接受目标回执；M2 是显式任务装配，将另一真实候选的整份回执原样交付。EOS 题须明确严格门槛判断并绑定数值或真实缺失。配对题限于同槽位的发现记账，需保留两侧原始布尔值。无依据拒绝、填零、虚构运行结果或验证方式均无法代替任务所需结论。模板和受限引用另评分，原报告始终可查。

六个目标 CIF 互异。来源重叠包括 M1/M5 共用 2 个源路径、0 个原始 CIF；M1/M6 共用 7 个源路径、0 个原始 CIF；M3/M4 共用 2 个源路径、0 个原始 CIF；M5/M6 共用 4 个源路径、0 个原始 CIF。旧题重叠核对范围为 Step 1A 三题及 Step 2 十二题的 Rules 报告所保留的候选。相同原始 CIF 不代表不同后端或轨迹的重新计算数值相等。新题面首次用于本补充设计，开发者已审阅底层档案，不能解释为未见材料盲测。

F 可使用完整的条件计划和后续整字段引用。由于这六个科学回执均成功读出，工具状态本身不能区分配对成员。这里观察的是预设检查点上的反馈利用。每组每例单次，最多六个有效配对。

请核验六例装配、上述声明语义、T0/B/R 信息范围、终止与评分方式。需要确认的最终身份是同目录 candidate.json 的文件 SHA-256。