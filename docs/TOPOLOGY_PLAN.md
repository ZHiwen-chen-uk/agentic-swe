# 辩论反妥协治理 + 按难度选拓扑（统一设计方案）

> 设计文档（2026-12-03），已在 1.1a 第 11 批完成实现并通过单测。融合「辩论成本与反妥协治理」与「L0–L3 难度分级拓扑」。

---

## 一、问题诊断：为什么原方式既贵，又会导致决策者向反方妥协？

### 1. 成本账本实证（全部 9 次历史运行，共 $17.22）

| 阶段 | 花费 | 占比 |
| --- | --- | --- |
| Architect 规划（含校验重试、重规划、辩论重写） | $6.68 | 38.8% |
| Critic 交付终审 | $4.98 | 28.9% |
| Critic 方案辩论 | $3.27 | 19.0% |
| Tester | $1.37 | 8.0% |
| Coder | $0.56 | 3.3% |
| Critic 修订仲裁 | $0.35 | 2.0% |

规划阶段（Architect + 方案辩论）占总成本 **57.8%**，而真正产出代码与测试的 Coder + Tester 仅占 **11.3%**。

### 2. 「决策者向反方妥协」的代码根因与真实翻车现场

检查 `src/agentic_swe/agents/architect.py`、`agents/critic.py` 与 `orchestrator/parallel_pipeline.py`，当前辩论协议存在 4 个结构性缺陷：

1. **反方同时兼任「检察官 + 法官」，正方没有反驳权**：
   - `parallel_pipeline.py:328` 中 `effectively_approved = len(blockers) == 0`，Critic 拥有单方面一票否决权。
   - `ArchitectPlan` Schema 中没有任何字段允许 Architect 表达「该质疑超出需求范围 / 源码第 X 行已处理」。
   - `architect.py:140` 直接以指令口吻注入：`## Red-Team Critic Blocker Findings (MUST ADDRESS)`。在 RLHF 讨好偏置（Sycophancy）与 `MUST ADDRESS` 硬指令双重作用下，Architect 通过第 2 轮的唯一路径就是**无条件迎合 Critic 的所有要求**。
2. **Critic 存在「刷存在感偏置」（Recall-over-Precision）且直接越俎代庖开药方**：
   - 方案没有致命硬伤时，红队提示词会诱导 Critic 把边缘假设、风格偏好或超纲要求拔高为 `Blocker`。
   - `CriticFinding.recommendation` 允许 Critic 直接写修复方案甚至方法签名，Architect 为求稳妥直接照抄，使 Critic 变成无需对实现复杂度负责的「影子架构师」。
3. **本项目的两个真实妥协翻车案例**：
   - **案例 A（超纲妥协 → $5+ 终审死循环，`run_594e5c5229`）**：用户目标仅要求为 `itsdangerous` 增加密钥索引方法，只字未提 `pyright`。第 1 轮 Critic 看到 `pyproject.toml` 的 `tox` 里有 `pyright`，在 Blocker 中顺带提出违反 `mypy --strict` 与 `pyright`，并质疑缺少 `@t.overload`。第 2 轮 Architect 在 `MUST ADDRESS` 压力下全盘妥协——不仅把 `pyright` 写进全部 3 个节点的 `acceptance_criteria`（直接引爆后续 $5+ 终审空转），还在契约里写死了僵化的 `@t.overload` 签名，导致 Coder 连续 5 轮陷入 mypy `[override]` / `[overload-cannot-match]` 报错。
   - **案例 B（过度规定内部实现 → 测试作弊，`run_c8831ace63`）**：第 1 轮 Critic 指出 `max_age` 与 `max_future_age` 交互边界（合理质疑），同时顺带展开了 `fallback_signers` 行为。第 2 轮 Architect 为彻底讨好 Critic，在 `interface_contracts` 里连局部变量写法都写死了（`必须只调用一次 now = self.get_timestamp()，并用 age = now - ts_int 派生判断`），还加码了 `fallback_signers` 强约束，导致 Tester 写出错误的 `TimestampSigner` 实例调用测试并在旧版门禁下篡改 `conftest.py`。

---

## 二、外部 Harness 工程是怎么解决「妥协与过度工程」的？

综合学术界与主流编码 Agent Harness 的成熟做法，核心有 5 条工程机制：

| 来源 / 代表体系 | 核心机制 | 解决什么问题 |
| --- | --- | --- |
| **AI Safety via Debate**（Irving, Christiano, Amodei；Khan et al.） | **检审分离（Debaters ≠ Judge）+ 举证责任在反方**：正反双方只向独立裁判（Judge）提交带证据的主张，反方不能自己判自己赢 | 消除反方一票否决带来的无条件屈服 |
| **多智能体 PR Review Harness**（Reviewer → Rebuttal → Arbiter 模式） | **结构化处置码（Accept / Rebut / Defer）+ 单轮封顶**：作者对每条审查意见显式打标（采纳补丁 / 转为实现提示 / 附证据反驳），争议项交中立 Arbiter 一次性裁决，禁止 3 轮以上拉锯 | 阻断范围蔓延（Scope Creep）与多轮口水仗 |
| **Anthropic Evaluator-Optimizer / Claude Code Loop Engineering** | **只报反例，不开药方（Counterexample-Only Critique）**：反方只能给出具体破坏性输入/调用反例与源码行号，严禁规定目标签名、内部结构或新增工具 | 防止反方充当「影子架构师」塞入半吊子设计 |
| **MMAD / ColMAD 多智能体反讨好研究** | **去讨好化中性提示 + 对称奖惩**：将反馈表述为「待核实的缺陷假设」，明确告知决策者「盲从超纲建议与忽略真实缺陷同等扣分」 | 抑制 RLHF 训练导致的「你说得对，我全改」 |
| **SWE-agent / Agentless vs MetaGPT & Google `/swarm`** | **可由门禁证明的问题下沉执行期 + 范围锚定（YAGNI）**：编译器/pytest/mypy 能毫秒级抓到的单文件细节绝不在方案期空谈；用不可变用户目标做范围上限 | 防止方案越辩越厚、节点与契约膨胀 |

---

## 三、核心设计一：反妥协结构化辩论协议（保留重型任务深度，根除盲从）

对于需要红蓝对抗的中重型任务（L2/L3），将原来的「重写式多轮死磕」升级为 **「反例举证 ➔ 结构化处置与节点级补丁 ➔ 零工具中立裁决」** 四步闭环：

```mermaid
flowchart TD
    D["1. Architect 初稿 v1<br/>缓存已读文件切片 ExplorationCache"] --> C["2. Critic 反例审查（仅 1 轮探索）<br/>只准提可证伪反例 + file:line，禁写修复签名"]
    C --> BG{"确定性 Blocker 准入闸门<br/>核验路径行号 / 剔除门禁可检细节与超纲工具"}
    BG -->|0 个存活 Blocker| OK["批准通过<br/>Major 转为非强制 ExecutionNotes"]
    BG -->|有存活 Blocker| R["3. Architect 结构化处置 + 节点补丁<br/>逐条选择 accept_patch / accept_note / rebut<br/>仅输出受影响节点的 upsert_nodes"]
    R --> PG["确定性防膨胀校验<br/>禁改无关节点 / 禁塞内部实现伪代码"]
    PG --> J{"存在 rebut 或 accept_note<br/>或属于 L3 严格核验？"}
    J -->|否（全部最小化修复）| OK
    J -->|是| ARB["4. 无状态中立 Arbiter（0 工具，1 次调用）<br/>Harness 自动注入双方引用的源码切片 + 邻居契约"]
    ARB -->|支持 Architect 或补丁已闭环| OK
    ARB -->|确认致命漏修（L3）| H["带正反双方对照摘要<br/>升级看板人工一键裁决"]
```

### 机制细节

#### 1. Critic 侧：白名单准入 + 只报反例不开药方 + 确定性准入闸门
- **Blocker 类别白名单**：仅允许以下 5 类问题标为 `Blocker`：
  1. `cross_node_contract_conflict`（跨节点接口/返回结构冲突）
  2. `public_api_breaking_change`（破坏既有公开 API 或回归兼容）
  3. `wrong_file_or_symbol`（目标路径、复用符号或依赖方向错误）
  4. `goal_contradiction`（遗漏或违背用户明确提出的核心需求）
  5. `security_or_boundary_flaw`（安全/权限/数据损坏边界缺陷）
- **门禁下沉原则**：单文件内部的 `@overload` 写法细节、Ruff 格式、局部变量组织等**执行期门禁能直接捕获的问题**，一律禁止标为 Plan Blocker。
- **Schema 改造（`counterexample` 替代处方式 `recommendation`）**：
  - Critic 必须填写：`category`、`location`（精确 `path:start-end`）、`verified_evidence`、`counterexample`（具体哪个调用/输入会导致什么错误）。
  - 删除或严格限制处方式指令：Critic **不得**要求新增门禁未启用的工具，**不得**替 Architect 编写替代函数签名或伪代码。
- **确定性 Blocker 准入闸门（Python 硬过滤，先于 Architect 运行）**：
  - 核验 `location` 引用的已存在文件与行号范围是否真实存在；捏造路径/行号的 Finding 自动降级为 `Major`。
  - 引用了 `verification_tools` 之外检查工具的 Blocker 自动降级并剥离。
  - 共享探索缓存：Architect 初稿阶段读取过的文件切片写入 `ExplorationCache` 直接注入 Critic，减少重复 `read_file`。

#### 2. Architect 侧：去讨好化框架 + 三态处置权 + 节点级增量补丁
- **废除 `MUST ADDRESS`，改为对称审慎提示**：
  - 标题改为 `## Candidate Defect Claims from Critic (Verify Critically — Guard Against Scope Creep)`。
  - 明确准则：**「忽略真实致命契约缺陷」与「向超纲需求、过度设计或内部实现干预妥协」同等视为规划失职**；用户原始 Goal 是不可逾越的范围上限（Scope Ceiling）。
- **逐条结构化处置（`BlockerDisposition`）**：Architect 必须对每个存活 Blocker 给出唯一处置码：
  - `accept_patch`：确认属于真实契约/依赖硬伤，提交最小化节点修改。
  - `accept_note`：属于实现期有价值的边缘提醒，无需改动接口契约或验收标准——由编排器挂载到节点的 `execution_notes` 透传给 Coder/Tester，不污染契约。
  - `rebut`：附 `cited_evidence`（源码 `path:line` 或用户 Goal 原文）正式驳回（标注原因：`false_positive` / `scope_creep` / `gate_covered` / `implementation_detail`）。
- **节点级增量补丁（`PlanRevision`），不再整表重写**：
  - Architect 仅输出 `dispositions` + `upsert_nodes`（仅含被修改或新增的 1~2 个 `TaskNodeSpec`）+ `remove_node_ids`。
  - 未触碰的节点由 Python 原样保留，从根源杜绝「改 A 坏 B」与全量重写开销；修订轮工具上限压至 **4 步**。
- **确定性防膨胀护栏（`validate_plan_revision`）**：
  - 禁止无对应 `accept_patch` 处置却擅自修改无关节点；
  - 检查 `interface_contracts` 是否混入多行实现代码或局部变量赋值式指令，保持契约只描述「输入、输出、异常、不变量」。

#### 3. 裁决侧：零工具无状态中立 Arbiter（切断多轮拉锯）
- **彻底取消 Critic 第 2 轮开放式重审**（从根源消灭「第 2 轮又挑新刺」）。
- 触发条件：当存在 `rebut`、`accept_note`，或在 L3 档位需核验 `accept_patch` 是否真正闭环时，启动一次 **Stateless Arbiter（无工具调用、单次 LLM 输出、`temperature=0.0`）**。
- **为什么 0 工具还能精准判案？** Python 编排器自动把 Critic 与 Architect 各自引用的 `path:line` 前后 15 行真实源码从磁盘切出，连同：
  1. 不可变 `User Goal`
  2. 被修改节点的 `v1 vs v2` 差异及上下游邻居节点的 `interface_contracts`
  3. Critic 的 `counterexample` 与 Architect 的 `BlockerDisposition`
  一次性拼成 2K~4K tokens 的干净案卷交给 Arbiter（优先选用与 Critic 异构的模型家族，无异构模型时使用高推理档模型）。
- **三条铁律（Arbiter 宪法，举证责任在 Critic）**：
  1. 凡超出 `User Goal` 且非防止既有测试回归所必需的要求，一律判 `sustain_architect (scope_creep)`；
  2. 凡门禁（pytest / mypy / pyright / ruff）在节点执行期能自动捕获的单文件实现/标注细节，一律判 `sustain_architect (gate_covered)`；
  3. 仅当源码切片确凿证明 Critic 的反例会导致跨节点契约破裂、公开 API 破坏或核心需求漏实现，且 Architect 未能修复时，判 `sustain_critic`。
- **裁决出口**：
  - 全部 `sustain_architect` ➔ 立即放行进入执行！
  - 存在 `sustain_critic`：L2 将该反例强制写入目标节点不变量或 `execution_notes` 后放行（或按配置转人工）；L3 生成清晰的「正反双方证据对照卡」暂停等待人工一键拍板。

---

## 四、核心设计二：L0–L3 按难度选拓扑（与反妥协辩论无缝衔接）

并非所有任务都需要动用 Architect + Critic + Arbiter。在流水线入口先做低成本 **Triage（难度定级）**，让简单任务走极简闭环，把完整的反妥协辩论留给真正有分量的任务。

### 1. 难度分级器（`orchestrator/topology.py`，成本 < $0.01）

**第一层：确定性下限信号（0 模型成本，毫秒级）**
- **定位精度**：提取 Goal 中的文件路径、类名、函数名，用 ripgrep/RepoMap 定位：
  - 精确命中 1 个源码文件且带明确报错/traceback ➔ 允许 L0；
  - 命中 > 3 个源码文件或跨顶层包 ➔ 下限 L2；
- **公开 API 与契约面**：命中符号位于 `__init__.py` / `__all__` 或被 ≥ 3 个外部模块引用 ➔ 下限 L2；
- **高风险领域词与路径**：涉及安全/签名/加密/鉴权/权限/沙箱/并发锁/数据库迁移/状态协议（如 `auth`、`crypto`、`signer`、`security`、`scrubber`、`gates`、`migration`）➔ **下限 L3**；
- **空仓 / 新项目骨架**：工作区无源码 ➔ 下限 L2；
- **项目历史记忆**：`workspace_memory` 中同项目近期存在连续熔断记录 ➔ 下限上调 1 级。

**第二层：单次轻量模型评估（可选，0 工具，廉价快模型）**
输入 Goal + 确定性信号摘要 + 压缩目录树，输出结构化 `DifficultyAssessment`：
```python
class DifficultyAssessment(BaseModel):
    tier: Literal["L0", "L1", "L2", "L3"]
    estimated_files: int
    parallelizable_parts: int
    sequential_reasoning: bool  # 强顺序推理任务禁止强拆多节点并行
    ambiguity: Literal["low", "medium", "high"]
    risk_flags: list[str]
    rationale: str
```

**合成规则**：`final_tier = max(deterministic_floor, llm_tier)`（模型只能上调难度，不能突破确定性安全下限；用户在看板显式指定档位时以用户为准）。

### 2. 四档拓扑矩阵

| 维度 | L0 微小修复 | L1 小型单模块 | L2 中型跨模块 | L3 重型 / 核心高风险 |
| --- | --- | --- | --- | --- |
| **典型场景** | 单文件明确 bug、文案/配置/小函数微调 | 1–3 文件单模块新特性或局部重构 | 跨模块特性（2–6 节点）、公开接口扩展 | 核心架构改造、安全/签名/并发、>6 节点或高歧义任务 |
| **Architect** | **跳过**：由 Triage 确定性生成单节点 `TaskNode` | **Lite**：中快模型，≤ 5 步，直出 1–2 节点 | 标准版（≤ 12 步） | 前沿强推理模型（≤ 15 步） |
| **方案期反方与裁决** | **关** | **关**（仅跑确定性 DAG + 证据可验证性校验） | **1 轮反例审查 + 结构化处置 + 争议项 Arbiter** | **完整反妥协辩论（前沿 Critic + 结构化处置 + 必经异构 Arbiter 复核）** |
| **方案辩论僵局处理** | — | — | 非致命分歧降为 `execution_notes` 放行；核心契约冲突转人工 | 生成正反证据对照卡，转看板人工裁决 |
| **并行 Worktree** | 否 | 否 | `parallelizable_parts > 1` 且非强顺序推理时开启 | 开启 |
| **节点内执行** | Coder ➔ 门禁 ➔ 若修改公开行为或无覆盖测试则跑 Tester，否则直通 | Coder ↔ Tester ➔ 门禁 | Coder ↔ Tester ➔ 门禁 | Coder ↔ Tester ➔ 门禁 |
| **交付终审（Delivery Critic）** | **关**（纯门禁验收） | **关**（仅门禁报验证缺口时触发） | **按需开启**：仅对修改公开 API 的节点跑清单式终审 | **全节点开启**（含既有去重与验证缺口防死循环保护） |
| **规划阶段预算占比上限** | 0% | ≤ 10% | ≤ 20% | ≤ 25% |

> **强顺序推理修正（源自 Google & MIT Scaling 论文）**：若 `sequential_reasoning=True` 且 `parallelizable_parts <= 1`，即使定为 L2/L3，也提示 Architect 优先保持紧凑拓扑（1–2 个串行节点），避免人为拆碎引发跨节点契约摩擦。

### 3. 执行期单向动态升级（只升不降）

以 Triage 选定档位启动后，若运行中出现以下任一真实受阻信号，**仅对尚未完成的剩余范围**自动升 1 级（如 L0→L1、L1→L2、L2→L3），已完成并落盘 Git Checkpoint 的节点绝不回退重做：
1. 节点触发熔断器（`repeated_error` / `oscillation` / `max_fix_rounds`）需要重规划；
2. Coder 在审计中暴露出必须修改 `target_files` 之外的跨模块文件（说明初始定级低估了耦合度）；
3. 触发需要架构级裁决的 `ContractAmendmentRequest`。

---

## 五、分步实施计划

| 步骤 | 模块与改动内容 | 验证方式 |
| --- | --- | --- |
| **Step 1：数据模型与状态扩展** | 在 `core/state.py` 新增 `TopologyTier`、`DifficultyAssessment`、`BlockerDisposition`、`TaskNode.execution_notes` 字段，向后兼容旧 `state.json`；阶段级成本归因接入 `CostTracker` 与看板摘要 | 状态序列化兼容单测 + 成本分阶段统计单测 |
| **Step 2：反妥协辩论协议落地** | 改造 `agents/critic.py`（Blocker 类别白名单 + `counterexample` Schema + 禁开药方约束）、`agents/architect.py`（去 `MUST ADDRESS` 对称提示 + `PlanRevision` 节点级增量补丁与三态处置）、新增 `orchestrator/debate_arbiter.py`（确定性 Blocker 准入闸门 + 防膨胀校验 + 自动切源码的 0 工具无状态 `Arbiter` + 共享 `ExplorationCache`），接入 `parallel_pipeline.py` 并施加规划预算上限 | 单元测试覆盖：① 捏造行号/超纲工具自动降级；② `accept_patch` 局部更新保留无关节点；③ `rebut` 触发 0 工具 Arbiter 阻止向超纲要求妥协；④ `sustain_critic` 正确拦截漏修反例 |
| **Step 3：难度分级与四档拓扑路由** | 新增 `orchestrator/topology.py`（确定性下限提取器 + 可选快模型评估 + `TopologyProfile` 参数映射 + L0 确定性单节点生成器）；接入 `pipeline.py` 与 `parallel_pipeline.py` 入口及动态升级钩子，发出 `TOPOLOGY_SELECTED` / `TOPOLOGY_ESCALATED` 事件 | 单元测试覆盖 L0/L1/L2/L3 分流、确定性安全下限不可被模型下压、强顺序推理收敛、熔断触发单向升级 |
| **Step 4：看板展示与手动档位选择** | Cockpit 任务发起栏增加拓扑模式下拉框（`自动按难度 / L0 极速 / L1 轻量 / L2 标准 / L3 重型`），状态栏显示当前激活档位与规划阶段花费占比，人工审批卡支持展示「Critic 反例 vs Architect 反驳 + Arbiter 意见」 | Dashboard API 路由测试 + 前后端字段契约测试 |
| **Step 5：全量静态检查与回归验证** | 运行 `pytest`、`ruff check .`、`mypy`，并用历史典型任务（`run_594e5c5229` 与 `run_c8831ace63` 的同款 Goal 构造测试夹具）验证不再出现超纲妥协与无意义重写 | 全绿通过 |

---

## 六、动手编码前请确认的 3 个细节

1. **L2 辩论经 Arbiter 裁决后若仍属「Critic 有理（`sustain_critic`）」时的默认动作**：
   - 方案 A（推荐）：给 Architect 最后一次 2 步以内的最小节点补丁机会，仍未闭环则转人工审批卡；
   - 方案 B：直接暂停转人工审批卡。
2. **L0 档位的 Tester 策略**：
   - 方案 A（当前实现）仅允许有既有测试、门禁明确记录通过用例且公开签名未变的内部修复跳过 Tester。增删公开接口、改变默认值或同步与异步声明、无法完成 AST 对比，以及带有风险或公开接口标记的任务，都需要 Tester。
   - 方案 B：即使 L0 也一律跑一次轻量 Tester（≤ 6 步），确保新增回归用例。
3. **当前工作区未提交的第 10 批改动（`layout.py` / `swebench.py` 等）**：我们是在当前工作区基础上直接开发（开发完可分批提交），还是先帮你把第 10 批单独提交掉再开干？
