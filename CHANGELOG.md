# 更新日志

## 1.1a（Python 版本号：1.1a0）

本版本是预览版。以下按修复批次记录：先是 1.1a 的基础更新，之后每一批对应一次真实运行（run_594e5c5229，目标仓库 itsdangerous）暴露的问题，注明日期、提交与起因。

### 基础更新（随第 1 批一并提交：a13536e）

- 修复终审要求补充覆盖时的测试修订死循环：为任务分配独立的补充测试文件，继续锁定原有契约测试，并将新增文件纳入验证及后续锁定。
- 软重启后仅将尚未使用的修订批准提示给 Tester，避免历史批准误导后续修复。
- 测试修订批准只有在目标测试文件实际发生变更时才标记为已使用；空口报告不会关闭批准或使节点误通过。
- 对旧运行中有完整证据证明 Tester 未使用任何工具、且目标文件仍与基线一致的错误消耗批准，软重启时恢复一次编辑机会。
- 修复 Windows 上状态文件读写发生短暂占用时导致流程中断：协调同进程读写，并对临时共享冲突进行有限重试，同时保留原子写入。
- 测试修订获批后直接进入一次 Tester 编辑轮次，不再被计入失败；申请次数仍受限。
- 软重启从记录的 Coder/Tester 交接位置继续；已有未使用的测试修订批准优先交给 Tester。
- 节点总时限默认 30 分钟，Coder、Tester、Critic/仲裁各阶段默认 10 分钟；超时在安全交接点停止并保留现场，已批准修订先获得一次 Tester 机会。
- 终审中断后，若源码、测试及配置摘要未变，可直接恢复终审；有变化时重新执行验证。阶段时限在安全交接点检查，正在运行的工具与模型调用仍使用各自的超时机制。
- 调整任务恢复方式：软重启由 SWE 自行修复；手动或外援修复先保留现场，修复完成后再验证，验证失败时继续保留改动。
- 修复验证报告已指出实现缺失时仍重复分派 Tester 的问题；外部修复提交在验证通过后保留原有 Git 历史。
- 手动验证会记录并锁定当前任务测试文件的内容，允许用户或外援对这些文件进行的修订接受验证。
- 新增任务级软重启：在工作区展开中断运行的任务，可选择 AI 修复后继续或手动修复后验证；已完成节点和原方案保留。
- 修复 Ruff 报告测试文件错误时错误交由 Coder 修复的问题：门禁会将可识别的测试文件错误交给 Tester。
- 对节点声明的测试文件中简单的 E501 长断言，自动尝试换行；仅在完整 Python 语法树保持一致时应用，随后重新执行全部门禁。其他情况仍走测试修订流程。
- 节点超时停止时保留当前工作区；并行任务也保留相应 worktree，避免丢失未验收的工作。
- 提示 Tester 在锁定测试无法直接修复时申请修订，不能只因 pytest 通过就忽略其他门禁失败。

### 第 1 批（2026-11-30 · a13536e）：锁定测试只允许追加、测试格式确定性修复

起因：serializer 节点软重启 7 次仍失败。Tester 新写的补充测试 `coverage_1.py` 有 Ruff 格式错误（I001/W293），却在同一轮就被锁定，Tester 再也改不了它；每轮又新开一个补充文件，同一错误指纹连续 3 轮触发熔断。

- 锁定测试改为“只允许追加”：Tester 可在锁定文件中新增测试、修正格式（空白、换行、import 顺序），但既有测试、fixture、import 与模块级语句必须保持不变，也不能新增 autouse fixture；违规改动在门禁前自动还原并反馈。补充覆盖不再需要申请修订。
- 每个节点只分配一个补充测试文件，不再因锁定文件中的格式错误每轮新开文件。
- 门禁对节点测试文件中纯格式类的 Ruff 问题（I001、W291、W292、W293、W391 及简单长断言）做确定性修复，确认测试语义不变后重新执行全部门禁，无需额外模型轮次。
- 软重启后，若再次出现与上次停止时相同的失败，熔断器提前一轮停止，减少重复消耗。
- 终审按节点全部测试文件（含补充文件）评估覆盖，不再要求新测试必须写在某个锁定文件中。
- 读取状态文件时同样对 Windows 临时共享冲突进行有限重试。

### 第 2 批（2026-11-30 · a13536e）：多项检查同时失败时也修格式、只剩静态检查失败时保留现场

起因：serializer 节点一轮通过后，timed 节点第 5 轮已经全部测试通过，只剩 4 个 mypy 错误和测试文件的 I001；格式修复因“不止 lint 一项失败”被跳过，熔断后整个工作区被回滚并重规划，进度全部丢失。

- 测试格式自动修复不再要求“只有 lint 失败”：与类型检查等同时失败时也会先修复，下一轮只看到真正的问题。
- 熔断时若测试已全部通过、仅剩 lint/类型检查未通过，保留当前工作区并停止等待软重启或手动修复，不再回滚并重规划（串行与并行流水线一致）。

### 第 3 批（2026-11-30 · 13b7141）：工程质量加固（评估问题整改）

起因：项目评估发现的问题——核心函数过大、mypy 未实际启用、错误分类不准等。

- 引入 mypy 类型检查：开发依赖新增 `mypy`、`types-PyYAML`，`pyproject.toml` 增加 `[tool.mypy]` 配置；全部源码文件通过检查。
- 修复类型检查发现的真实缺陷：会员 CLI 编码前收到暂停/中止信号时读取不存在的 `SteeringSignal.message` 导致崩溃，改为使用 `hint`。
- 统一终止事件类型（`terminal_event_type`），修正若干角色、重试模式和平台分支的类型标注。
- 错误指纹分类更准确：mypy 输出归为“类型错误”，Ruff 规则码归为“代码规范”，lint 与类型检查同时失败时按类型错误处理。
- 测试修订“已应用”判定抽为独立函数；目标路径为目录时直接拒绝，读取测试文件遇到短暂占用时重试一次。
- 拆分节点执行主循环：原约 1000 行的 `_execute_node` 拆为 Coder 派发、Coder 阶段、Tester 阶段、门禁与验证阶段等独立方法，共享状态集中在 `_NodeRun`，行为保持不变。
- Architect 只为公开接口制定契约，不再强制私有辅助方法或内部结构；Critic 不再因计划中提到的私有方法缺失而阻塞已满足公开契约的交付。

### 第 4 批（2026-11-30 · 7a0d57c）：会员 CLI 时间预算、统一的保留现场规则

起因：Codex CLI 跑满固定 300 秒硬超时后改动被整体回滚，由 API Coder 从头重写；串行与并行流水线各自维护一份“保留现场”字符串集合，容易不一致。

- 会员 CLI 的硬超时不再固定 300 秒：每次调用最多使用 Coder 阶段与节点剩余时间中较少的一项；剩余不足 60 秒时不再启动 CLI，直接交由 API Coder。
- 会员 CLI 超时（硬超时或无输出超时）时，如果它在允许范围内的改动全部语法有效，保留这些改动交给质量测试验证，不再回滚后从头重写；有半截文件时仍回滚并接力。
- 看板显示新事件“超时，已保留部分改动”。
- “哪些停止需要保留现场”改为单一定义（`RecoveryPreserved` / `preserves_work`），串行与并行流水线共用，修复了并行流水线未识别 `test_authoring` 标记的不一致。

### 第 5 批（2026-11-30 · 010f6af）：失败反馈不再截断关键报错、长断言按运算符拆行

起因：timed 节点中，门禁输出被截取前 4000 字符后交给 Coder，截断点落在第一个 pytest traceback 内部，真正的 `TypeError`（`TimestampSigner` 缺少 `verify_with_key_index`）5 轮都没传给 Coder；测试文件中已加括号的长断言也仍然超长。

- 失败反馈改为按检查项提取：pytest 只取去重后的异常行（带次数）、出错位置和失败用例；mypy 只取错误行（合并换行）和少量提示；Ruff 只取规则码与位置。每项分配独立预算，测试失败排在最前，并附完整日志路径。
- 测试文件的代码规范问题单列在最后，注明由 Tester 修复、Coder 不得修改 `tests/`。
- 长断言修复改为重新排版整条 `assert` 语句：放不下时在比较运算符处拆行，保留断言消息，按 Ruff 报告的行宽判断；同一行有注释或其他代码时不改动，并继续校验语法树一致。

### 第 6 批（2026-11-30 · 010f6af）：门禁已通过但缺少验收工具时保留现场

起因：timed 节点第 3 轮门禁已全部通过（371 个测试），但 Tester 运行验收条件要求的 `pyright` 时发现目标环境未安装，报告失败；SWE 将其交回 Coder，第 4、5 轮把已通过的代码改坏后熔断。

- 门禁通过而 Tester 仅因工具缺失（“不是内部或外部命令”、`command not found`、`No module named` 等）或自报环境问题而失败时，按环境故障处理：保留现场、不交回 Coder、不重规划，下次从 Tester 继续，停止原因中写明缺少的工具。

### 第 7 批（2026-11-30 · 1165863）：依赖策略——项目已声明的自动安装，其他由用户批准

起因：缺少依赖时 SWE 只能停下等人处理；仓库中已有的 `EnvironmentBootstrapper` 从未接入流水线。参照编码 Agent 的权限层：Agent 只能提出需求，安装与否由策略决定，最终由用户裁决。

- 项目已声明的依赖（`[project.optional-dependencies]`、`[dependency-groups]`、`requirements-dev.txt` 等）缺失时自动安装到目标项目虚拟环境：运行前预检、每个节点开始时，以及 Tester 报告缺少工具时。补装后只重跑 Tester 与门禁，不计入修复轮次。
- 未声明的依赖不会自动安装：Tester 缺少的工具或 Coder 通过新增的 `dependency_request` 申请的第三方库，会在看板弹出审批卡片（包名、申请人、用途、理由）。流水线在原处等待；批准后安装并从暂停处继续，拒绝后理由反馈给 Agent、改用其他方案。无看板时进入“等待审批”状态，可带审批结果恢复。
- 批准的运行时依赖会写入 `pyproject.toml` 的 `[project].dependencies`（原位文本修改，保留注释，解析校验后才保留），之后即视为已声明；开发工具只安装不改项目文件。
- 安全边界：只接受纯 PyPI 项目名（拒绝版本、URL、路径、pip 参数）；只安装到已有虚拟环境，不碰系统 Python；pip 的代理/镜像环境变量只传给安装进程；每次批准记入 `control_audit.jsonl`。
- Coder 与 Tester 被明确禁止自行 `pip install`。

### 第 8 批（2026-12-01 · ed4c7d3）：终审死循环与花费控制

起因：最近两次恢复共花费 $2.27，其中 98% 用于 Critic 终审。代码早已通过门禁，但验收要求 pyright 而门禁不运行它，终审因“缺少 pyright 证据”反复驳回；等待预算确认的 29 分钟又被计入 Critic 阶段，导致误判超时；额度耗尽的 Gemini 模型在每次调用前都被重试。

- 门禁在项目配置（`[tool.pyright]` / `pyrightconfig.json`）或声明 pyright 且已安装时运行 `pyright`，作为与 mypy 并列的静态检查；失败反馈可解析 pyright 输出；pyright 首次下载 Node 失败归为环境问题。
- Critic 终审：门禁未运行的检查缺少证据属于验证缺口，记为 Major，不作为驳回理由；Agent 的自述不算证据。
- 人工等待不计入时限：预算确认、方案/测试修订/依赖审批及人工暂停的时间从阶段和节点计时中扣除。
- 代码、测试与门禁证据自上次终审驳回后完全未变时，不再调用模型重复终审，直接沿用结论并保留现场停止（`review_unchanged`）。
- 模型额度耗尽（HTTP 402、credits depleted、insufficient_quota 等）时自动暂停该模型 30 分钟，期间路由直接跳过；暂停状态持久保存。看板像素工作室中，使用了不可用模型的工位上方显示黄色感叹号，点击弹出模型可用性面板，可为每个模型选择“自动 / 始终使用 / 停用”或在充值后一键恢复，操作记入 `control_audit.jsonl`。整条链都处于自动暂停时仍会尝试未手动停用的模型，避免卡死。

### 第 9 批（2026-12-01 · cbcc9d5）：计划阶段校验验收条件的可验证性

起因：复盘评估发现，run_594e5c5229 最大的浪费源于计划本身——三个节点的验收条件都要求 `pyright` 通过，而门禁在该项目中不会运行 pyright，这个条件从一开始就无法被任何角色证明，最终导致约 $6 的终审空转。

- 门禁新增 `planned_static_checks()` / `verification_tools()`：给出本项目中门禁实际会运行、能提供证据的工具（pytest、mypy、pyright、ruff 等）；`verify()` 与计划校验共用同一份判断，二者不会不一致。
- Architect 的规划提示中列出本项目门禁可用的验证工具，要求验收条件只引用这些工具，其余写成测试可断言的行为。
- 计划通过 DAG 校验后再做证据校验：验收条件点名了门禁不会运行的工具（pyright、pylint、flake8、black 等）时，先自动安装项目已声明的对应工具；仍无法提供证据的，作为校验错误逐条反馈给 Architect 重新规划，在写任何代码之前解决。串行与并行流水线一致。
- 以本次运行的实际计划复核：在当时环境下三个节点都会被拦截；由于项目已声明 pyright，新流程会在规划阶段直接装好并让门禁运行它，计划一次通过。

### 第 10 批（2026-12-01 · f79a377）：通用仓库布局与 SWE-bench 基准模式

起因：要在 SWE-bench 等公开基准上打分，但系统在约 50 处把项目布局写死为 `src/` + `tests/`。SWE-bench 的仓库（django/、sympy/ 包内测试、pytest 的 testing/、matplotlib 的 lib/）都不是这种布局，Architect 的计划会直接被路径校验拒绝。

- 新增 `tools/layout.py` 的 `ProjectLayout`：按仓库自动识别源码根目录、测试根目录，以及测试是否放在包内（`pkg/sub/tests/test_x.py`）。新项目和 `src/` 布局仍是原来的 `src`/`tests` 默认值，行为不变。
- 计划校验、Coder/Tester 写权限与事后审计、门禁（AST、测试计数、Ruff 目标）、测试完整性检查、工作区摘要、diff 范围和 Docker 只读挂载都改为按布局判断。包内测试按路径约定区分：路径中含 `tests/` 目录或文件名为 `test_*.py`，属于测试，只有 Tester 能写；其余属于产品代码，只有 Coder 能写。`django/test`、`sphinx/testing` 这类产品代码不会被误判为测试。
- 布局不是默认值时，会在各角色的规则提示中说明本仓库的实际布局。
- 新增 `eval/swebench.py`（`python -m agentic_swe.eval.swebench run|report`），无人值守运行 SWE-bench 实例并输出官方格式的 `predictions.jsonl`：
  - 仓库检出到 `base_commit` 后重建为只有一个提交、没有 remote 的新仓库，agent 无法查到上游的真实修复；数据集里的隐藏测试字段（FAIL_TO_PASS、test_patch 等）不会加载。
  - 基准模式：计划自动批准，测试修订和未声明依赖自动拒绝，单题硬预算（默认 $1），默认关闭 Critic，不运行目标项目的 Ruff/mypy；门禁只跑 agent 改动或新增的测试（`eval/bench_test_runner.py`，django 用 `runtests.py`，其余用 pytest）。
  - 用 `uv` 尽力为 agent 准备本地测试环境，Python 版本按项目当时支持的版本选择，取不到时退到更新的版本。环境失败不影响提交。
  - 提交只包含产品代码 diff，不含测试文件，避免和官方 test_patch 冲突。节点失败、工作区被回滚时，提交事件快照中最后一次（优先门禁通过的）产品代码 diff。
  - `--model` 让所有角色使用同一个模型，便于和单 agent 基线做同模型对比。支持断点续跑，`metrics.jsonl` 记录每题的花费、调用次数、耗时和状态。
- 新增 `PipelineConfig.gate_overrides_tester_environment`（仅基准模式开启）：门禁通过，而 Tester 只是自己跑测试遇到环境错误（例如用裸 pytest 跑 Django 测试）且没有真的缺少工具时，以门禁结果为准，节点不再被当作环境故障停止。产品代码失败和确实缺少的工具不受影响。与之配套，基准门禁在没有新增或修改的测试时直接失败，不会空跑通过。冒烟验证：django__django-11099 由停止变为一轮通过，门禁用 `runtests.py` 跑了 23 个测试，全部通过，花费 $0.07。
- 评分不在本地进行：本机没有 Docker/WSL，`predictions.jsonl` 交给 SWE-bench 官方云评测 `sb-cli`，或在 Linux 上用官方 harness 评测，再用 `report --results` 汇总。

### 第 11 批（2026-12-03 · 4e6031d）：反妥协结构化辩论治理与 L0–L3 按难度选拓扑

起因：汇总全部 9 次历史运行账单（共 $17.22）发现，规划与方案辩论占总花费的 57.8%，Coder 与 Tester 合计只占 11.3%。同时原辩论结构让 Critic 同时充当“检察官 + 法官”，而 Architect 提示词写死 `MUST ADDRESS` 且没有反驳通道，导致重型任务中频繁向超纲要求与边缘假设妥协（如 `run_594e5c5229` 被迫把未要求的 `pyright` 写进全部节点验收条件并写死冲突的 `@t.overload`；`run_c8831ace63` 把内部局部变量写法塞进接口契约）。此外，单文件小修与高风险跨模块改造此前走同一套重型流程。

- **反妥协结构化辩论与检审分离（`orchestrator/debate_arbiter.py`、`agents/critic.py`、`agents/architect.py`）**：
  - Critic 改为单轮反例审查：Blocker 仅限 5 类白名单（跨节点契约冲突、破坏公开 API、错误文件/符号、违背核心目标、安全边界漏洞），必须附 `location`（`path:line`）与具体可证伪反例 `counterexample`，禁止替决策者编写签名处方或要求门禁未运行的工具。
  - 新增确定性 Blocker 准入闸门（`filter_critic_findings`）：在进入 Architect 之前，自动将点名门禁外检查工具、引用不存在路径或越界行号、以及执行期门禁可直接捕获的单文件标注/格式细节降级为非阻塞 `Major`，转为节点 `execution_notes` 供实现期参考，不污染契约。
  - 废除 `MUST ADDRESS`，改为对称反讨好提示与三态处置协议（`PlanRevision`）：Architect 对每条存活 Blocker 显式选择 `accept_patch`（仅通过 `upsert_nodes` 局部更新受影响节点，不再整表重写，步数上限 4 步）、`accept_note`（转为实现期边缘提示）或 `rebut`（附源码行号或目标边界正式反驳）。防膨胀护栏（`validate_plan_revision`）拦截无故修改无关节点及往 `interface_contracts` 塞局部变量赋值代码的过度妥协行为。
  - 新增零工具无状态中立裁决器（`DebateArbiter`）：取消 Critic 第 2 轮开放式重审；存在反驳/提示降级或处于 L3 严格档位时，由 Python 自动切出双方引用的真实磁盘源码行与邻居契约，单次零工具调用中立 Arbiter（优先跨模型家族，`temperature=0.0`，举证责任在反方）。超纲要求与门禁可检细节一律判 `sustain_architect`。L2 下若判 `sustain_critic`，给予 Architect 最后一次 ≤2 步的最小节点补丁机会，仍未闭环再转人工；L3 直接生成正反证据对照卡转人工拍板。
  - 新增共享探索缓存（`ExplorationCache` / `CachingReadExecutor`）：Architect 初稿阶段读取的文件切片直接复用给 Critic 与增量修订轮，减少重复读盘与输入开销。
- **规划预算护栏与分阶段成本账本（`core/cost_tracker.py`）**：
  - `CostRecord` 与 `CostTracker.summary()` 新增按阶段归因（`triage`、`planning`、`plan_debate`、`execution`、`delivery_review`、`amendment`、`distillation`），输出 `planning_cost_usd` 与 `planning_share_pct`；规划与辩论花费触及档位预算上限（默认最高 25%）时自动停止拉锯。
- **L0–L3 按难度选拓扑与单向动态升档（`orchestrator/topology.py`、`pipeline.py`、`parallel_pipeline.py`）**：
  - 入口难度分级（`assess_task_difficulty`）：先用零成本确定性信号（定位文件数、是否触碰公开接口、安全/签名/鉴权/沙箱/并发等高风险词、项目历史熔断记录）建立安全下限，再可选调用一次零工具轻量模型评估，最终档位取 `max(确定性下限, 模型建议)`，防止乐观漏审。
  - 四档差异化路由：`L0` 跳过 Architect 与所有 Critic，确定性生成单节点，且在目标已有测试、门禁实跑非空且 AST 校验未新增/修改公开函数签名时直接跳过 Tester 落盘检查点；`L1` 采用 ≤5 步轻量 Architect，关闭方案辩论与交付终审；`L2` 启用标准 Architect、反妥协审查与按需并行 worktree，交付终审仅对触碰公开接口或带风险标记的节点开启；`L3` 启用前沿强模型、必经异构 Arbiter 复核与全节点交付终审。强顺序推理且不可并行的任务自动收敛为紧凑串行节点。
  - 运行时单向动态升档（`escalate_state_topology`）：触发熔断重规划、Coder 越界触碰其他源码文件或发起契约修订时，对剩余未完成部分自动升 1 级（只升不降），已完成检查点保留。
- **Cockpit 看板支持（`dashboard/`）**：底部任务栏新增拓扑档位下拉框（默认“自动分级 L0–L3”，支持手动指定档位），顶部状态栏显示实时拓扑徽章（含升档轨迹）与规划花费占比，审批横幅支持并排展示红队反例、决策官反驳与中立 Arbiter 裁决意见。

### 第 12 批（2026-12-04 · 8090431）：节点生命周期内核——显式状态机 + 纯转移函数（重构第一阶段）

起因：回看第 1–11 批共 66 条修复，其中 23 条（35%）属于同一类问题：节点该交给谁（`next_role`）、从哪一阶段继续（`resume_stage`）、该回滚还是保留现场（`recovery_preserved`）、何时停止。这些状态散落在 `TaskNode` 的 6 个字段里，被串行、并行、恢复服务、看板和 MCP 中约 50 处代码直接赋值，非法组合只能等真实运行撞上才暴露。

- **新增纯函数内核 `orchestrator/lifecycle.py`**：
  - 节点状态改为封闭的和类型：`Pending`、`Active`、`Blocked`、`Failed`、`Completed`、`Skipped`。每个非终态都携带“下一位执行角色”（coder/tester/critic）和重试模式（normal/retry/verify），“没有角色负责的失败”在类型上无法表达。
  - 23 种事件（如 `CoderTurnFinished`、`VerificationFailed`、`BreakerTripped`、`SoftRestarted`）只描述发生了什么；`transition(state, event) -> Transition(state, effects)` 是唯一决策点，不碰 git、模型和文件系统。非法事件序列抛出 `IllegalTransition`：工作类事件（如启动 Coder、进入终审）只能在运行中发出，停止类事件（熔断、环境故障、暂停或中止、保留现场停止）在任何未完成状态都允许，停止流程本身不会因状态校验而崩溃。暂停时记录的是当时的角色，终审中暂停，恢复后继续终审。
  - 副作用以数据返回（`Rollback`、`Preserve`、`AwaitHuman`），由调用方执行：恢复服务和并行波次是否回滚，现在都由内核决定。
  - `read_state` / `write_state` 与原有字段互相投影，`state.json` 格式不变，旧运行记录可以直接续跑；旧代码写出的非规范字段组合会归一化为等价语义。
- **全部生命周期写入改走 `advance(node, event)`**：`pipeline.py`、`parallel_pipeline.py`、`recovery_service.py`、`mcp/workbench.py`、`dashboard/run_manager.py` 中的直接赋值全部替换。失败后交给哪个角色修复的路由逻辑（原先是 `pipeline.py` 中的一段内联布尔表达式）移入内核的 `route_verification_failure`。
- **借内核发现并修正的 3 处不一致**：
  - 保留现场标记不会被清除：节点软重启并重新运行后，上一次停止时的 `recovery_preserved` 仍留在证据里，可能让并行恢复误判失败来源。现在节点回到运行状态即清除。
  - MCP 外部验证把节点标为完成，但没有清掉 `external_repair_validation=True`，留下“已完成却仍在验证模式”的矛盾状态。
  - 并行波次失败时，“重试或验证模式下不回滚”只靠失败来源标记间接成立；一旦标记缺失（例如被上一条清理掉或来源未被识别），节点就会被回滚，而串行熔断从不回滚这类节点。现在由内核统一保证，两条路径规则一致。
- **测试（`tests/test_lifecycle_kernel.py`，新增开发依赖 `hypothesis`）**：
  - 穷举：146 个状态 × 1,326 个事件（共 193,596 对，其中 13,509 对合法），逐一检查不变式：重试或验证模式下从不回滚；回滚只会以 `Failed` 结束；进入停止状态必然保留现场；验证模式绝不启动 Coder；等待人工决定后必由 Tester 继续；`Completed` 只接受并行合并相关的事件；暂停不重置任何东西。
  - 可达性：从任意非 `Skipped` 状态出发，都存在到达 `Completed` 的路径，不存在死路。
  - 差分测试：新路由与旧内联表达式在全部 1,280 种失败事实组合 × 3 种角色上逐一比对，结果一致。
  - Hypothesis 状态机测试：随机生成事件序列作用于真实的 `TaskNode`，每一步检查持久化字段与内核状态一致，且被拒绝的事件不改动任何字段。
  - 架构适应度测试：用 AST 扫描整个 `src/`，除内核外任何代码直接给生命周期字段赋值都会让测试失败。
  - 变异验证：人为删掉“重试模式不回滚”或“验证模式禁止 Coder”任一规则，测试都会失败。

### 第 13 批（2026-12-05 · 37c7f67）：基准模式的评分可信度——提交已验证版本、禁止联网

起因：检查基准模式时发现两处会影响分数可信度的问题：流水线未完成时总是提交最终留在仓库里的 diff，即使之前出现过门禁全绿的版本、之后又被改坏；Agent 的 Shell 没有限制联网，理论上可以查到上游修复，正式跑分无法证明“没有作弊”。

- 提交选择：流水线未完成、且存在与最终版本不同的门禁全绿版本时，提交全绿版本（来源记为 `green_over_final`），被替换下来的版本另存为 `final_unverified.patch` 供核查；其余情况保持原规则。
- 禁止联网：基准模式下所有角色的 Shell 拦截 curl/wget、`git clone/fetch/pull`、`pip install/download`、`uv add`、`Invoke-WebRequest` 等联网命令，并把代理环境变量指向本地无效端口、设置 `PIP_NO_INDEX`，使走代理的工具也无法联网；命令中仅出现 URL（如离线构造请求对象）不拦截。
- 审计：每次拦截写入 `tool_logs/network_audit.jsonl`，汇总进 `metrics.jsonl`（`network_blocked`、`network_commands`），报告中给出“记录到 0 次联网尝试”或具体次数，可作为跑分说明的证据。
- 普通（非基准）运行不受影响：`PipelineConfig.deny_network` 默认关闭。

### 第 14 批（2026-12-05 · 506898a）：Agent HUD——订阅剩余用量与本机用量账本

新增看板 HUD，集中显示各会员 CLI 的官方剩余额度、API 平台余额和本机 token 用量。

- 官方额度读取（`core/hud_accounts.py`）：Claude Code（`get_usage` 控制请求 / 本地缓存）、Codex（`codex app-server` 的 `account/rateLimits/read`，失败时退回本地会话记录）、Antigravity（仅在手动刷新时运行 `/usage`，平时用缓存）；DeepSeek、OpenRouter、SiliconFlow 及中转站的实时余额。
- 本机账本（`core/hud_ledger.py`，SQLite）：增量扫描 `~/.claude/projects` 与 `~/.codex/sessions` 的对话记录并去重，记录额度采样，计算消耗速率、预计耗尽时间与节奏（超前/落后），给出 24 小时分时用量和订阅折算价值。
- 看板：`/api/hud/summary`、`/api/hud/refresh`；HUD 卡片显示每个窗口的用量、重置倒计时和消耗速率；官方额度同步到会员 CLI 席位，额度用尽的席位不再被优先派发。

实机核对后修复的显示偏差（HUD 曾显示 Codex 5 小时已用 17%、7 天已用 7%，官方实际为 0% 与 50%）：

- Codex 官方查询改为保持输入打开的逐条 JSON-RPC 会话；原先一次性写完请求即关闭输入，`codex app-server` 读到结束就退出，从未返回数据。
- 退回读会话记录时按修改时间在所有日期目录中选文件，并取时间戳最新的记录；恢复旧会话时新数据会追加在旧日期的文件里。
- 读数早于重置时间、而重置时间已过的窗口作废旧数值，显示“已重置 · 等待新读数”；该推断值不计入消耗速率采样，也不会使席位被判为额度用尽。
- Claude 账号为 Pro/Max 订阅时，不再提示“可能为 API Key 模式”，改为说明当前无法离线读取并指向 `/usage`。

限制：在未发起过对话的进程中，Claude Code 不提供订阅窗口用量，HUD 目前无法离线读取 Claude 的剩余额度。

### 第 15 批（2026-12-13 · f53b31c）：提示缓存——让各步请求的前缀保持稳定

起因：上下文折叠每一步都重新计算，折叠窗口每步滑动一条消息；最后一步和修复步又直接去掉工具列表。这两点都会改变请求前缀，模型服务商的提示缓存几乎每步都失效。

- 折叠改为“粘性、分批”：消息一旦折叠，本次运行内保持逐字节不变；只有累计到 `compact_batch_size`（默认 3）条可折叠消息时，水位线才前移一次。
- 最后一步和修复步保留工具列表，改发 `tool_choice="none"`（OpenAI、Anthropic、Gemini 适配器均支持）。
- 最新一条尾部消息带滚动缓存断点；Anthropic 请求最多保留 4 个 `cache_control`，优先保留工具、系统提示和最新的断点。
- 新增离线评估：设置 `AGENT_TRANSCRIPT_DIR` 即可录制未折叠的原始对话记录，再用 `python -m agentic_swe.eval.cache_replay <目录>` 在同一轨迹上对比新旧策略的可缓存比例，无需调用 API。

### 第 16 批（2026-12-13 · cb16ae1）：每个项目支持多个会话

- 每个项目工作区可以有多个会话，各自保存聊天记录、运行指针、Agent 轨迹和最近错误。旧数据自动迁移为第一个会话，旧字段继续同步，保持兼容。
- 新增接口 `/api/sessions` 和 `/api/sessions/{create,select,rename,delete}`；选择工作区和启动运行可以指定 `session_id`。状态接口返回当前会话、会话聊天记录和各项目的会话列表。
- 有任务运行时不能新建或切换会话；删除最后一个会话后自动新建一个空白会话。

### 第 17 批（2026-12-13 · 6f2a952）：MCP 接入中心、会话侧栏与 HUD 停靠栏

- MCP 双向管理（`mcp/manager.py`）：
  - 作为客户端：外部 MCP 服务的增删改、启用/停用、粘贴 JSON 导入、按角色授权和密钥打码，原子写入 `mcp_servers.yaml`（已加入 .gitignore）并即时热加载。连接探测执行 `initialize` + `tools/list`（可选 `resources/list`），有严格超时，Windows 上会清理整个进程树。
  - 作为服务端：检查、一键安装或移除 Antigravity、Claude Code、Cursor、Codex CLI 配置中的 `agentic-swe` stdio 条目；提供可复制的 JSON/TOML/CLI 片段和进程内自检。
  - MCP 客户端日志打码时，服务自身 env 中疑似密钥的值也会被遮盖。
- 看板：新增“MCP 接入中心”视图；侧栏按项目列出会话，顶栏显示当前会话，可新建、重命名；计费轮盘与右侧 HUD 条合并为左下角 Agent HUD 停靠栏，悬停展开详情。

### 第 18 批（2026-12-13 · a68357f…2104ee0）：工程基础——换行符、格式、拆分大文件、前端测试与 CI

起因：项目梳理发现，91 个文件不符合 `ruff format`；Windows 上每次 diff 都有 LF/CRLF 警告；`run_manager.py` 有 2,800 行，同时负责运行、名册、会话和 MCP；看板是一个 416 KB 的单文件，且没有前端测试；仓库没有 CI。

- 换行符（a68357f）：新增 `.gitattributes`，仓库和各系统的工作区一律使用 LF，只有 `.bat`/`.cmd` 使用 CRLF。
- 格式（22ccd14、5f08265）：全仓执行一次 `ruff format`，只做机械改动。该提交已登记到 `.git-blame-ignore-revs`，本地可用 `git config blame.ignoreRevsFile .git-blame-ignore-revs` 让 blame 跳过它。
- 拆分 `run_manager.py`（d71db3d）：名册、工作区与会话、MCP 控制面三块移入 `roster_mixin.py`、`workspace_mixin.py`、`mcp_mixin.py`，由 `CockpitRuntime` 继承。方法体不变，公开方法仍在 `CockpitRuntime` 上。各 mixin 声明自己依赖的属性，mypy 照常检查。`run_manager.py` 从 2,811 行降到约 1,560 行。
- 拆分看板前端（5d9f261）：`index.html` 只保留页面结构（约 1,000 行），样式移到 `cockpit.css`；脚本按原有分区拆成 `js/` 下 11 个文件，按原顺序加载，代码原样搬移。服务端启动时读入 `static/` 下的 CSS/JS，只提供这些文件，其余路径一律返回 404。
- 前端冒烟测试：`tests/cockpit_smoke.js` 用桩 DOM 在同一个 V8 上下文中按页面顺序执行全部脚本，能发现语法错误和加载期错误（例如顶层引用了后面文件才定义的函数）；`test_cockpit_frontend.py` 还检查资源引用、Content-Type 和 404。没有 Node.js 时这几项自动跳过。
- CI（2104ee0）：GitHub Actions 在 Ubuntu 上跑 `ruff check`、`ruff format --check`、`mypy`（工具版本固定），在 Ubuntu 和 Windows 上跑全量 pytest。

未做：`orchestrator/pipeline.py`（约 4,100 行，`SerialPipeline` 单类约 3,900 行）暂不拆分。节点阶段方法依赖宿主上的十几个方法和属性，测试还会替换模块级的 `active_clock`；简单拆成 mixin 只是把代码挪个位置，需要先理清阶段之间的协作接口，再单独做。

### 第 19 批（2026-12-14 · cf6727e…401350c）：CI 首次跑通

起因：第 18 批的 CI 第一次运行时，只有 Windows 测试通过；mypy 和 Ubuntu 测试失败，而且查看任务日志需要登录，看不到失败原因。

- 类型检查（cf6727e）：只在 Windows 上执行的调用（`ctypes.windll`、`CREATE_NEW_PROCESS_GROUP`）原先用 `os.name` 判断，mypy 不认这种写法，在 Linux 上报了 7 个错误。现在改用 `sys.platform == "win32"` 判断，运行行为不变。本地可用 `mypy --platform linux src` 复现 Linux 上的检查结果。
- CI（128d5a4）：pytest 输出 JUnit 报告，测试失败时由 `.github/scripts/junit_annotations.py` 把每个失败用例写成注解，不登录也能在运行页面上看到。各个 action 升级到不再使用 Node 20 的版本。
- 测试按平台区分（e24a872）：在 Linux 上，反斜杠是 POSIX shlex 的转义符，Windows 风格的虚拟环境路径不该被放行，因此 shell 白名单测试改用当前平台的路径。预算弹窗是只在 Windows 上使用的 Tk 窗口，在其他平台上跳过它的冒烟测试。
- 浮点误差（401350c）：会员 CLI 的单次会话时限原先用"截止时间 − 当前时间"算出；时钟读数很大时，结果可能比阶段预算多出极小的一点（例如 120.00000000000006 秒）。现在把它舍入到毫秒。

结果：第三次运行（#49381125154）中，lint、类型检查以及 Ubuntu、Windows 上的测试全部通过。

### 第 20 批（2026-12-14 · e3d7586）：精简看板左侧栏——默认只保留项目与会话，功能页收纳进设置

- 左侧栏去掉顶部的五项视图导航栏，默认直接展示“项目与会话”树，品牌栏右侧仅保留轻量的“⚙ 设置”按钮。
- 协作工作台、计费中心（Billing）、知识库（RepoMap & Wiki）和 MCP 接入中心（含实时接入数量角标）统一收纳进“⚙ 设置”弹窗顶部的功能入口卡片区，点击任意卡片即自动关闭弹窗并切换视图；下方保留原有的全局工作站与语言规则。
- 计费中心、知识库和 MCP 接入中心顶栏新增“← 返回工作台”按钮；在任意子页面点击左侧栏项目、会话或左上角品牌标志也会直接切回主对话工作台。

### 已知限制

- 自动格式修复只覆盖 I001、W291、W292、W293、W391 和可安全换行的简单长断言，且仅作用于节点自身的测试文件；其他 Ruff 问题仍由 Tester 处理。
- 依赖自动安装目前只支持 Python（pip），需要联网；npm、cargo 等工具链尚未支持。
