# 自研多 Agent 编程协作系统（Agentic SWE）项目记忆快照（v2.0）

## 1. 项目定位
从零自研一套用于**代码编写与项目创作**的多 Agent 协作系统，具备**层级决策、分层知识供给、安全流水线执行、局部红队查证辩论、防死循环熔断、长期记忆进化、全链路实时可视化与热干预**能力。

## 2. 核心架构决策

### 2.1 模型路由、成本账本与上下文工程（Model & Context）
- **异构 LLM 混搭与健壮性**：通过统一协议 + Adapter 模式（`core/llm_router.py` + `models.yaml`）为不同角色分配不同模型，预留 `openai_compatible` 适配器无缝对接本地 Ollama/vLLM。内置 **429/5xx 指数退避 + Fallback 降级**、**Thinking/Reasoning Token 隔离透传**与**并发 Tool Calls 统一封装**。
- **内置成本账本（`core/cost_tracker.py`）**：每次调用强制记录 `input / output / cache_read / cache_write tokens`、耗时与预估费用，驱动预算熔断与后续评测。
- **私有 Session + 共享黑板 + 分层缓存**：
  - 不同 Agent **不共享原始对话记录**，跨角色通过共享黑板（`ProjectState`）按需投影干净的上下文（任务单 + 契约 + `git diff` + 真实报错）。
  - 单 Agent 内部采用 **3 层 Prompt 缓存结构**：`Static Prefix`（固定角色提示 + 工具 Schema + 静态规范，强缓存）➔ `Task Snapshot`（节点启动时固定的任务上下文包，半静态）➔ `Dynamic Tail`（工具调用轨迹，尾部追加），严禁每轮修改 System Prompt 击穿缓存。
  - **上下文折叠（Context Compaction）**：`BaseAgent` 自动将早期轮次的冗长 `read_file` / `run_shell` 输出折叠为摘要指针（保留日志路径），防止长循环上下文膨胀。

### 2.2 编排引擎（宏观 DAG + 微观有界循环 + Git 事务层）
- **宏观层（DAG + 工作区隔离演进）**：
  - Architect 输出强类型任务依赖图（含 `target_files`、`must_reuse`、`context_refs`）。
  - **执行策略**：Phase 2 先按拓扑序**串行执行**保稳；Phase 3 引入 **`git worktree` 独立工作区隔离**后再开启无冲突节点并行，节点完成后经 **Merge / Integrator Gate** 合入主干并跑全量回归。
- **微观层（有界循环 + 测试权责分离）**：
  - 每个 DAG 节点内封装 `Coder ↔ Tester` 自愈循环。
  - **测试分级与申诉协议**：区分“锁定的契约/验收测试”与“实现期调试测试”。Coder 严禁改测试，Tester 严禁为通过而削弱断言；若实现期发现测试本身有 Bug 或契约不合理，Coder 可提交 `ContractAmendmentRequest` 交由 Critic 仲裁或人工审批放行。
  - **集成验证门禁**：节点收尾与合入前强制执行确定性静态检查（AST 语法 + Linter + Typecheck + 历史回归测试）。
- **决策层 4 道防线**：
  1. 确定性硬校验（拓扑判环、文件存在性、依赖冲突检测）。
  2. 可运行接口契约先行。
  3. 异构红队只读查证辩论（Architect vs Critic）：Critic 具备只读工具查证事实，问题按 `Blocker / Major / Minor` 分级，仅 `Blocker` 打回，辩论上限 1~2 轮，超时带分歧摘要转人工。
  4. 人工审批卡点（`WAIT_FOR_APPROVAL`）+ 底层报错触发 `REPLAN`（配置宏观 `max_replans` 上限）。
- **防死循环 4 道保险丝 & Git 事务化 Checkpoint**：
  1. 双重步数上限（单轮工具步数 + 节点修复轮次）。
  2. **归一化报错指纹 + 滑动窗口震荡检测**：剥离路径/时间戳/内存地址/易变行号后计算指纹，检测连续重复及窗口内 **A→B→A 震荡环**与无净进展停滞（Churn）。
  3. 熔断升级（上报 Architect 重规划或挂起转人工）。
  4. 预算/耗时熔断 + **Git 绑定 Checkpoint**：`state.json` 每个检查点强制绑定 `git_commit_sha`，失败回滚或 `REPLAN` 时自动 `git reset --hard <last_good_sha>`。

### 2.3 分层记忆与角色分级知识权限（Knowledge & Scoping）
- **三层知识底座（同源供给，差异化分发）**：
  1. **热知识（Wiki 管全局）**：全局个人偏好库（`user_preferences.md`，修改需人工确认）+ 单项目 Wiki；由唯一写手 `Librarian Agent` 在**验收合入后**蒸馏更新，附带 `commit_sha`/依赖版本以淘汰过期记忆。
  2. **中观导航（多语言 AST Repo Map）**：基于 **`tree-sitter`** 解析多语言文件/类/函数签名与注释，按 Token 预算与依赖跳数动态裁剪，Architect 通过 `must_reuse` 强制复用。
  3. **微观定位与冷经验**：日常查源码用 `ripgrep` 精确检索；历史踩坑与超大型代码库沉降进向量 RAG（预留 `BaseEmbedder` 接口）。
- **分角色知识范围递减 + 引用下发（`ContextRefs`）**：
  - Architect / Critic：全局 Wiki + 全局粗粒度 Repo Map + 全库 RAG 只读；仅只读源码，无写与 Shell 权限。
  - Coder：编码规范子集 + 上层下发 Wiki 切片 + 局部 1~2 跳 Repo Map + 报错触发 RAG 反查；仅写节点 `target_files`（限 `src/`），源码只读，受限 Shell。
  - Tester：测试规范 + 契约 + 边界坑点 + 接口层 Repo Map + 历史回归 RAG；仅写 `tests/`，源码只读，Shell 跑测与静态检查。
  - Librarian：异步运行，唯一具备 Wiki / RAG 写权限，只读 `git diff` 与 `events.jsonl`。
  - **引用打包下发**：上层仅传递 `context_refs` ID（`wiki_sections` / `rag_ids` / `reuse_symbols`），由编排引擎拉取**原文切片**组装为 `ContextPacket` 注入下层，严禁二次转述失真。

### 2.4 安全工具层、环境隔离与 Windows 工程避坑规范
- **读/查工具**：`read_file`（行号分页）、`list_dir`、`ripgrep_search`（缺 `rg` 时自动降级纯 Python 检索）。
- **写工具**：优先局部 `search_and_replace`（唯一匹配、保留 CRLF/LF、失败附带上下文）+ `create_file` + 受控覆写逃生舱（小文件或连续局部替换失败后解锁）。
- **防测试作弊三层防御**：`Path.resolve()` 防穿越 + 每轮/测前 **`git status/diff` 事后文件审计与强制还原 `tests/`** + 后期 Docker `:ro` 挂载。
- **Windows 终端与环境安全**：Environment Bootstrapper 独立虚拟环境 + 最小化环境变量白名单（绝不透传主控进程 LLM API Key）+ Windows 进程树强杀（JobObject / `taskkill /F /T /PID`）+ 首尾截断与完整日志落盘 + **Secret Scrubber 密钥脱敏**。
- **依赖策略（`orchestrator/dependency_service.py`）**：Agent 只能提出依赖需求，不能自行安装。目标项目已声明的依赖视为预先批准，缺失时自动装入项目虚拟环境；未声明的依赖进入 `DependencyRequest`，由用户在看板批准或拒绝（与测试修订审批同一机制，流水线原地等待）。批准的运行时依赖写入 `[project].dependencies`。

### 2.5 事件流、可视化看板、热干预与评测体系
- **事件溯源（`EventBus`）**：写入精简版 `events.jsonl`（摘要 + 日志路径 + Token/费用）并通过 FastAPI WebSocket 广播。
- **人机热干预**：支持实时 `PAUSE` / `INJECT_HINT` / `ABORT`。
- **评测与回放（Eval & Replay Harness）**：基于黄金任务集持续追踪 `Pass@1`、平均步数、单任务费用、熔断率与工具报错率。

### 2.6 存储与部署规划
- 本地重数据统一收口于 `D:\agent_workspace\`；轻量同步仅同步 `global_wiki`、项目 Wiki 与配置模板；未来上云首选 GCE + GCS。

## 3. 分阶段演进路线
- **Phase 1 (v0.1)**：单兵闭环与安全底座（`config.py` / `models.yaml` / `cost_tracker.py` / `llm_router.py` / `tools/` / `base_agent.py` / 安全单测）。
- **Phase 2 (v0.2)**：最小多 Agent 串行流水线（`Architect -> Coder ↔ Tester` + `ContextRefs` + Git Checkpoint + 审计门禁 + 报错熔断 + `events.jsonl`）。
- **Phase 3 (v0.3)**：可视化看板 & 热干预 + `tree-sitter` Repo Map + 热 Wiki / `Librarian` + Critic 只读审查 + `git worktree` 并行 DAG。
- **Phase 4 (v1.0)**：`DockerExecutor` + 冷经验向量 RAG + Eval Harness + GCE/GCS 上云。

## 4. 验收可靠性约束（2026-11-29）

- Tester 写入范围限定为节点声明的 `test_files` 和已批准修订的测试文件。`conftest.py`、测试包 `__init__.py`、pytest 配置和启动钩子禁止由 Tester 修改；Shell 写入同样接受事后审计。
- Coder 和 Tester 均可提交 `amendment_request`。批准仅解锁一次测试编辑轮次；等待审批时保留现场，恢复后直接进入 Tester。测试修订失败不会消耗 Architect 重规划次数。
- 门禁对照 Git 基线检查既有测试/fixture 是否未经审批被修改，并检查新增测试中的持久化生产对象替换。该静态检查是防线之一，不是任意 Python 代码的安全沙箱。
- pytest 默认生成独立 JUnit XML。门禁记录命令、退出码、日志、结构化结果路径、Git SHA、源码/测试/配置内容摘要；测试执行期间改动这些输入或全部跳过测试均不能验收。看板以 `verified_passed` 显示状态，模型声明另存为 `reported_passed`，不一致时发出事件。
- 运行前收集基线测试以识别 pytest 配置故障。环境错误保留代码现场并停止，不通过回滚代码或重规划来修复。测试收集时发现的产品错误允许进入正常修复流程。
- 并行子任务的环境故障同样不会触发重规划；未验收 worktree 的路径与分支保存在节点 `verification_evidence.retained_worktree` 中，供排查和恢复。恢复时复用该工作区和审批状态，不重新初始化现场。合并后的全量回归证据记录在 `merge_verification` 中。
- `IntegrationGateConfig.use_project_checks=True` 时，项目在 `pyproject.toml` 声明的 Ruff、mypy 检查进入门禁；Ruff 显式禁用自动修复。需要在目标环境安装项目声明的检查工具。
- `ParallelPipelineConfig.review_delivery=True` 默认启用最终 Critic 审查（同时要求 `enable_critic_review=True`），检查实际代码、测试 diff、验收条件和执行证据。串行 API 可通过 `PipelineConfig(review_delivery=True)` 启用，需配置 Critic 模型。
- 可通过 `IntegrationGateConfig(acceptance_test_dir=...)` 指定人工维护的独立验收目录。该目录必须在目标工作区之外，测试使用目标源码和解释器运行，不加载目标项目的 pytest 配置/conftest，并记录验收集摘要。系统不会把 agent 自己生成的测试自动标记为独立验收集。
