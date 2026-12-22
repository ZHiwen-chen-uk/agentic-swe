# Agentic SWE

[English](README.md)

自研的多 Agent 编程协作系统。Architect 拆解任务并制定契约，Coder 与 Tester 在有界循环中实现和验证，Critic 只读审查，Librarian 沉淀长期记忆。整个过程由确定性门禁验收，并通过本地看板实时观察和干预。

> 当前版本：**1.1a**（预览版，Python 包版本 `1.1a0`）。详细修复记录见 [CHANGELOG.md](CHANGELOG.md)，架构设计见 [docs/ARCHITECTURE_v2.md](docs/ARCHITECTURE_v2.md)。

---

## 特性概览

- **层级决策与反妥协辩论**：Architect 输出强类型任务 DAG（`target_files`、`must_reuse`、`context_refs`），先过确定性校验（判环、文件存在性、依赖冲突、验收条件可验证性），再按任务难度进入单轮反例审查。Critic 只报可证伪反例与行号、不开代码处方；Architect 通过 `accept_patch` / `accept_note` / `rebut` 做节点级增量修订，争议项交由零工具中立 Arbiter 依源码切片一次性裁决，防止决策者向超纲要求妥协与多轮重写空转。
- **L0–L3 按难度选拓扑**：入口结合确定性安全下限与轻量评估自动分流——`L0` 单文件微修直通 Coder 与门禁（纯内部修改且既有测试非空通过时自动免跑 Tester），`L1` 走轻量规划免辩论，`L2` 标准跨模块审查与选择性终审，`L3` 高风险/核心架构走完整前沿对抗与异构裁决；执行期受阻时自动单向升档。
- **测试权责分离**：Coder 只写产品代码，Tester 只写节点声明的测试文件。契约测试锁定后只允许追加；需要修改既有测试时走 `amendment_request` 审批。
- **确定性门禁**：AST 语法、pytest（JUnit XML）、Ruff、mypy、pyright（项目声明时）以及测试完整性检查。验收以门禁证据（`verified_passed`）为准，模型自述另存为 `reported_passed`，不作为证据。
- **防死循环**：双重步数上限、归一化错误指纹与 A→B→A 震荡检测、预算与时限熔断，Git 绑定检查点可回滚到最后一次良好状态。
- **保留现场与恢复**：环境故障、只剩静态检查失败、超时、终审结论未变等情况下保留工作区，不回滚也不重规划。支持任务级软重启（AI 修复后继续）和手动或外援修复后验证。
- **串行与并行流水线**：并行模式下，每个节点在独立的 `git worktree` 中执行，经 Merge / Integrator Gate 合入后跑全量回归。
- **异构模型路由**：`models.yaml` 为不同角色配置不同模型（OpenAI、Anthropic、Gemini、本地 Ollama/vLLM），内置 429/5xx 退避与降级。额度耗尽的模型会自动暂停 30 分钟。也可以调用会员 CLI（如 Codex CLI）作为 Coder，CLI 调用受时间预算约束。
- **成本账本**记录每次调用的 input / output / cache tokens、耗时与费用。看板软重启会沿用该次运行的累计花费和预算上限。拒绝加额后停止新请求，已经发出的请求仍可能结算。主动重启时如仍达到预警线，会在首次请求前重新确认加额。人工等待时间不计入阶段时限。
- **分层知识**：项目 Wiki 与全局偏好（热知识）、tree-sitter 多语言 Repo Map（导航）、ripgrep 与向量 RAG（踩坑经验，即冷知识）。各角色的知识范围逐级收窄，通过 `ContextRefs` 下发原文切片。
- **依赖策略**：项目已声明的依赖缺失时自动装入目标项目虚拟环境；未声明的依赖需要用户在看板上审批。Agent 不能自行 `pip install`。
- **安全执行**：路径防穿越、事后 `git diff` 审计并强制还原越权改动、最小化环境变量白名单（不透传 API Key）、Windows 进程树强杀、密钥脱敏，可选 Docker `:ro` 挂载。
- **看板与热干预**：本地 Cockpit 看板（含像素工作室视图），支持实时暂停、注入提示、中止，以及预算确认、方案/测试修订/依赖审批和模型可用性管理。
- **通用仓库布局**：自动识别源码根、测试根，以及测试是否放在包内，不局限于 `src/` + `tests/` 布局。

## 架构

```mermaid
flowchart TD
    U["用户 / Cockpit 看板"] -->|需求 / 审批 / 热干预| A["Architect<br/>任务 DAG + 契约"]
    A --> V{"确定性校验<br/>DAG / 路径 / 验收可验证性"}
    V -->|不通过| A
    V --> CR["Critic 只读审查"]
    CR -->|Blocker| A
    CR --> N["DAG 节点（串行或 worktree 并行）"]
    subgraph Node["节点内有界循环"]
        C["Coder<br/>只写产品代码"] --> T["Tester<br/>只写节点测试"]
        T --> G["集成门禁<br/>AST / pytest / Ruff / mypy / pyright / 完整性"]
        G -->|结构化失败反馈| C
    end
    N --> Node
    G -->|通过| D["Critic 终审"]
    D --> M["合入 + 全量回归"]
    M --> L["Librarian<br/>蒸馏 Wiki / RAG"]
```

## 目录结构

```
src/agentic_swe/
├── agents/        # Architect / Coder / Tester / Critic / Librarian 及 BaseAgent
├── core/          # 模型路由、成本账本、熔断器、事件总线、状态、热干预、模型健康
├── orchestrator/  # 串行/并行流水线、门禁、验证、计划/恢复/依赖/审计服务、worktree
├── knowledge/     # Repo Map、向量 RAG、Wiki、上下文打包、工作区记忆
├── tools/         # 安全执行器、Docker 执行器、环境引导、依赖、密钥脱敏、仓库布局
├── mcp/           # 双向 MCP 协议支持：MCP Server（外部 AI IDE 接力）+ MCP Client（外部知识/工具桥接）
├── dashboard/     # Cockpit 本地看板（HTTP + SSE + POST /mcp）与运行管理
├── eval/          # 黄金任务评测、回放、SWE-bench 适配
├── cloud/         # GCS 轻量同步
└── desktop.py     # 原生桌面窗口启动器
deploy/            # GCE + GCS 部署（Dockerfile、启动脚本、说明）
docs/              # 架构文档
tests/             # 单元与集成测试
```

## 快速开始

### 环境要求

- Python ≥ 3.12（Agentic SWE 自身需要 3.12 语法，目标项目可使用独立的 Python 环境）
- Git
- 可选：`rg`（ripgrep，缺失时会退回纯 Python 检索）、Docker、`uv`（SWE-bench 模式）

### 安装

```powershell
git clone https://github.com/ZHiwen-chen-uk/agentic-swe.git
cd agentic-swe
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,providers]"
# 可选：tree-sitter Repo Map、原生桌面窗口
pip install -e ".[repomap,desktop]"
```

### 配置

1. 复制 `.env.example` 为 `.env`，填入需要的 API Key（`OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`GEMINI_API_KEY`），并按需修改工作区路径和默认预算。
2. 编辑 `models.yaml` 配置模型、价格与重试参数，也可以在看板的角色分配界面中设置。

> [!CAUTION]
> `.env` 已加入 `.gitignore`，请勿提交任何密钥。

### 启动

```powershell
# 本地看板（默认 http://127.0.0.1:8765）
agentic-swe-dashboard

# 原生桌面窗口（依次尝试 pywebview、Edge/Chrome --app 模式、默认浏览器）
agentic-swe-app
```

Windows 下也可以直接双击 `launch_app.bat`。

只需检查现有代码时，请在看板勾选**只读分析**。此模式不初始化 Git、不暂存文件、不提交基线。报告和事件保存在运行目录。普通代码交付模式会创建 Git 基线，建议启动前先整理项目中尚未提交的改动。

**验收与恢复**　节点声明、锁定和补充的每个测试文件都需要有实际执行的用例。文件未收集或整份跳过时，其他用例通过也无法完成验收。系统用已验证的 Git 文件树生成检查点。如果在验证后修改代码或提交了新版本，请保留现场并重新验证。并行工作线程异常时，可从看板查看未合入的工作区。

中间工作提交仍使用 `git commit`。最终压缩这些提交时，系统用 `git commit-tree` 和校验原提交的 `git update-ref` 写入检查点，避免重新暂存验证之后的改动。这一步不会再次运行普通提交钩子。必须在交付前执行的检查应配置在验证门禁中。

**预算控制**　看板端点 `/api/runs/budget` 的运行中调整需携带 `workspace_root` 和 `run_id`。有待处理的预算确认时，调整或调用 `/api/approvals/budget` 还需携带本次 `request_id`，可从看板状态的 `steering` 中取得。已处理或过期的请求会被拒绝。空闲时只调整默认预算，无需这些标识。

> [!WARNING]
> 看板只应监听本机。部署到云端时，请通过 SSH / IAP 隧道访问，不要把 8765 端口暴露到公网，详见 [deploy/CLOUD_DEPLOY.md](deploy/CLOUD_DEPLOY.md)。

## MCP 双向互通（Server + Client）

### 1. 作为 MCP Server（供 Antigravity / Codex / Claude Code 接力开发）

支持通过 `stdio`（无需提前打开网页看板，直读 `.agent_workspace` 磁盘状态并自动探测联动本地看板）或看板 `POST /mcp` 端点接入外部 AI IDE：

```powershell
# 启动 stdio MCP Server（可配置到外部 AI IDE 的 mcpServers 中）
python -m agentic_swe.mcp --default-workspace D:\your_project
# 或在重新 pip install -e . 后直接调用脚本入口：
agentic-swe-mcp --default-workspace D:\your_project
```

暴露的核心工具与资源：
- `swe_get_handoff_context`：一键拉取最近一次运行的 DAG 进度、当前失败/保留节点的契约、报错摘要、`retained_worktree` 现场路径及 Wiki/RAG 切片。
- `swe_query_knowledge`：查询项目/全局 Wiki、检索历史踩坑 RAG 及生成 AST Repo Map。
- `swe_run_verification_gate` 默认只诊断，可用 `scoped_test_files` 指定测试子集。需回写时请先提交修复，并传入 `run_id`、`node_id` 和 `mark_verified=true`。正式验收会对干净的 Git 提交执行全量回归，检查节点声明的每个测试文件都有实际执行的用例。请核对返回值 `state_updated`。
- `swe_control_pipeline` 支持查询状态、启动、重试和实时干预。建议显式传入 `workspace_root` 和 `run_id`，目标不匹配时会拒绝操作。看板拒绝请求或响应超时时，请先查询 `status`，系统不会自动重复启动。
- 资源 URI：`swe://projects`、`swe://state`、`swe://wiki/index`、`swe://wiki/section`、`swe://repomap`、`swe://pitfalls`。

如果交接信息中有 `retained_worktree`，请在看板点“手动或外援修复”，在显示的工作区内修复，再点“修复完成，验证并继续”。也可以通过已连接看板的 `swe_control_pipeline(action="retry_node", retry_mode="verify", ...)` 继续。系统会合入工作分支并重新跑全量回归。主目录的测试结果不能替代保留工作区的验收。

如果合并后回归因环境故障中断，系统会保留工作分支。只有确认主目录的当前提交及其两个父提交与本次合并一致，且暂存区和已跟踪文件均未改变时，才会撤销未验收的合并。遇到其他提交或本地改动时，系统会暂停，请先核对主目录和上次已验证的检查点。

### 2. 作为 MCP Client（接入外部文档、RAG 与团队 Wiki）

复制 `mcp_servers.example.yaml` 为 `mcp_servers.yaml`（或设置 `AGENT_MCP_YAML`），即可为指定角色按白名单挂载外部 `stdio` / `http` MCP 服务：
- **受控工具调用**：外部工具自动映射为 `mcp__<server>__<tool>`（固定排序以保护 3 层 Prompt 缓存，子进程默认隔离宿主 LLM API Key，输出统一脱敏截断）。
- **`ContextRefs` 原文切片**：Architect 可在 `context_refs.mcp_resources` 中声明 `"<server_alias>::<resource_uri>"`，由 `ContextPacker` 拉取外部原文切片注入下游上下文。

## SWE-bench 基准模式

```powershell
# 生成预测（默认 SWE-bench Verified，每题预算 $1）
python -m agentic_swe.eval.swebench run --out runs\swebench --limit 10 --model <models.yaml 别名>
# 只跑指定实例
python -m agentic_swe.eval.swebench run --out runs\swebench --ids django__django-11099
# 汇总本地指标，可附带官方评测结果
python -m agentic_swe.eval.swebench report --out runs\swebench --results <sb-cli 报告.json>
```

- 仓库检出到 `base_commit` 后重建为单提交、无 remote 的新仓库，不加载数据集里的隐藏测试字段。
- 计划自动批准，测试修订和未声明依赖自动拒绝，单题硬预算默认 \$1。默认关闭 Critic，门禁运行新增、修改以及节点明确要求的测试。
- 输出官方格式的 `predictions.jsonl`（只含产品代码 diff）和 `metrics.jsonl`。`--model` 可让所有角色使用同一个模型。同一输出目录支持按相同配置断点续跑。更换实验标签、预算或模型路由，或旧目录缺少配置指纹时，请指定新的 `--out` 目录。旧结果会保留。
- 评分交给 SWE-bench 官方 `sb-cli` 云评测，或在 Linux 上运行官方 harness。

## 开发

本地黄金任务评测 `EvalHarness` 为每次尝试创建独立仓库和事件目录。隐藏测试在单独的临时目录中收集，使用独立的 pytest 配置。请按 `test_*.py` 或 `*_test.py` 命名，每份测试文件都必须有实际执行的用例。重复使用相同输出目录时，根目录的 `eval_report.json`、`eval_report.md` 展示最近一次结果，历史运行保留在 `workspaces/`。

如果通过 `IntegrationGateConfig.test_command` 自定义运行命令，节点有必测文件时需要生成带用例文件路径的 JUnit 报告。例如 `python -m pytest -q --rootdir=. -o junit_family=xunit1 --junitxml="{junit_path}"`。系统会填写报告路径，命令还可用 `{required_tests}` 传递逐个加引号的必测文件参数。

```powershell
pytest            # 运行测试
ruff check .      # 代码规范
mypy              # 类型检查（配置见 pyproject.toml）
```

## 版本演进

| 阶段 | 内容 |
| --- | --- |
| v0.1 | 单 Agent 闭环与安全底座：配置、模型路由、成本账本、工具层、安全单测 |
| v0.2 | 最小多 Agent 串行流水线：Architect → Coder ↔ Tester、ContextRefs、Git 检查点、审计门禁、熔断 |
| v0.3 | 看板与热干预、tree-sitter Repo Map、Wiki / Librarian、Critic 只读审查、worktree 并行 DAG |
| v1.0 | DockerExecutor、向量 RAG、Eval Harness、GCE/GCS 上云 |
| 1.1a | 依据真实运行逐批修复：锁定测试只允许追加、格式确定性修复、结构化失败反馈、统一的保留现场规则、会员 CLI 时间预算、依赖审批、pyright 门禁、终审去重与模型额度暂停、计划阶段校验验收条件、通用仓库布局与 SWE-bench 模式、反妥协辩论治理与 L0–L3 按难度选拓扑 |

每一批修复的起因、提交与细节见 [CHANGELOG.md](CHANGELOG.md)。

## 已知限制

- 自动格式修复只覆盖 I001、W291、W292、W293、W391 和可以安全换行的长断言，且只作用于节点自己的测试文件。
- 依赖自动安装目前只支持 Python（pip），需要联网，npm、cargo 等工具链尚未支持。
- 门禁中的测试完整性检查是防线之一，不能当作任意 Python 代码的安全沙箱。
