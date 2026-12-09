# MechGraph

MechGraph 从观测轨迹中发现常微分方程（ODE）与偏微分方程（PDE）。方法将机制表达式表示为图，结合双层参数化记忆、结构化重组、正交投影候选粗筛、双池 NSGA-II 排班、多起点变量投影拟合和验证反馈在线精简。可选 LLM 外循环补充机制与唤醒休眠算子；科学语义解码是单向只读通道，其输出不参与搜索或终选。

这是方法源码的独立整理版。数值搜索基于最终方法实现；通用 Python 接口、配置开关、凭据读取和运行目录管理进行了封装。初始机制图由匿名变量和统一语法规则在运行时构建，不携带任何预生成的逐题图、逐题先验、实验结果或数据集。历史实验的逐题配置与归档需要单独管理。

## 安装

Python 3.10 或更高版本。在仓库根目录执行：

```bash
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell 使用 .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -B examples/minimal_demo.py
```

示例在内存中生成两条初值不同的 Fisher–KPP 行波轨迹，不下载或保存数据、不调用 API。它运行一轮小预算搜索，经过候选筛选、拟合、前沿更新、在线删项与终选；用于验证流程，输出不构成方法精度声明。首次运行需要进行通用语法构图与符号去重，耗时可能高于数值拟合本身。

核心依赖为 NumPy、SciPy、SymPy、NetworkX；Requests 用于可选的 OpenAI-compatible HTTP 客户端。

## 最小调用

```python
import numpy as np
from mechgraph import MechGraphSearcher, SearchConfig, Trajectory

t = np.linspace(0, 2, 40)

def observe(initial):
    # 本例生成标量 logistic ODE 轨迹；真实使用时替换为观测数组。
    u = initial * np.exp(t) / (1 + initial * (np.exp(t) - 1))
    return Trajectory(t=t, fields={"u0": u})

config = SearchConfig(use_llm=False)  # 默认：10 轮，seed=4204
result = MechGraphSearcher(config).fit(observe(0.2), observe(0.4))

print(result.equations)    # 已代入参数的 RHS，保留所有终选项
print(result.models)       # 原始机制表达式、系数、内参数与评分
print(result.diagnostics)  # 拟合次数、耗时、API 次数等
```

`SearchConfig(use_llm=False)` 同时关闭 LLM 初始化、机制扩展和语义解码，环境中即使存在 Key 也不会发送请求。默认预算为每字段每轮 50 个无内参拟合、100 个含内参拟合、独立 40 次在线删项拟合；工作前沿上限为 10。最终对前沿 Top-5 进行高预算 Train 精修，并按冻结参数的 Val 分数终选。`rounds`、各类拟合预算等可通过 `SearchConfig` 显式调整。

## 观测数组与 Train / Val

- 状态变量依次命名为 `u0, u1, ...`。ODE 的数组形状为 `(nt,)`。
- PDE 的空间坐标依次为 `x, y, z`，单个分量形状为 `(nx, ..., nt)`，时间轴在最后。当前执行支持零至三个空间维度与多个状态分量。
- 各轴至少 6 个样本；空间网格须均匀且严格递增，时间须严格递增，观测值须有限。
- Train 与 Val 必须使用同一空间网格、相同字段声明和可区分的初值。训练轨迹拟合参数，验证轨迹全程选模；`fit` 不接收测试轨迹或真实方程。
- `noise_sigma="auto"` 使用原方法的噪声估计和平滑；已知无噪声观测可显式设置 `noise_sigma=0.0`。

```python
train = Trajectory(t=t_train, fields={"u0": u_train}, coordinates={"x": x})
val = Trajectory(t=t_val, fields={"u0": u_val}, coordinates={"x": x})
result = MechGraphSearcher(SearchConfig(use_llm=False)).fit(train, val)
```

也可以用 `Trajectory.from_npz(path)` 读取用户自己的观测文件。文件只允许包含 `t`、匿名状态字段和坐标数组，不接受对象数组或额外参考信息。

## 可选 LLM 外循环

客户端使用通用 `/chat/completions` 接口。Key 只从 `MECHGRAPH_API_KEY`（或 `OPENAI_API_KEY`）读取，不读取仓库中的凭据文件；地址和模型可通过环境变量或 `SearchConfig` 提供。

```powershell
$env:MECHGRAPH_API_KEY = "<your-api-key>"
$env:MECHGRAPH_BASE_URL = "<your-provider-base-url-ending-in-/v1>"
$env:MECHGRAPH_MODEL = "deepseek-flash-1017"
```

```python
config = SearchConfig(use_llm=True, temperature=0.6, decode_roles=True)
result = MechGraphSearcher(config).fit(
    train, val,
    domain_background="Domain background: population dynamics. State variables are anonymous."
)
```

有领域背景时，调用一次初始化扩展；每轮调用机制扩展。前沿主要骨架变化时调用语义解码，终选后再做一次只读解码。`decode_roles=False` 可单独关闭解码。领域背景由调用者提供，仅在启用 LLM 时有作用，应保持领域层级，避免包含目标方程。

客户端默认请求 JSON 输出，`json_mode=False` 可用于不支持该参数的兼容服务。请求不附带供应商专用的 thinking 参数，不自动重试；初始化请求失败会显式报错，轮内扩展不可用时记录状态并继续确定性内循环。提示长度使用原方法中的保守 UTF-8 字节回退上界，不打包供应商 tokenizer；实际 Token 费用只读取供应商返回的 `usage`。

## 运行文件与可重复性

默认情况下，中间数据、图、特征缓存和日志只写入系统临时目录，返回结果后自动清理。需要保留一次运行时，可显式指定一个空目录：

```python
result = MechGraphSearcher(config).fit(train, val, output_dir="outputs/my_run")
```

非空目录会被拒绝，避免复用另一组观测的终选结果。`outputs/`、数组文件、运行缓存和环境文件已列入 `.gitignore`，请只提交源码。

数值默认 `seed=4204`，搜索不使用数值早停；内参数多起点、热启动和支持集去重均保留。为减少不同 BLAS 环境的差异，可在启动 Python 前将 `OMP_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`MKL_NUM_THREADS` 和 `NUMEXPR_NUM_THREADS` 设为 `1`。启用 LLM 的实验仍受服务端非确定性影响。

数值模块共享作用域配置，因此同一 Python 进程内的 `fit` 会串行执行；需要并行时使用独立进程。不同数值库版本、动态生成的初始图及模型返回内容可能影响结果，源码整理版不承诺重现未随仓库发布的历史逐题产物。

## 源码结构

```text
mechgraph/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── mechgraph/
│   ├── __init__.py             # MechGraphSearcher / SearchConfig / Trajectory
│   ├── config.py               # 默认预算与 LLM 开关
│   ├── data.py                 # 通用观测数组入口
│   ├── core.py                 # 观测数值执行与复杂度
│   ├── grammar.py              # 机制 AST 和语法校验
│   ├── operators.py            # 通用函数规范与构图预算
│   ├── builder.py              # Active / Dormant 统一规则构图
│   ├── constructors.py         # 按空间维度生成通用机制
│   ├── graph.py                # 动态机制注册与门控
│   ├── graph_normalization.py
│   ├── profile_rules.py
│   ├── multivariable_rules.py
│   ├── deduplicate.py          # 带定义域守卫的符号去重
│   ├── numerics.py             # 数值后端调度
│   ├── smoothing.py            # 噪声估计与样条
│   ├── chain_numerics.py       # 编译链式求导与弱投影
│   ├── derivative_program.py
│   ├── fused_numerics.py       # 带参考校验的可选融合后端
│   ├── memory.py              # 工作前沿 + 参数化全历史
│   ├── hypothesis.py
│   ├── recombine.py           # 结构重组与正交投影粗筛
│   ├── probes.py
│   ├── proposal_selection.py  # 无内参 / 含内参双池 NSGA-II
│   ├── fitting.py             # 多起点 VarPro 与 Val 评分
│   ├── frontier.py
│   ├── refinement.py          # 在线单步删项
│   ├── structural_rules.py
│   ├── feedback.py
│   ├── bootstrap.py
│   ├── final_selection.py
│   ├── search.py              # 内外循环与公开调用入口
│   ├── compression.py         # 保守提示长度检查
│   ├── runtime.py
│   └── llm/
│       ├── __init__.py
│       ├── client.py          # 环境变量凭据、通用 HTTP
│       ├── expander.py        # 通用机制扩展提示
│       └── decoder.py         # 单向科学语义解码
└── examples/
    └── minimal_demo.py
```
