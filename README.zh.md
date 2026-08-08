# agentic-function

用 `@agentic_function` 把 LLM 能力写成普通 Python 函数：在 docstring 中描述任务，用 schema 约束输出；框架负责 prompt 渲染、校验、重试、缓存、追踪与多后端调用。

**语言：** [English](README.md) · [中文](README.zh.md)

- 许可证：[MIT](LICENSE)
- Python：3.10+
- 版本：**0.0.1** [PyPI](https://pypi.org/project/agentic-function/)

---

## 安装

```bash
pip install agentic-function
```

可选依赖（厂商 SDK）：

```bash
pip install "agentic-function[openai]"
pip install "agentic-function[anthropic]"
pip install "agentic-function[openai,anthropic]"
```

从源码开发：

```bash
pip install -e ".[dev,openai,anthropic]"
```

---

## 快速开始

```python
from agentic_function import agentic_function, AgenticResult, set_default_backend
from agentic_function.backends.mock_backend import MockBackend
from agentic_function.testing import mock_llm

set_default_backend(MockBackend())
mock_llm({"category": "positive", "confidence": 0.94, "reasoning": "..."})

@agentic_function(
    output_schema={
        "category": str,
        "confidence": float,
        "reasoning": str,
    },
)
def classify_sentiment(text: str) -> AgenticResult:
    """对 ``text`` 做情感分类。

    - ``category``: "positive" | "negative" | "neutral"
    - ``confidence``: [0.0, 1.0]
    - ``reasoning``: 简短说明
    """

result = classify_sentiment("Amazing launch today!")
print(result.category, result.confidence, result.reasoning)
print(result.metrics.latency_ms, result.metrics.usage.prompt_tokens)
```

示例脚本（`examples/`）：

```bash
python examples/01_sentiment_classification.py
python examples/02_information_extraction.py
python examples/03_summarization.py
python examples/04_intent_routing.py
python examples/05_composition.py
python examples/06_real_minimax.py   # 需要 API key
```

`01`–`05` 使用 `MockBackend`，无需密钥。

---

## 功能概览

| 能力 | 说明 |
| ---- | ---- |
| 装饰器 API | `@agentic_function`，调用方式与普通函数相同 |
| 输出 Schema | 支持 `dict` / pydantic `BaseModel` / `Literal[...]` |
| 函数组合 | 普通 Python 调用即可串联 |
| 工具导出 | `as_openai_tool` / `as_anthropic_tool`、`FunctionRegistry` |
| 后端 | Mock、OpenAI、Anthropic、MiniMax，以及自定义 `register_backend` |
| 校验与重试 | pydantic 校验；解析 / 校验失败可按策略重试 |
| 缓存 | `InMemoryCache` / `DiskCache` / `NullCache` |
| 指标与成本 | 每次调用返回 `CallMetrics`（延迟、token、成本估算等） |
| 追踪与预算 | `trace`、`BudgetTracker`、`Aggregator`（含 Prometheus 文本） |
| 诊断 | `diagnose` / `explain_failure` / `snapshot`，`debug=` / `AGENTIC_DEBUG` |
| 测试辅助 | `mock_llm`、`mock_llm_table`、`freeze_time`、`capture_metrics` |
| 异步 | `.acall()` 为主路径；同步 `__call__` 可用 |
| 错误类型 | `ValidationError`、`RetryExhaustedError`、`BudgetExceededError` 等 |

---

## 核心用法

### Schema 与结构化输出

`output_schema` 可用 `dict`、`BaseModel` 或返回注解中的 `Literal[...]`。框架会将 JSON schema 注入 prompt（或走厂商 tool / json_schema 模式），做常见类型强制转换，并用 pydantic 校验；失败时按重试策略再次请求。调用方拿到的是字段属性，而不是未解析的原始字符串。

```python
@agentic_function(output_schema={"label": str, "score": float})
def classify(text: str) -> AgenticResult:
    """对 ``text`` 做情感分类。"""
```

### 组合

```python
topic = extract_topic(article)
summary = make_summary(article, topic.topic, topic.tone)
```

完整示例见 [`examples/05_composition.py`](examples/05_composition.py)。

### 导出为工具

可将函数导出为 OpenAI / Anthropic 工具 JSON，供外部 Agent 或自建 tool loop 调用：

```python
from agentic_function import as_openai_tool, as_anthropic_tool, register, get_function

openai_tool = as_openai_tool(make_summary)
anthropic_tool = as_anthropic_tool(make_summary)

register(make_summary)
fn = get_function(make_summary.qualified_name)
```

### 后端切换

内置 `MockBackend`、`OpenAIBackend`、`AnthropicBackend`，以及面向 MiniMax-CN 的 `minimax` 预设。自定义后端通过 `register_backend(...)` 注册。

```python
@agentic_function(backend="mock", output_schema={"label": str})
@agentic_function(backend="openai", model="gpt-4o-mini", output_schema={"label": str})
@agentic_function(backend="anthropic", model="claude-sonnet-4-20250514", output_schema={"label": str})
@agentic_function(backend="minimax", model="MiniMax-M3", output_schema={"label": str})
```

#### OpenAI 兼容服务（Ollama、vLLM、LocalAI 等）

通过 `base_url` 将 `OpenAIBackend` 指向任意兼容 Chat Completions 的端点。服务端若已提供 OpenAI 协议，无需单独的 Ollama 适配器：

```python
from agentic_function import OpenAIBackend, register_backend, set_default_backend

ollama = OpenAIBackend(
    api_key="ollama",                      # 客户端必填；本地服务常常忽略其值
    base_url="http://localhost:11434/v1",  # 或使用 OPENAI_BASE_URL
    default_model="llama3.2",
)
register_backend("ollama", ollama)
set_default_backend(ollama)

# 也可直接用内置 "openai" 后端 + 环境变量：
#   export OPENAI_API_KEY=ollama
#   export OPENAI_BASE_URL=http://localhost:11434/v1
```

```python
@agentic_function(backend="ollama", model="llama3.2", output_schema={"label": str})
def classify(text: str):
    """对 ``text`` 做情感分类，label 为 positive|negative|neutral。"""
```

### Prompt 相关参数

| 参数 | 用途 |
| ---- | ---- |
| docstring | 任务描述（系统提示主体） |
| `few_shots` | `[(input, output), …]` 示例轮次 |
| `prompt_template` / `system_template` | 自定义 `{placeholder}` 模板 |
| `include_schema_in_prompt` | 是否注入 schema |
| `description` | 工具导出说明（默认取 docstring 首行） |
| `render_prompt(fn, args, kwargs)` | 调用前查看将发送的消息列表 |

### 异步

```python
out = await classify.acall("terrible")
```

支持自由函数、实例方法与类方法（描述符协议）。

---

## 指标、追踪与成本

每次调用结果包含 `CallMetrics`：

```python
result.metrics.latency_ms
result.metrics.usage.prompt_tokens
result.metrics.usage.completion_tokens
result.metrics.usage.total_tokens
result.metrics.cost_usd
result.metrics.cache_hit
result.metrics.attempts
result.metrics.retries
result.metrics.recovered
result.metrics.attempt_errors
result.metrics.timings
result.metrics.total_cost_usd
```

追踪、预算与聚合示例：

```python
from agentic_function import (
    trace,
    Budget, BudgetTracker, install_budget_tracker,
    Aggregator, install_default_aggregator,
)

with trace("nightly_eval") as ctx:
    out = classify(sample.text)
    ctx.span.set_attribute("sample.id", sample.id)

install_budget_tracker(BudgetTracker(budgets=[
    Budget(metric="cost_usd", limit=5.0),
]))

agg = install_default_aggregator(Aggregator())
print(agg.summary())
print(agg.to_prometheus())
```

诊断：

```python
from agentic_function import diagnose, explain_failure, snapshot

print(diagnose(result).to_dict())
print(explain_failure(exc))
print(snapshot(result))
```

缓存键覆盖 `(model, schema, few_shots, prompt_hash)`。重试可用 `RetryPolicy(max_retries=..., base_delay=..., max_delay=...)` 限制次数与退避。

`examples/06_real_minimax.py` 用于真实后端联调（需配置 API key）。

---

## 错误与重试

调用成功时返回符合 `output_schema` 的结果。瞬时失败按 `RetryPolicy` 重试；全部尝试失败则抛出异常。

```
调用 → prompt → 查缓存
                   │ miss
                   ▼
                后端请求
                   │
          ┌────────┴────────┐
          │ 成功            │ BackendError / ParseError / ValidationError
          ▼                 ▼
     强制转换 + 校验     退避重试
          │                 │
          │ 通过            │ 重试用尽
          ▼                 ▼
       返回结果         RetryExhaustedError
```

| 异常 | 含义 | 是否重试 |
| ---- | ---- | -------- |
| `BackendError` | 厂商或传输层失败 | 是 |
| `ParseError` | 响应不是可用 JSON | 是 |
| `ValidationError` | JSON 不符合 schema | 是 |
| `RetryExhaustedError` | 全部尝试失败 | 否（终止） |
| `BudgetExceededError` | 超出配置预算 | 否 |
| `TimeoutError` | 请求超时 | 按重试策略 |

厂商 SDK 若提供 HTTP 状态，会写入 `BackendError.status_code`（例如 `429`）。`error_category_of(exc)` 在状态为 `429` 时返回 `"rate_limit"`，其它 `BackendError` 返回 `"backend"`。

库内异常均继承 `AgenticFunctionError`。重试用尽时，`RetryExhaustedError` 提供 `last_exception`、`metrics`、`attempt_errors`：

```python
from agentic_function import BackendError, RetryExhaustedError, error_category_of

try:
    result = classify(text)
except RetryExhaustedError as exc:
    cause = exc.last_exception
    status = getattr(cause, "status_code", None)
    if error_category_of(exc) == "rate_limit" or status == 429:
        # 由调用方决定退避 / 排队等策略
        ...
    raise
```

通过 `max_retries` 或 `retry_policy=RetryPolicy(...)` 控制重试。业务方可捕获失败并自行降级；库本身不会在失败时填入默认 schema 字段。
---

## 凭证配置

通过环境变量设置厂商密钥（如 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`MINIMAX_CN_API_KEY`），或在构造后端时传入。勿将密钥写入源码，也不要通过 `configure()` 传递密钥。

---

## 测试

```python
from agentic_function.testing import mock_llm, mock_llm_table, freeze_time, capture_metrics

mock_llm({"label": "positive", "score": 0.95})
assert classify("amazing").label == "positive"

mock_llm_table([
    {"label": "positive", "score": 0.9},
    {"label": "negative", "score": 0.8},
])

with freeze_time():
    classify("text")

with capture_metrics() as bag:
    classify("a")
    classify("b")
assert len(bag) == 2
```

也可使用 `MockBackend`，或 patch `openai` / `anthropic` 客户端验证请求参数（见 `tests/test_anthropic_backend.py`）。

```bash
pytest tests/ -m "not live_llm"          # 离线
pytest tests/ -m live_llm -v             # 真实 MiniMax（需 API key）
pytest --cov=agentic_function
```

Live 测试可通过 `AGENTIC_LIVE_LLM_PACE`、`AGENTIC_LIVE_CALL_GAP`（秒）控制请求间隔。

分层隔离方式：

| 关注点 | 测试方式 |
| ------ | -------- |
| Schema | 直接测 pydantic 模型 |
| Prompt | `render_prompt(fn, args, kwargs)` |
| 后端请求 | Patch 厂商 SDK |
| 后端响应 | 传入合成 `LLMResponse` |
| 重试 | 合成可重试异常 |
| 缓存 | 替换 cache 实现 |
| 工具导出 | 断言 tool JSON 结构 |
| 指标 | `capture_metrics` / aggregator |

---

## 装饰器参数

| 参数 | 默认 | 含义 |
| ---- | ---- | ---- |
| `model` | 全局默认 | 传给后端的模型名 |
| `output_schema` | 从返回注解推断 | `dict` / `BaseModel` / `Literal[...]` |
| `backend` | `set_default_backend(...)` | 实例或已注册名称 |
| `temperature`, `top_p`, `max_tokens`, `stop` | 全局配置 | 采样参数 |
| `max_retries` | 全局配置 | 解析 / 校验失败重试次数 |
| `retry_policy` | `RetryPolicy(...)` | 退避与可重试异常 |
| `cache` | 全局默认 | 单次调用缓存覆盖 |
| `timeout` | 全局配置 | 请求超时（秒） |
| `include_schema_in_prompt` | `True` | 是否注入 JSON schema |
| `few_shots` | `[]` | 示例对 |
| `prompt_template` / `system_template` | `None` | 自定义模板 |
| `description` | docstring 首行 | 工具导出说明 |
| `debug` | `False` / `AGENTIC_DEBUG` | 附加请求/响应快照 |
| `executor` | 全局默认 | 自定义 `Executor` |

环境变量：`AGENTIC_FUNCTION_MODEL`、`AGENTIC_FUNCTION_BACKEND`、`AGENTIC_FUNCTION_CACHE`、`AGENTIC_FUNCTION_CACHE_DIR`，以及 `OPENAI_API_KEY`、`ANTHROPIC_API_KEY`、`MINIMAX_CN_API_KEY` 等。

---

## 公开 API

```python
from agentic_function import (
    agentic_function, AgenticFunction, AgenticResult, DynamicResult,
    SchemaSpec, resolve_schema, render_prompt,
    LLMBackend, LLMResponse, StreamChunk,
    MockBackend, OpenAIBackend,
    register_backend, get_backend, get_default_backend, set_default_backend,
    known_backends,
    Executor, GlobalConfig, configure, global_config,
    TraceContext, TraceSpan, TraceRecorder, trace, get_current_trace,
    CallMetrics, TokenUsage, PhaseTimings,
    RetryPolicy, default_retry_policy,
    CacheBackend, InMemoryCache, DiskCache, NullCache,
    get_default_executor, set_default_executor,
    Budget, BudgetTracker, BudgetExceededError,
    install_budget_tracker, get_default_budget_tracker,
    Aggregator, FunctionStats,
    install_default_aggregator, get_default_aggregator,
    Diagnostic, diagnose, diagnose_metrics, explain_failure, snapshot,
    FunctionRegistry, get_global_registry, register, get_function,
    as_openai_tool, as_anthropic_tool,
    testing,
    AgenticFunctionError, BackendError, CacheError, CompositionError,
    ConfigError, ParseError, RegistrationError, RetryExhaustedError,
    SchemaError, TimeoutError_ as TimeoutError, ValidationError,
    error_category_of,
)
```

`AnthropicBackend` 与 MiniMax 位于 `agentic_function.backends`，注册名为 `"anthropic"` / `"minimax"`。

---

## 架构

```
@agentic_function(...)
        │
        ▼
  AgenticFunction  (描述符 / call / await)
        │ ExecutionRequest
        ▼
     Executor
   trace → cache → retry → schema → backend
        │
        ├── BudgetTracker
        ├── Aggregator
        └── as_*_tool / Registry
```

---

## 项目结构

```
agentic-function/
├── agentic_function/
│   ├── core/
│   ├── backends/
│   ├── runtime/
│   ├── composition/
│   ├── validation/
│   ├── utils/
│   └── testing.py
├── tests/
└── examples/
```

---

## 路线图

当前版本：**0.0.1**。

**已具备**

- [x] 装饰器 API + pydantic / dict / `Literal` schema
- [x] 可插拔后端（Mock、OpenAI、Anthropic、MiniMax）
- [x] 通过 `OpenAIBackend(base_url=...)` 对接 OpenAI 兼容端点（Ollama、vLLM 等）
- [x] 函数组合与工具导出（`as_openai_tool` / `as_anthropic_tool`）
- [x] 缓存、成本估算、`mock_llm` 测试辅助
- [x] 异步、追踪、预算 / 聚合 / 诊断
- [x] `BackendError.status_code`（含限流分类）

**接下来**

- [ ] 流式输出作为稳定公开 API
- [ ] 更完整的 CI 与类型分发打磨
- [ ] 1.0 — 更长期的 API 稳定性承诺

---

## 贡献

见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可证

[MIT](LICENSE)
