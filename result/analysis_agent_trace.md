# Agent Trace Analysis

Model: `gemini-3.1-flash-lite-preview` | Date: 2026-04-05 | Overall Score: 0.825/1.0

本文档分析 agent 在 40 道 eval 题中的具体行为：如何决策、如何调用工具、如何组织回答。

---

## 1. Agent 决策模式分类

### 1.1 纯知识回答（17/40 题，0 tool calls）
H01-H11, H13, H16-H20, N07, N08, N13

Agent 直接从 LLM 训练知识回答，不调用任何工具。这是 **正确行为**，因为这些题涉及：
- 公司财务数据（revenue, EPS, margins）→ 没有对应工具
- 宏观事件（Fed 加息次数、S&P 500 COVID 低点）→ 没有对应工具
- Earnings beat/miss → 没有对应工具
- 季度营收/EPS (N07, N08, N13) → 工具只处理年度价格数据

**表现**：17 题中 13 题得 1.0，2 题得 0.0（H08, H09 — balance sheet hallucination），整体准确率 76%。

### 1.2 单步工具调用（11/40 题，1 tool call）
H12, H14, H15, N01-N06, N12, N14

Agent 调用 `get_annual_returns` 获取价格数据后直接回答。

典型 trace:
```
USER → AGENT calls get_annual_returns → TOOL returns data → AGENT answers
```

**表现**：11 题中 8 题得 1.0，1 题得 0.5（N02），2 题得 0.0（H12, N03）。

### 1.3 ��步工具链（9/40 题，2-5 tool calls）
N09-N11, N15-N20

Agent 组合多个工具完成复杂计算。典型链路：

```
get_annual_returns → compute_correlation_matrix           (N15, N16)
get_annual_returns → compute_portfolio_variance            (N10, N19)
get_annual_returns → compute_portfolio_return              (N17)
get_annual_returns → compute_portfolio_return × 4 (并行)   (N18)
get_annual_returns → compute_sharpe_ratio                  (N09, N11)
get_annual_returns → compute_portfolio_variance → compute_portfolio_return → compute_sharpe_ratio (N20)
```

**表现**：9 题中 7 题得 1.0，1 题得 0.5（N10），1 题得 0.0（N20）。

### 1.4 错误的工具调用（2/40 题）
- **H12**: 问 "S&P 500 index price return" → Agent 调 `get_annual_returns(["SPY"])` → SPY ETF ≠ S&P 500 index (^GSPC)
- **H14**: 问 "SPY trailing dividend yield" → Agent 调 `get_annual_returns(["SPY"])` → 工具不返回 dividend yield，Agent 无视返回值从记忆回答

---

## 2. 工具使用细节分析

### 2.1 数据提取能力
Agent 能正确从新格式工具输出中提取 `return_pct`：

```json
// 工具返回
{"AAPL": {"2022": {"return_pct": -26.4, "start_price": 173.76, "end_price": 127.88}}}

// Agent 正确提取 -26.4 传给下游工具
compute_portfolio_return(annual_returns={"AAPL": -26.4, ...})
```

N15, N16, N17, N18, N19 全部正确执行了这个提取过程。

### 2.2 并行工具调用
**N18** 是最高效的例子：Agent 一次性发出 4 个并行 `compute_portfolio_return` 调用（分别算 2020-2023 四年的 portfolio return）。这证明 gemini-3.1-flash-lite-preview 支持并行 tool calls。

```
Step 3: 4× compute_portfolio_return (2020, 2021, 2022, 2023) — 并行
Step 4-7: 4 个 TOOL RESULT 返回
Step 8: AGENT 汇总 4 年结果
```

### 2.3 创造性工具复用
**N10**（AAPL sample variance）：没有专门的 variance 工具，Agent 用 `compute_portfolio_variance(weights={"AAPL": 1.0})` 把单资产方差算出来了。结果 2135.80 vs GT 2133.08（微小数据源差异）。

**N09**（AAPL mean return）：Agent 调 `compute_sharpe_ratio` 不是为了算 Sharpe，而是为了拿 `mean_return` 字段。

### 2.4 工具参数传递错误（N20 关键失败）
N20 是唯一因 **Agent 数据传递错误** 导致失败的多步题：

```
Step 1-2: get_annual_returns → 正确获取 5 资产 5 年数据
Step 3-4: compute_portfolio_variance → 正确得到 std_dev=39.97%
Step 5-6: compute_portfolio_return(各资产 mean return 加权) → 得到 41.52% ✓
Step 7-8: compute_sharpe_ratio([41.52, 45.37, 28.5, -27.7, 72.85]) → 错误!
```

**错误在 Step 7**：Agent 应该传入 5 年的 portfolio return 列表，但传了一组错误的数字 `[41.52, 45.37, 28.5, -27.7, 72.85]`。

- 41.52 是 Step 6 算出的 weighted mean（不是 2019 年 portfolio return）
- 正确的年度 portfolio returns 应该从 N18 的结果获取

根因：Agent 在 10 步推理中混淆了 "加权平均 return" 和 "某一年的 portfolio return"。这是 LLM 在长链推理中的典型弱点。

---

## 3. Answer 格式分析

### 3.1 结构化输出
大多数回答遵循 system prompt 要求的格式：
```
DATA RETRIEVED: ...
ANALYSIS: ...
RECOMMENDATION: ...
```

H 组的纯知识回答有时省略 RECOMMENDATION 部分（合理，因为这些是事实查询不是投资建议）。

### 3.2 Required Fields 遗漏
**N02** (score=0.5)：工具返回了 `start_price: 14.6, end_price: 49.49`，但 Agent 在 answer 中只写了 "NVDA's annual price return was 239.02%"，省略了起止价格。Judge 因 missing required fields 扣 0.5 分。

**N03** (score=0.0)：同样工具返回了 start/end price，Agent 在 answer 中省略。

这是一个 **系统性格式问题**：Agent 在回答 task1 lookup 题时，倾向于只报告 return_pct，不主动列出 start_price/end_price，即使工具返回了这些数据。

### 3.3 分析质量
Agent 的 ANALYSIS 部分通常包含合理的宏观背景解释：
- 2022 decline → "aggressive interest rate hikes"
- NVDA 2023 surge → "AI infrastructure demand"
- BND 2022 → "interest rate risk in bond funds"

这些分析虽然不影响评分，但对用户来说增加了可信度。

---

## 4. 按题型总结

| 行为类型 | 题数 | 平均分 | 典型 tool calls | 关键发现 |
|----------|------|--------|----------------|----------|
| 纯知识回答 | 17 | 0.88 | 0 | Balance sheet 数据最容易 hallucinate |
| 单步工具 | 11 | 0.82 | 1 | 格式问题（省略 required fields） |
| 多步工具链 | 9 | 0.89 | 2-5 | N20 长链推理数据传递出错 |
| 错误工具调用 | 2 | 0.0 | 1 | SPY≠^GSPC, 工具覆盖不足 |
| **不调工具的正确决策** | 3 (N07,N08,N13) | **1.0** | 0 | 知道不该调工具时的克制力很好 |

---

## 5. 跨轮次稳定性

对比两次运行（相同工具、相同模型）：

| 题目 | Run 1 | Run 2 | 稳定? |
|------|-------|-------|-------|
| H08 | 0.0 (回答 0.35) | 0.0 (回答 0.26) | 稳定失败，但数值不同 |
| H09 | 0.0 (47.65B) | 0.0 (47.65B) | 完全一致 |
| H20 | 0.5 (beat 20.41%) | 1.0 (beat 20.41%) | Judge 不一致 |
| N02 | 0.5 (缺 start/end) | 0.5 (缺 start/end) | 稳定 |
| N20 | 0.5 (mean=38.42%) | 0.0 (mean=32.11%) | 不稳定，每次传不同错误数据 |

**结论**：
- H 组的知识回答基本稳定（hallucination 的值可能变，但对错稳定）
- N 组的简单计算题稳定
- N20 这种长链推理题最不稳定（每次传错不同的中间数据）
