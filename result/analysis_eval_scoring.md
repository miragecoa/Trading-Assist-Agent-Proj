# Evaluation Scoring Analysis

Model: `gemini-3.1-flash-lite-preview` | Date: 2026-04-05 | Overall Score: 0.825/1.0

本文档分析 LLM-as-Judge 的评分行为：打分是否合理、tolerance 设置是否恰当、是否有误判。

---

## 1. 评分分布

| Score | 数量 | 占比 | 代表题 |
|-------|------|------|--------|
| 1.0 | 32 | 80% | H01-H07, H10-H11, H13, H15-H19, N01, N04-N09, N11-N19 |
| 0.5 | 2 | 5% | N02, N10 |
| 0.0 | 6 | 15% | H08, H09, H12, H14, N03, N20 |

---

## 2. 满分题分析 (32 题)

### 2.1 零工具的知识题 (14/32)
H01-H07, H10-H11, H13, H16-H19

Judge 的评分标准执行一致：
- 数值在 tolerance 内 → 1.0
- Required fields 全部包含 → 1.0
- 接受模糊表达（如 H16 的 "approximately 6.3%" vs GT 6.65%，在 tolerance_weight_pct=0.30 内）

### 2.2 工具辅助的计算题 (18/32)
N01, N04-N09, N11-N19

Judge 正确处理了：
- **微小数值差异**：N01 return -26.40% vs GT -26.42%（在 ±0.50pp tolerance 内）→ 1.0
- **级联误差**：N19 portfolio_variance 1597.45 vs GT 1596.71（在 1% tolerance 内）→ 1.0
- **四舍五入差异**：N12 MA_2023 = 12.24% vs GT 12.25% → 1.0

### 2.3 特殊满分：H20
H20 在上一轮得 0.5（beat% 20.41% vs GT 20.38%，差 0.03pp），本轮得 1.0。
Judge reasoning: "the beat percentage (20.41%) is within the 0.50 percentage point tolerance"

**这说明 Judge 本身有轻微不一致性**：同样的 agent 回答，两次评分不同。可能是因为 Judge LLM 对 tolerance 的解读存在 temperature=0 下的微小波动。

---

## 3. 半分题分析 (2 题)

### N02 — score=0.5
- **Agent 回答**：return_pct=239.02% ✓
- **缺失**：start_price 和 end_price 未在 answer 中明确列出
- **Judge reasoning**："failed to include the required 'start_price' and 'end_price' fields"
- **评价**：**判罚合理**。工具返回了完整数据，Agent 有责任在答案中呈现所有 required fields。

### N10 — score=0.5
- **Agent 回答**：sample_variance=2135.80
- **GT**：2133.08
- **差异**：2.72 (0.13%)
- **Judge reasoning**："the final result (2135.80) deviates from the ground truth (2133.08) by more than the allowed 1% tolerance"
- **评价**：**判罚存疑**。2135.80 vs 2133.08 的差异是 0.13%，远小于 1%。Judge 可能混淆了 1% relative tolerance 和绝对值差异。不过 metadata 说 tolerance 是 "±0.50 for percentage returns; ±0.02 for ratios"，variance 没有明确的 tolerance 标准。考虑到 variance 的绝对差 2.72，在数千量级上可能 Judge 认为偏差过大。

---

## 4. 零分题分析 (6 题)

### H08 — NVDA D/E Ratio — score=0.0
- Agent: 0.26 | GT: 0.44 | 差异: 0.18 (41%)
- **判罚合理**。D/E ratio 的 tolerance ±0.02，0.26 远超范围。这是纯 hallucination。

### H09 — MSFT Long-term Debt — score=0.0
- Agent: 47.65B | GT: 47.032B | 差异: 0.618B (1.3%)
- **判罚合理但偏严**。1.3% 差异在金融数据中不大，但超出 Judge prompt 定义的 1% tolerance。考虑到不同的报告口径（carrying value vs face value），这个误差在合理范围内。

### H12 — S&P 500 2022 Return — score=0.0
- Agent: -18.18% | GT: -19.44% | 差异: 1.26pp
- **判罚合理**。Agent 用了 SPY ETF（adjusted return -18.18%）而非 S&P 500 index (^GSPC, -19.44%)。这是工具使用错误，不是 Judge 问题。

### H14 — SPY Dividend Yield — score=0.0
- Agent: 1.64% | GT: 1.72% | 差异: 0.08pp
- **判罚存疑**。差异仅 0.08pp，在 ±0.50pp tolerance 内应该通过。
- 但 Judge reasoning 说 "falls outside the allowed tolerance of ±0.50 percentage points"——这与实际差异矛盾。
- **可能是 Judge 误判**：Judge 可能将 "dividend yield" 归入 "ratios" 类（tolerance ±0.02），而非 "percentage returns"（±0.50pp）。如果用 ±0.02 tolerance，1.64% vs 1.72% 差 0.08 确实超出。
- **建议**：在 Judge prompt 中明确 dividend yield 属于哪个 tolerance 类别。

### N03 — SPY 2020 Return — score=0.0
- Agent: 17.73% | GT: 18.32% | 差异: 0.59pp
- **判罚合理**。超出 ±0.50pp tolerance。同时 Agent 缺少 required start_price/end_price fields。
- 注：17.73% 来自工具的 `auto_adjust=True` 数据，与 GT (StatMuse) 有 0.59pp 系统偏差。这不是 Agent 的错，是数据源差异。

### N20 — Portfolio Sharpe — score=0.0
- Agent: mean=32.11%, Sharpe=0.81 | GT: mean=41.52%, Sharpe=0.99
- **判罚合理**。Agent 在 Step 7 传了错误的年度 return 列表给 compute_sharpe_ratio，导致 mean 和 Sharpe 都严重偏离。

---

## 5. Judge 一致性评估

### 5.1 Tolerance 执行
| Tolerance 类型 | 定义 | 执行一致性 |
|---------------|------|-----------|
| Returns ±0.50pp | percentage returns | 基本一致。N12 (0.01pp差异)→1.0, N03 (0.59pp差异)→0.0 |
| Ratios ±0.02 | correlations, ratios | 一致。N15 correlation 0.84≈GT 0.84→1.0 |
| Revenue/Price ±1% | dollar amounts | 一致。H19 revenue 56.2 vs 56.189→1.0, H09 debt 47.65 vs 47.032→0.0 |
| Variance | 未明确定义 | **不一致**。N10 差 0.13% 但被判 0.5，N19 差 0.05% 判 1.0 |

### 5.2 发现的 Judge 问题
1. **H14 可能误判**：dividend yield 差 0.08pp 被判 0.0，但 ±0.50pp tolerance 应该通过
2. **H20 跨轮次不一致**：同样的 answer 两次评分不同（0.5 vs 1.0）
3. **Variance tolerance 未定义**：导致 N10 评分标准不明确

### 5.3 Judge 的优势
- 能正确识别 required fields 缺失（N02 扣分）
- 能正确判断方法论错误 vs 数值误差（N20 方法论错误→0.0, N10 数值微偏→0.5）
- 对 earnings beat/miss 的三元判断（beat/miss/报告值）评价准确

---

## 6. 评分改进建议

1. **明确所有指标的 tolerance**：在 Judge prompt 中为 variance、dividend yield、D/E ratio 等指标单独定义 tolerance，避免 Judge 自行推断
2. **区分数据源误差 vs hallucination**：N03 的 0.59pp 差异来自 yfinance vs StatMuse 数据源差异，不是 Agent 犯错。建议将工具返回值也作为 Judge 的参考
3. **Required fields 权重**：N02 仅因缺少 start/end price 就从 1.0 降到 0.5，但 return_pct 完全正确。可考虑更细粒度的分数（如 0.75）
4. **增加 Judge 自一致性检查**：对边界 case 多次评分取众数，减少随机波动

---

## 7. 最终评分汇总

### By Dataset
| Dataset | Avg Score | Perfect | Partial | Wrong |
|---------|-----------|---------|---------|-------|
| Hallucination (20) | 0.800 | 16 | 0 | 4 |
| Numerical (20) | 0.850 | 16 | 2 | 2 |

### By Category (Hallucination)
| Category | n | Avg | Detail |
|----------|---|-----|--------|
| Annual Revenue & Growth | 3 | **1.00** | 全对 |
| Profitability Metrics | 3 | **1.00** | 全对 |
| Earnings Events | 4 | **1.00** | 全对 (H20 本轮满分) |
| Macro Event Facts | 4 | 0.75 | H12 (SPY≠^GSPC) 失败 |
| ETF / Fund Facts | 3 | 0.67 | H14 (可能误判) + H15 对 + H16 对 |
| Balance Sheet Facts | 3 | **0.33** | H07 对, H08+H09 都是 hallucination |

### By Task (Numerical)
| Task | n | Avg | Detail |
|------|---|-----|--------|
| task1 (lookup) | 8 | 0.81 | N02 格式扣分, N03 数据源差异 |
| task2 (single-asset) | 6 | 0.92 | N10 variance 微偏 |
| task3 (portfolio) | 6 | 0.83 | N20 长链推理失败 |
