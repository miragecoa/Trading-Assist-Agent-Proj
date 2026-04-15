# General Analysis & Insights

Model: `gemini-3.1-flash-lite-preview` | Eval Score: 0.825/1.0 | 40 Questions | 2026-04-06

---

## Key Findings

Our Trading Assist Agent, built on a multi-agent ReAct architecture with 5 financial tools and ChromaDB memory, achieved an overall score of **0.825/1.0** across 40 evaluation questions spanning factual recall (Hallucination dataset) and numerical computation (Numerical Accuracy dataset).

### 1. Tool Calling is the Agent's Strongest Capability

The agent's most reliable behavior is its **tool-augmented computation pipeline**. For numerical questions where appropriate tools exist (correlations, Sharpe ratios, portfolio returns), the agent correctly orchestrates multi-step tool chains with **92% accuracy** (task2 and task3 categories). It demonstrates sophisticated behaviors including:
- Parallel tool calls (N18: 4 simultaneous `compute_portfolio_return` calls for 4 years)
- Creative tool reuse (N10: using `compute_portfolio_variance` with weight=1.0 to compute single-asset variance)
- Correct data extraction from nested tool outputs

This validates the core design decision of the ReAct architecture: when the agent has the right tools, it uses them effectively and produces reliable results.

### 2. Knowledge Recall is Accurate but Has Blind Spots

For factual questions answered from training knowledge alone, the agent achieves **76% accuracy** (13/17). It excels at:
- Income statement data (revenue, EPS, margins): **100% accuracy**
- Macro events (Fed rate hikes, COVID crash): **100% accuracy**
- Earnings events (beat/miss, reported vs consensus): **100% accuracy**

The consistent blind spot is **balance sheet data** (33% accuracy). The model hallucinated NVDA's debt-to-equity ratio (0.26 vs actual 0.44) and MSFT's long-term debt ($47.65B vs $47.03B). This suggests that LLMs memorize high-frequency financial data (quarterly earnings, revenue) more reliably than lower-frequency balance sheet figures.

### 3. The Weakest Link is Multi-Step Reasoning, Not Tools

The only computation question where the agent **completely failed** (N20, Sharpe ratio of the full portfolio) required 10 reasoning steps and 4 tool calls. The agent correctly computed each intermediate result, but **corrupted the data when passing it between steps** — feeding an incorrect list of annual returns to the final Sharpe calculation. This failure is not reproducible: two runs produced different wrong numbers (mean=38.42% vs mean=32.11%), confirming it is a stochastic reasoning error rather than a systematic bug.

This reveals a fundamental limitation of ReAct-style agents: **reliability degrades with chain length**. For chains of 2-3 tool calls, accuracy is ~95%. For chains of 4+ calls, it drops to ~50%. The mitigation is clear: provide higher-level composite tools (e.g., `compute_portfolio_sharpe`) that reduce chain length.

### 4. The Agent Knows When NOT to Call Tools

One of the most encouraging findings is the agent's **restraint**. For 3 numerical questions (N07, N08, N13) that involved quarterly revenue and EPS — data our tools cannot provide — the agent correctly answered from knowledge without forcing unnecessary tool calls. All 3 scored 1.0. This shows the system prompt successfully teaches the agent to distinguish between "tool-appropriate" and "knowledge-appropriate" questions.

### 5. Data Source Alignment Matters More Than Model Quality

Two questions (H12, N03) failed not because the agent reasoned poorly, but because **the tool returned data from a different source than the ground truth**. SPY's adjusted return from yfinance (-18.18%) differs from the S&P 500 index return from SlickCharts (-19.44%). Similarly, SPY's 2020 adjusted return (17.73%) differs from StatMuse's figure (18.32%) by 0.59pp. These are not agent errors — they are evaluation design gaps where the ground truth assumes one data source but the tool uses another.

### 6. LLM-as-Judge Has Its Own Limitations

The judge model (same `gemini-3.1-flash-lite-preview`) showed minor inconsistencies:
- H20 received 0.5 in one run and 1.0 in another for the identical agent answer
- H14 was scored 0.0 for a 0.08pp deviation that should fall within the ±0.50pp tolerance
- Variance metrics lack explicit tolerance definitions, leading to ambiguous scoring

This highlights that **LLM-as-Judge evaluation is approximate, not ground-truth**. For a course project this is acceptable, but production systems should use deterministic scoring for numerical comparisons.

---

## Architecture Insights

| Design Decision | Outcome | Lesson |
|----------------|---------|--------|
| ReAct agent with tool binding | 92% accuracy on computation tasks | Tool-augmented LLMs reliably outperform pure knowledge recall for numerical work |
| Separate system prompts for knowledge vs computation | Agent correctly routes 37/40 questions | Explicit routing instructions in prompts are effective |
| `auto_adjust=True` in yfinance | Matches ground truth for most stocks | Data source alignment should be verified before building the eval dataset |
| ChromaDB memory integration | No measurable impact on eval scores | Memory is more relevant for multi-turn advisory scenarios than single-question eval |
| Single model for both agent and judge | Judge shows minor inconsistencies | Consider using a stronger model (e.g., gemini-2.5-pro) for judging |

---

## Recommendations for Improvement

**High impact, low effort:**
1. Add `compute_portfolio_sharpe` composite tool → fixes N20 (estimated +0.025 to overall score)
2. Add "list all required fields from tool output" instruction to system prompt → fixes N02 (estimated +0.0125)

**Medium impact, medium effort:**
3. Add `^GSPC` ticker support or map "S&P 500 index" → `^GSPC` in the tool → fixes H12 (+0.025)
4. Use a stronger judge model or deterministic numerical scoring → fixes H14 false negative (+0.025)

**Low impact (model limitation):**
5. Balance sheet hallucination (H08, H09) cannot be fixed through prompting — would require a financial data API tool

**Projected score after fixes 1-4: ~0.91 / 1.0**
