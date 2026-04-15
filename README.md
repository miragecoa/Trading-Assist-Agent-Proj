# Trading Assist Agent

Tool-augmented LLM agent evaluated on a 40-question financial QA benchmark.  
**17-630 Prompt Engineering Final Project** — Carnegie Mellon University

## Architecture

```
User Query → Orchestrator → ReAct Agent (configurable LLM) ←→ 5 Financial Tools
                                                                      ↓
                                                               yfinance + numpy
                                 ↓
                    Structured Answer (DATA → ANALYSIS → RECOMMENDATION)
```

## Project Structure

```
├── agent/
│   ├── analyst_agent.py     # ReAct agent with mandatory tool-calling prompt
│   └── orchestrator.py      # Composes system prompt dynamically per query
├── tools/
│   ├── financial_tools.py   # 5 @tool functions: returns, correlation, variance, sharpe, portfolio
│   └── test_tools.py        # Unit tests against ground truth
├── datasets/
│   ├── dataset_hallucination.json       # 20 factual recall questions + ground truth
│   ├── dataset_numerical_accuracy.json  # 20 computation questions + ground truth
│   └── computations_reference.json      # Intermediate calculation reference
├── eval/
│   ├── run_eval.py          # Run benchmark (supports --model, --skip, resume, hard timeout)
│   ├── judge.py             # LLM-as-Judge scoring pipeline
│   ├── report.py            # Summary statistics
│   └── generate_log.py      # Detailed agent trace log
├── result/
│   ├── results_raw*.json         # Agent answers + tool call traces (per model)
│   ├── results_scored*.json      # Judge scores (per model)
│   └── analysis_*.md             # Failure mode analysis
├── memory/
│   └── user_profile.py      # JSON user profile store
├── data/
│   └── profiles/            # User profile JSON files
├── app.py                   # Gradio ChatInterface UI
└── .env                     # GOOGLE_API_KEY
```

## Quick Start

```bash
pip install langchain-google-genai langchain-ollama langgraph yfinance gradio python-dotenv
echo "GOOGLE_API_KEY=your_key" > .env
python app.py                     # Launch Gradio UI at localhost:7860
```

## Run Evaluation

```bash
# Default: Gemini API
python -m eval.run_eval

# Local models via Ollama
python -m eval.run_eval --model ollama/gemma4:26b
python -m eval.run_eval --model ollama/llama3.2:latest

# Judge scoring
python -m eval.judge --input result/results_raw.json --output result/results_scored.json

# Summary
python -m eval.report
```

## Key Prompt Strategies

1. **Explicit routing** (orchestrator.py): Tools for price-derived computation; training knowledge for factual questions
2. **Mandatory tool usage** (analyst_agent.py): System prompt forces tool calls for any numerical computation
3. **Structured output**: DATA RETRIEVED → ANALYSIS → RECOMMENDATION format
4. **Dynamic prompt composition**: Base instructions + user profile composed at runtime per query

## Results

| Model | Overall | Hallucination | Numerical | Tool calls |
|-------|---------|---------------|-----------|------------|
| Gemini 3.1 Flash Lite (API) | **0.825** | 0.800 | 0.850 | Yes |
| gemma4:26b (Ollama, local)  | 0.650 | 0.750 | 0.550 | Partial |
| llama3.2 (Ollama, local)    | 0.150 | 0.100 | 0.200 | No |

Failure modes: balance sheet hallucination (33%), long-chain degradation on 10-step computations, entity mismatch (SPY vs ^GSPC).
