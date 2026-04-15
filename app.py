import gradio as gr
from dotenv import load_dotenv
from agent.orchestrator import run

load_dotenv()


def chat(message, history):
    result = run(message, save_to_memory=True)

    tool_log = ""
    if result["tool_calls"]:
        lines = [f"🔧 **Tools called ({result['tool_call_count']})**"]
        for tc in result["tool_calls"]:
            lines.append(f"- `{tc['tool']}` {list(tc['input'].keys())}")
        tool_log = "\n".join(lines) + "\n\n---\n\n"

    return tool_log + result["answer"]


demo = gr.ChatInterface(
    fn=chat,
    title="📈 Trading Assist Agent",
    description="Long-horizon portfolio rebalancing advisor · AAPL 20% | MSFT 20% | NVDA 20% | SPY 25% | BND 15%",
    examples=[
        "What was NVDA's annual return in 2023?",
        "Compute the Sharpe ratio of our portfolio using 2019–2023 returns with risk-free rate 2%.",
        "How should we rebalance after the 2022 Fed rate hike cycle?",
        "Which two assets in our portfolio had the highest correlation from 2019 to 2023?",
    ],
)

if __name__ == "__main__":
    demo.launch()
