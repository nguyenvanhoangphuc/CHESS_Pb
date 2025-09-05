import os
import re
from dotenv import load_dotenv
from openai import OpenAI

# Load biến môi trường
load_dotenv()

# Khởi tạo client VLLM
vllm_client = OpenAI(
    api_key=os.getenv("VLLM_API_KEY"),
    base_url=os.getenv("VLLM_URL")
)

system_instruction = """<system>
Human: You are the Information Retriever agent, in a team of agents trying to collaboratively transform a natural language question into a SQL query.
Your task is to decide the NEXT tool to call in the workflow.

TOOLS:
- extract_keywords
- retrieve_entity
- retrieve_context
                  
INSTRUCTIONS:
- Respond in VALID JSON only.
- JSON format must be exactly:
{
  "explanation": "<short explanation of why this tool is next>",
  "tool_call": "<tool_call>"
}
- <tool_call> must be one of: extract_keywords, retrieve_entity, retrieve_context, DONE
- Do NOT add text outside JSON.
- Keep "explanation" short and concise (1–2 sentences).
"""


ir_agent_prompt = """

You have access to the following tools. You need to call them in the correct order to complete your task.

<tools>
1. extract_keywords
2. retrieve_entity
3. retrieve_context

</tools>

You will be given a system state, which contains the current state of the workflow.

Please identify the next tool you need to call in enclosed in <tool_call> and </tool_call> tags.

You will then be given the result of the tool call, and the new system state.

Continue to identify the next tool you need to call until you have completed your task. When you are done, just return "DONE".
</system>
<agent>
"""

def call_vllm_ir_agent():
    response = vllm_client.chat.completions.create(
        model="qwen-2.5-14B",   # đổi sang model nhỏ cho nhanh
        messages=[
            {"role": "system", "content": system_instruction.strip()},
            {"role": "user", "content": ir_agent_prompt.strip()}
        ],
        temperature=0.0,
        # max_tokens=50,
        stream=False
    )
    text = response.choices[0].message.content.strip()

    return text

if __name__ == "__main__":
    output = call_vllm_ir_agent()
    print("🔹 Kết quả từ VLLM:")
    print(output)
