from typing import Dict

from llm.models import get_llm_chain, async_vllm_chain_call
from llm.prompts import get_prompt
from llm.parsers import get_parser
from workflow.system_state import SystemState
from workflow.agents.tool import Tool

class ExtractKeywords(Tool):
    """
    Tool for extracting keywords from the question and hint.
    """
    
    def __init__(self, template_name: str = None, engine_config: str = None, parser_name: str = None):
        super().__init__()
        
        self.template_name = template_name
        self.engine_config = engine_config
        self.parser_name = parser_name
        
    def _run(self, state: SystemState):
        request_kwargs = {
            "QUESTION": state.task.question,
            "HINT": state.task.evidence,
        }
        
        # print("prompt:", get_prompt(template_name=self.template_name))
        # print("engine:", get_llm_chain(**self.engine_config))
        # print("parser:", get_parser(self.parser_name))
        # print("request_kwargs:", request_kwargs)
        # print("step:", self.tool_name)
        response = async_vllm_chain_call(
            prompt=get_prompt(template_name=self.template_name),  # PromptTemplate
            request_list=[request_kwargs],
            step=self.tool_name,
            sampling_count=1,
            model=self.engine_config.get("model", "qwen-2.5-14B"),
            temperature=self.engine_config.get("temperature", 0.0),
        )[0]

        state.keywords = response[0]


        print(f"Extracted keywords: {state.keywords}")
        print("===="*20)

    def _get_updates(self, state: SystemState) -> Dict:
        return {"keywords": state.keywords}