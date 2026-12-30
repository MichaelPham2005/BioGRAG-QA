from __future__ import annotations

from src.model.llm import LLM
from src.model.graph_llm import GraphLLM, RGGraphLLM


load_model = {
    'llm': LLM,
    'inference_llm': LLM,
    'graph_llm': GraphLLM,
    'rg_graph_llm': RGGraphLLM,
}

# Replace the following with the model paths
llama_model_path = {
    '7b': 'meta-llama/Llama-2-7b-hf',
    '13b': 'meta-llama/Llama-2-13b-hf',
    '7b_chat': 'meta-llama/Llama-2-7b-chat-hf',
    '13b_chat': 'meta-llama/Llama-2-13b-chat-hf',
    'llama3_8b': 'meta-llama/Meta-Llama-3-8B',
    'llama3_8b_instruct': 'meta-llama/Meta-Llama-3-8B-Instruct',
    'llama31_8b_instruct': 'meta-llama/Llama-3.1-8B-Instruct',
    'qwen25_7b_instruct': 'Qwen/Qwen2.5-7B-Instruct',
    'openbiollm_8b': 'aaditya/Llama3-OpenBioLLM-8B',
    'ultramedical_8b': 'TsinghuaC3I/Llama-3-8B-UltraMedical',
}
