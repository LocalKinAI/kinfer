Qwen4's prompts, rendered by the chat template embedded in Qwen4-35B-A3B's
GGUF (ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, the template llama.cpp copied
from Qwen/Qwen4-35B-A3B), with add_generation_prompt, in Jinja2 3.1.6 set up
as transformers' apply_chat_template sets it up: a sandboxed environment with
trim_blocks and lstrip_blocks, tojson as json.dumps(ensure_ascii=False), and
the {% generation %} tags (which only mark the assistant's loss mask) left out.

The template is the model's Python encoder (encoding_qwen4.py) written in
Jinja; for these cases the two agree: the reasoning-effort system turn first,
the tools in it, the caller's system prompt as a turn of its own, every
assistant turn as <think>reasoning</think>content, tool results in a tool
role, and the reply opened at <think> (closed at once when effort is off).

case_N.json carries messages, tools, enable_thinking, reasoning_effort as the
template takes them; case_N.txt is the prompt it renders.

template.jinja is that template as the GGUF carries it.
