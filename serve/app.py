# -*- coding: utf-8 -*-
"""
app.py —— 把微调后的模型包成 OpenAI 兼容的流式接口

为什么要做成 OpenAI 兼容：
  下游（工单助手 Agent、Streamlit 前端）已经有现成的 SDK 调用方式，
  接口形状对上了，换模型只是改 base_url，不用改一行业务代码。
  这也解释了为什么简历项目 1 的 5 个工具接口要"完全兼容 OpenAI 标准"。

为什么用 transformers 而不是 vLLM：
  vLLM 不支持 Windows 原生，要跑得装 WSL2。这里先用 transformers 把接口打通，
  等上 Linux（或 WSL）再换 vLLM 拿吞吐——换的时候只改 engine 层，接口层不动。

启动：
  set USE_HUB_KERNELS=NO
  python serve/app.py --adapter output/lora-qwen2.5-1.5b-cs --port 8000
"""
import argparse
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = r"E:\models\Qwen2.5-1.5B-Instruct"
# 纯问答场景：微调学到的客服人格
SYSTEM_PROMPT = "你是电商平台的客服，回答要专业、有同理心，给出可执行的处理步骤。"
# 带工具场景：必须换成中性指令。
# 原因很实际——微调后模型学会了"客服人格"，用客服 system prompt 时它会直接开始话术
# （"请提供工单编号后四位"），把 <tool_call> 的倾向压掉。裸测能调工具、
# 加上客服 prompt 就不调，就是这个原因。
SYSTEM_PROMPT_TOOLS = "你是一个可以调用工具的助手。用户请求涉及查询或修改业务数据时，调用对应工具；不需要时直接回答。"

app = FastAPI(title="Domain LLM Service", version="0.1.0")
STATE = {"tok": None, "model": None, "model_id": "", "loaded_at": 0}


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "qwen2.5-1.5b-cs"
    messages: list[Message]
    stream: bool = False
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    tools: list[dict] | None = None
    tool_choice: str | None = None


def load(model_dir: str, adapter: str):
    tok = AutoTokenizer.from_pretrained(adapter or model_dir, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float16, device_map="cuda", trust_remote_code=True
    )
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    model.eval()
    STATE.update(tok=tok, model=model, model_id=f"{Path(model_dir).name}+{Path(adapter).name if adapter else 'base'}",
                 loaded_at=time.time())
    print(f"[serve] 模型就绪: {STATE['model_id']}, VRAM {torch.cuda.memory_allocated()/1024**3:.2f} GB")


def build_prompt(messages, tools=None):
    """拼 prompt。

    两条规则：
    1. 调用方自己带了 system message 就不要再插一条 —— 两条 system 会让模型
       在「工具导向」和「客服人格」之间摇摆，实测表现就是该调工具时开始追问细节。
    2. 不带 system 时按场景选人格：带 tools 用中性工具指令，纯问答用客服人格。
    """
    msgs = [m.model_dump() for m in messages]
    if not any(m.get("role") == "system" for m in msgs):
        sys_prompt = SYSTEM_PROMPT_TOOLS if tools else SYSTEM_PROMPT
        msgs.insert(0, {"role": "system", "content": sys_prompt})
    # Qwen2.5 的 chat template 原生支持 tools（Hermes 格式），
    # 打开后模型会输出 <tool_call>{"name":..., "arguments":...}</tool_call>
    if tools:
        return STATE["tok"].apply_chat_template(msgs, tools=tools, tokenize=False,
                                                add_generation_prompt=True)
    return STATE["tok"].apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


def parse_tool_calls(text: str):
    """把模型输出的 <tool_call> 片段解析成 OpenAI 的 tool_calls 结构。

    1.5B 的能力边界很明确：单工具、单参数能稳定输出；多工具连续调用会退化。
    这里只做单次解析，多轮由调用方（Agent）驱动。
    """
    calls = []
    for i, m in enumerate(TOOL_CALL_RE.finditer(text)):
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            continue
        name = obj.get("name") or obj.get("function", {}).get("name")
        args = obj.get("arguments") or obj.get("parameters") or {}
        if not name:
            continue
        calls.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {
                "name": name,
                # OpenAI 协议里 arguments 是「JSON 字符串」，不是对象，别搞错
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        })
    return calls


@app.get("/health")
def health():
    return {
        "status": "ok" if STATE["model"] else "loading",
        "model": STATE["model_id"],
        "vram_gb": round(torch.cuda.memory_allocated() / 1024 ** 3, 2) if torch.cuda.is_available() else 0,
        "uptime_s": round(time.time() - STATE["loaded_at"], 1) if STATE["loaded_at"] else 0,
    }


@app.post("/v1/chat/completions")
def chat(req: ChatRequest):
    tok, model = STATE["tok"], STATE["model"]
    prompt = build_prompt(req.messages, req.tools)
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    gen_kwargs = dict(max_new_tokens=req.max_tokens,
                      do_sample=req.temperature > 0,
                      temperature=max(req.temperature, 1e-5),
                      pad_token_id=tok.eos_token_id)

    # ---------------- 流式
    if req.stream:
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        thread = Thread(target=model.generate, kwargs={**inputs, **gen_kwargs, "streamer": streamer})
        thread.start()

        def sse():
            for piece in streamer:
                if not piece:
                    continue
                chunk = {
                    "id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                    "model": req.model,
                    "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    # ---------------- 非流式
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)
    gen_s = time.time() - t0
    n_in = inputs["input_ids"].shape[1]
    n_out = out.shape[1] - n_in
    content = tok.decode(out[0][n_in:], skip_special_tokens=True).strip()

    # 模型吐出 <tool_call> 时按 OpenAI 协议返回 tool_calls 而不是纯文本。
    # 注意 arguments 必须是 JSON 字符串（OpenAI 协议要求），不能直接给对象。
    tool_calls = parse_tool_calls(content) if req.tools else []
    if tool_calls:
        spoken = TOOL_CALL_RE.sub("", content).strip()
        message = {"role": "assistant", "content": spoken or None, "tool_calls": tool_calls}
        finish = "tool_calls"
    else:
        message = {"role": "assistant", "content": content}
        finish = "stop"

    return {
        "id": cid, "object": "chat.completion", "created": int(time.time()), "model": req.model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": int(n_in), "completion_tokens": int(n_out), "total_tokens": int(n_in + n_out)},
        "latency_s": round(gen_s, 3),
        "tokens_per_s": round(n_out / gen_s, 1) if gen_s > 0 else 0,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=str(ROOT / "output" / "lora-qwen2.5-1.5b-cs"))
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    load(args.model, args.adapter)
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="warning")
