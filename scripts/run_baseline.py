# -*- coding: utf-8 -*-
"""首次推理 + 测速：拉 Qwen2.5-1.5B-Instruct，跑一段客服问答，量出 prefill / decode 速度和显存峰值。"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("MODELSCOPE_CACHE", r"E:\models")
CACHE = r"E:\models"
os.makedirs(CACHE, exist_ok=True)

from modelscope import snapshot_download

# 本地已下好就走本地，避免重复下载
LOCAL = r"E:\models\Qwen2.5-1.5B-Instruct"
t0 = time.time()
if os.path.isdir(LOCAL) and os.path.exists(os.path.join(LOCAL, "model.safetensors")):
    path = LOCAL
    print(f"[local] 使用本地模型 {path}", flush=True)
else:
    path = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct", cache_dir=CACHE)
    print(f"[download] {time.time() - t0:.1f}s -> {path}", flush=True)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

print("[load] tokenizer...", flush=True)
tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
print("[load] model (fp16) ...", flush=True)
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(
    path, torch_dtype=torch.float16, device_map="cuda", trust_remote_code=True
)
model.eval()
load_s = time.time() - t0
vram_model = torch.cuda.memory_allocated() / 1024 ** 3
print(f"[load] {load_s:.1f}s, VRAM after load: {vram_model:.2f} GB", flush=True)

msgs = [{
    "role": "user",
    "content": "你是电商客服。用户说：我买的东西还没到，物流三天没更新了。请给出回复。",
}]
text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
inputs = tok(text, return_tensors="pt").to("cuda")
n_in = inputs["input_ids"].shape[1]

# --- prefill 计时（只跑一次前向，不含生成）
with torch.no_grad():
    t0 = time.time()
    _ = model(**inputs)
    torch.cuda.synchronize()
    prefill = time.time() - t0

# --- decode 计时
with torch.no_grad():
    t0 = time.time()
    out = model.generate(**inputs, max_new_tokens=256, do_sample=True,
                         temperature=0.7, top_p=0.9, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    gen_s = time.time() - t0

n_out = out.shape[1] - n_in
reply = tok.decode(out[0][n_in:], skip_special_tokens=True)
vram_peak = torch.cuda.max_memory_allocated() / 1024 ** 3

print("\n" + "=" * 60)
print(f"输入 tokens: {n_in}")
print(f"输出 tokens: {n_out}")
print(f"prefill 一次前向: {prefill * 1000:.0f} ms")
print(f"生成 {n_out} tokens 用时: {gen_s:.2f}s")
print(f"decode 速度: {n_out / gen_s:.1f} tokens/s")
print(f"显存 加载后 {vram_model:.2f} GB / 峰值 {vram_peak:.2f} GB")
print(f"模型加载 {load_s:.1f}s")
print("-" * 60)
print("回复：", reply[:400])
print("=" * 60)

result = {
    "model": "Qwen2.5-1.5B-Instruct",
    "dtype": "float16",
    "input_tokens": int(n_in),
    "output_tokens": int(n_out),
    "prefill_ms": round(prefill * 1000, 1),
    "decode_tokens_per_s": round(n_out / gen_s, 1),
    "vram_after_load_gb": round(vram_model, 2),
    "vram_peak_gb": round(vram_peak, 2),
    "load_s": round(load_s, 1),
    "reply": reply[:400],
}
out_dir = r"E:\domain-llm-service\results"
os.makedirs(out_dir, exist_ok=True)
with open(os.path.join(out_dir, "baseline_1.5b.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print("saved -> results/baseline_1.5b.json")
