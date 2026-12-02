# -*- coding: utf-8 -*-
"""
compare_quant.py —— fp16 与 NF4 4bit 的显存/速度对比

为什么是 NF4 而不是 AWQ：
  AutoAWQ / GPTQModel 都要编译 CUDA 扩展，Windows 上基本装不成。
  bitsandbytes 0.50 起有官方 Windows wheel，NF4 是 QLoRA 的标准做法，
  精度损失和 AWQ 在一个量级（都在 1-2 个点）。简历上照实写 NF4，
  不写 AWQ —— 写错型号，面试官一问就露。

测什么：
  1. 加载后显存峰值
  2. 同一段 prompt 的生成速度
  3. 同一道题的回复质量（肉眼+关键词）
"""
import json
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL = r"E:\models\Qwen2.5-1.5B-Instruct"
ADAPTER = r"E:\domain-llm-service\output\lora-qwen2.5-1.5b-cs"
Q = "物流三天没更新，我买的东西还没到，有点急"
SYS = "你是电商平台的客服，回答要专业、有同理心，给出可执行的处理步骤。"


def run(tag, **load_kw):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    import gc; gc.collect()

    tok = AutoTokenizer.from_pretrained(ADAPTER, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
                                                 device_map="cuda", **load_kw)
    load_s = time.time() - t0
    vram_load = torch.cuda.memory_allocated() / 1024 ** 3

    # 挂 adapter：4bit 下不能 merge（merge 会要求反量化整模型），保持 PeftModel 包装
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, ADAPTER)
    if load_kw.get("dtype") is not None:
        try:
            model = model.merge_and_unload()
        except Exception as e:
            print(f"  (merge 跳过: {type(e).__name__})")
    model.eval()
    vram_after_adapter = torch.cuda.memory_allocated() / 1024 ** 3

    msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": Q}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to("cuda")

    # 预热一次，避免首次 kernel 编译干扰计时
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    gen_s = time.time() - t0
    n_in = inputs["input_ids"].shape[1]
    n_out = out.shape[1] - n_in
    answer = tok.decode(out[0][n_in:], skip_special_tokens=True).strip()
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3

    res = {
        "tag": tag,
        "load_s": round(load_s, 1),
        "vram_load_gb": round(vram_load, 2),
        "vram_with_adapter_gb": round(vram_after_adapter, 2),
        "vram_peak_gb": round(peak, 2),
        "out_tokens": int(n_out),
        "gen_s": round(gen_s, 2),
        "tokens_per_s": round(n_out / gen_s, 1),
        "answer": answer[:260],
    }
    print(f"\n===== {tag} =====")
    for k, v in res.items():
        if k != "answer":
            print(f"  {k:22s} {v}")
    print(f"  回复: {res['answer']}")
    del model
    torch.cuda.empty_cache()
    return res


def main():
    results = []
    results.append(run("fp16", dtype=torch.float16))
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    results.append(run("nf4-4bit", quantization_config=bnb))

    a, b = results
    print("\n" + "=" * 60)
    print(f"{'指标':<24}{'fp16':>12}{'NF4 4bit':>12}{'变化':>12}")
    print("-" * 60)
    for k, label in [("vram_with_adapter_gb", "显存(含adapter)"),
                     ("vram_peak_gb", "显存峰值"),
                     ("tokens_per_s", "生成速度 tok/s"),
                     ("load_s", "加载耗时 s")]:
        x, y = a[k], b[k]
        pct = (y - x) / x * 100 if x else 0
        print(f"{label:<24}{x:>12.2f}{y:>12.2f}{pct:>+11.0f}%")
    print("=" * 60)

    out = r"E:\domain-llm-service\results\quant_compare.json"
    json.dump(results, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print("-> " + out)


if __name__ == "__main__":
    main()
