# -*- coding: utf-8 -*-
"""
train_lora.py —— Qwen2.5-1.5B 客服领域 LoRA 微调（单卡 8G 可跑）

为什么手写训练循环而不用 Trainer：
  Trainer 在 transformers 5.x 上参数改名较多，且默认会开一堆这里用不到的东西
  （deepspeed、fsdp、accelerate 钩子）。训练逻辑就这么几步，写清楚反而好调试，
  也方便面试时逐行讲。

关键取舍：
  - bf16 而不是 fp16：4060 是 Ada 架构，原生支持 bf16，不需要 GradScaler，
    数值也更稳（客服回复里数字多，fp16 容易溢出成 inf）
  - LoRA 只训 adapter：rank 8 全线性层约 10M 参数，占 40MB，8G 卡上富余
  - seq_len 512：客服问答的 P95 长度在 300 字以内，512 足够，再长激活就吃不住了

用法：
  python scripts/train_lora.py --epochs 3 --batch 1 --accum 8
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.getenv("BASE_MODEL_DIR", r"E:\models\Qwen2.5-1.5B-Instruct"))
OUT_DIR = ROOT / "output" / "lora-qwen2.5-1.5b-cs"


class SFTDataset(Dataset):
    """instruction/output 转成 chat 格式，只对 output 部分算 loss。"""

    def __init__(self, path, tok, max_len=512):
        self.rows = json.load(open(path, encoding="utf-8"))
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        msgs = [
            {"role": "system", "content": "你是电商平台的客服，回答要专业、有同理心，给出可执行的处理步骤。"},
            {"role": "user", "content": r["instruction"]},
            {"role": "assistant", "content": r["output"]},
        ]
        full = self.tok.apply_chat_template(msgs, tokenize=False)
        prompt = self.tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)

        full_ids = self.tok(full, add_special_tokens=False)["input_ids"][: self.max_len]
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]

        # 只保留 assistant 部分，前面的 prompt 置为 -100 不参与 loss
        labels = list(full_ids)
        n_prompt = min(len(prompt_ids), len(labels))
        for j in range(n_prompt):
            labels[j] = -100

        return {
            "input_ids": torch.tensor(full_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.ones(len(full_ids), dtype=torch.long),
        }


def collate(batch):
    maxlen = max(x["input_ids"].size(0) for x in batch)
    pad_id = 0
    out = {"input_ids": [], "labels": [], "attention_mask": []}
    for x in batch:
        n = maxlen - x["input_ids"].size(0)
        out["input_ids"].append(torch.cat([x["input_ids"], torch.full((n,), pad_id, dtype=torch.long)]))
        out["labels"].append(torch.cat([x["labels"], torch.full((n,), -100, dtype=torch.long)]))
        out["attention_mask"].append(torch.cat([x["attention_mask"], torch.zeros(n, dtype=torch.long)]))
    return {k: torch.stack(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "processed" / "train.json"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-steps", type=int, default=0, help=">0 时只跑这么多步，用于冒烟测试")
    args = ap.parse_args()

    print(f"模型: {MODEL_DIR}")
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True
    )
    print(f"[load] {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated()/1024**3:.2f} GB")

    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = SFTDataset(args.train, tok, args.max_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, collate_fn=collate, drop_last=False)
    print(f"训练样本 {len(ds)} 条，每 epoch {len(dl)} 个 batch，梯度累积 {args.accum}")

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    total_steps = args.epochs * math.ceil(len(dl) / args.accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.03))

    # 注意：LambdaLR 的 lambda 返回的是「乘数」，不是学习率本身。
    # 第一版这里写成 `return args.lr * step / warmup`，结果 2e-4 被乘了两遍，
    # 实际 lr 掉到 1e-8 量级，126 步跑完 loss 几乎没动（3.21→3.14）。
    def lr_mult(step):
        if step < warmup:
            return step / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

    torch.cuda.reset_peak_memory_stats()
    model.train()
    step, t_start = 0, time.time()
    losses = []
    stop = False

    for epoch in range(args.epochs):
        for bi, batch in enumerate(dl):
            batch = {k: v.to("cuda") for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.accum
            loss.backward()
            losses.append(out.loss.item())

            if (bi + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == 1:
                    avg = sum(losses[-10:]) / min(10, len(losses))
                    print(f"  step {step:4d}/{total_steps}  loss={avg:.4f}  "
                          f"lr={scheduler.get_last_lr()[0]:.2e}  "
                          f"vram={torch.cuda.max_memory_allocated()/1024**3:.2f}GB", flush=True)
                if args.max_steps and step >= args.max_steps:
                    stop = True
                    break
        if stop:
            break

    train_s = time.time() - t_start
    peak = torch.cuda.max_memory_allocated() / 1024 ** 3
    print(f"\n训练结束: {train_s:.0f}s, 峰值显存 {peak:.2f} GB, 最后 loss {sum(losses[-10:])/min(10,len(losses)):.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(OUT_DIR))
    tok.save_pretrained(str(OUT_DIR))
    size_mb = sum(f.stat().st_size for f in OUT_DIR.rglob("*") if f.is_file()) / 1024 ** 2
    print(f"adapter 已保存 -> {OUT_DIR}  ({size_mb:.1f} MB)")

    report = {
        "base_model": str(MODEL_DIR),
        "lora_r": args.rank, "lora_alpha": args.alpha,
        "epochs": args.epochs, "batch": args.batch, "grad_accum": args.accum,
        "lr": args.lr, "max_len": args.max_len,
        "train_samples": len(ds), "steps": step,
        "train_seconds": round(train_s, 1),
        "vram_peak_gb": round(peak, 2),
        "final_loss": round(sum(losses[-10:]) / min(10, len(losses)), 4),
        "first_loss": round(losses[0], 4),
        "adapter_mb": round(size_mb, 1),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "train_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print("报告 -> results/train_report.json")


if __name__ == "__main__":
    main()
