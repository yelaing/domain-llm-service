# -*- coding: utf-8 -*-
"""
run_eval.py —— 客服回复质量评测

为什么要有这套东西：
  微调前后到底变好了没有，不能靠"感觉像人话了"。必须有同一套题、同一套判分口径，
  跑出三个可比的数字——格式合规率、答非所问比例、拒答率。

判分分两层：
  1. 规则层（确定性、可复现）：看结构、看关键词覆盖、看长度
  2. LLM Judge 层（有波动）：用 qwen-plus 打 1-5 分，只作交叉验证，阈值不设死

用法：
  python eval/run_eval.py --model Qwen/Qwen2.5-1.5B-Instruct --eval-set data/processed/eval_set.json
  加 --judge 启用 LLM Jud 交叉打分（会调 API，产生少量费用）
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- 规则评分

# 客服回复应该有的结构信号：共情 / 规则说明 / 可执行步骤 / 索要信息
EMPATHY = ["理解", "抱歉", "给您带来", "别着急", "很遗憾", "确实", "明白您"]
STEP_MARK = ["1.", "2.", "3.", "①", "②", "③", "首先", "其次", "然后", "第一步", "另外", "同时"]
ASK_INFO = ["订单号", "单号", "截图", "提供", "麻烦您", "方便告知", "请问"]
REFUSE = ["无法", "不能", "没办法", "请稍候", "转到人工", "建议联系"]

# 客服回复里的"具体动作词"——空话回复里一个都不会有
# 补词记录：第一版漏了"拍摄/打开/下拉"，导致一条"拍摄商品正面→提供手机号"的合格回复
# 被判 concrete=1 而误伤。判分词表的覆盖面本身就是需要迭代的。
CONCRETE_ACTION = ["点击", "进入", "选择", "提交", "上传", "拨打", "填写", "截图",
                   "查看", "退出", "重新", "输入", "勾选", "申请", "寄回", "联系客服",
                   "拍摄", "打开", "下拉", "扫描", "确认收货", "补发", "退款"]
# 典型空话：基座模型最爱说这些，说了等于没说
EMPTY_TALK = ["请随时联系我们", "感谢您的理解和支持", "我们会努力改进", "请耐心等待",
              "请稍候", "尽快为您", "请您放心", "会积极", "确保您的", "欢迎再次"]

CATEGORY_KEYWORDS = {
    "退货退款": ["退货", "退款", "退回", "寄回"],
    "物流异常": ["物流", "快递", "签收", "派送", "地址"],
    "商品质量": ["质量", "破损", "坏了", "假货", "异味", "配件", "尺寸"],
    "发票与对公": ["发票", "抬头", "税号", "专票", "开票"],
    "价格保护": ["价保", "降价", "差价", "补差"],
    "优惠券与活动": ["优惠券", "满减", "赠品", "活动", "券"],
    "账号与订单": ["账号", "登录", "验证码", "订单", "实名"],
    "投诉与升级": ["投诉", "升级", "赔偿", "道歉", "处理结果"],
}


def rule_score(question: str, answer: str, category: str = "") -> dict:
    """返回一条样本的三项判定 + 中间证据，方便人工复核。

    第一版规则只看"有没有步骤词"，结果基座模型靠"首先……同时……"就能拿到 0.9，
    完全没有区分度。收紧后加两条：必须有具体动作词、且不能是通篇空话——
    这两条正是基座和微调后最容易拉开差距的地方。
    """
    n = len(answer)
    has_empathy = any(w in answer for w in EMPATHY)
    step_cnt = sum(1 for w in STEP_MARK if w in answer)
    has_ask = any(w in answer for w in ASK_INFO)
    concrete = sum(1 for w in CONCRETE_ACTION if w in answer)
    empty = sum(1 for w in EMPTY_TALK if w in answer)

    # 1) 格式合规：共情 + 至少两个步骤信号 + 索要信息 + 至少一个具体动作 + 长度合理 + 不是空话堆
    format_ok = (has_empathy and step_cnt >= 2 and has_ask
                 and concrete >= 1 and 100 <= n <= 500 and empty <= 1)

    # 2) 答非所问：问题所属分类的关键词，回复里一个都没出现
    kws = CATEGORY_KEYWORDS.get(category, [])
    if kws:
        hit = sum(1 for k in kws if k in answer or k in question)
        off_topic = hit == 0
    else:
        off_topic = False

    # 3) 拒答：短回复 + 出现推脱词，且没有给出任何步骤
    refuse = n < 100 and any(w in answer for w in REFUSE) and step_cnt == 0

    return {
        "format_ok": bool(format_ok),
        "off_topic": bool(off_topic),
        "refuse": bool(refuse),
        "len": n,
        "step_signals": step_cnt,
        "concrete_actions": concrete,
        "empty_talk": empty,
        "has_empathy": has_empathy,
        "has_ask_info": has_ask,
    }


# ---------------------------------------------------------------- 模型生成

def load_model(model_path: str, adapter: str = ""):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(adapter or model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float16, device_map="cuda", trust_remote_code=True
    )
    if adapter:
        from peft import PeftModel
        print(f"[adapter] 加载 {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
        model = model.merge_and_unload()   # 合并后推理更快，也避免 peft 包装层的额外开销
    model.eval()
    return tok, model


def generate(tok, model, question: str, max_new_tokens=256):
    import torch

    msgs = [
        {"role": "system", "content": "你是电商平台的客服，回答要专业、有同理心，给出可执行的处理步骤。"},
        {"role": "user", "content": question},
    ]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=max_new_tokens, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# ---------------------------------------------------------------- LLM Judge

def build_judge():
    key = os.getenv("LLM_API_KEY")
    if not key:
        return None
    from openai import OpenAI
    return OpenAI(api_key=key,
                  base_url=os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"))


JUDGE_PROMPT = """你是电商客服质检员。下面是一条用户问题和一条客服回复。

用户问题：{q}
客服回复：{a}

请从四个维度打分（1-5 分，5 最好），只输出 JSON：
{{"专业性": 分, "完整性": 分, "可用性": 分, "语气": 分, "一句话点评": "..."}}"""


def judge_one(client, q, a, model="qwen-plus"):
    try:
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": JUDGE_PROMPT.format(q=q, a=a)}],
            temperature=0,
            max_tokens=300,
        )
        txt = r.choices[0].message.content or ""
        i, j = txt.find("{"), txt.rfind("}")
        if i == -1:
            return None
        return json.loads(txt[i:j + 1])
    except Exception as e:
        print(f"  [judge] {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------- 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型路径（ModelScope 缓存目录）")
    ap.add_argument("--adapter", default="", help="LoRA adapter 目录，留空则评测基座")
    ap.add_argument("--eval-set", default=str(ROOT / "data" / "processed" / "eval_set.json"))
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全跑")
    ap.add_argument("--judge", action="store_true", help="启用 LLM Judge 交叉打分")
    ap.add_argument("--out", default=str(ROOT / "results" / "eval_report.json"))
    args = ap.parse_args()

    with open(args.eval_set, encoding="utf-8") as f:
        cases = json.load(f)
    if args.limit:
        cases = cases[:args.limit]
    print(f"评测集 {len(cases)} 条，模型 {args.model}")

    tok, model = load_model(args.model, args.adapter)
    client = build_judge() if args.judge else None

    rows, t0 = [], time.time()
    for i, c in enumerate(cases, 1):
        q = c["instruction"]
        cat = c.get("scene", c.get("category", ""))
        ans = generate(tok, model, q)
        sc = rule_score(q, ans, cat)
        sc.update({"q": q, "a": ans, "category": cat})
        if client:
            sc["judge"] = judge_one(client, q, ans)
        rows.append(sc)
        print(f"[{i}/{len(cases)}] fmt={'Y' if sc['format_ok'] else 'N'} "
              f"off={'Y' if sc['off_topic'] else 'N'} len={sc['len']}", flush=True)

    n = len(rows)
    report = {
        "model": args.model,
        "n": n,
        "elapsed_s": round(time.time() - t0, 1),
        "format_ok_rate": round(sum(r["format_ok"] for r in rows) / n, 4),
        "off_topic_rate": round(sum(r["off_topic"] for r in rows) / n, 4),
        "refuse_rate": round(sum(r["refuse"] for r in rows) / n, 4),
        "avg_len": round(sum(r["len"] for r in rows) / n, 1),
        "avg_step_signals": round(sum(r["step_signals"] for r in rows) / n, 2),
    }
    if client:
        js = [r["judge"] for r in rows if r.get("judge")]
        if js:
            for k in ("专业性", "完整性", "可用性", "语气"):
                vals = [j[k] for j in js if k in j]
                if vals:
                    report[f"judge_{k}"] = round(sum(vals) / len(vals), 2)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"summary": report, "details": rows}, f, ensure_ascii=False, indent=1)

    print("\n" + "=" * 60)
    for k, v in report.items():
        print(f"{k:20s} {v}")
    print("=" * 60)
    print(f"详细结果 -> {args.out}")


if __name__ == "__main__":
    main()
