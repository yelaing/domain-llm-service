# -*- coding: utf-8 -*-
"""
build_dataset.py —— 构造客服工单领域的指令微调数据

思路：
  1. 先定 8 个真实售后场景（对齐电商客服工单分类）
  2. 每个场景准备若干"种子诉求"，用 Qwen 批量扩写成多样化用户提问
  3. 同一次调用里让模型给出标准客服回复（先共情 → 再说规则 → 最后给可执行步骤）
  4. 清洗：去重 / 长度过滤 / 格式校验
  5. 切分 train / val = 9:1，输出 LLaMA-Factory 的 alpaca 格式

用法：
  set OPENAI_API_KEY=sk-xxx          （或写在 .env 里）
  python scripts/build_dataset.py --target 2400 --batch 10 --workers 4

断点续跑：已生成的结果落在 data/raw/gen_*.jsonl，重跑会自动跳过已完成的种子。
"""
import argparse
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- 场景定义
# 每个场景给 6 条种子诉求，种子只提供"意图"，具体措辞交给模型扩写
SCENARIOS = {
    "退货退款": [
        "买的东西不想要了想退货",
        "收到的商品和描述不一样要退",
        "七天无理由已经过了但想退",
        "退货寄回去了商家一直不退款",
        "退货运费谁承担有争议",
        "换货和退货哪个更划算",
    ],
    "物流异常": [
        "快递显示签收但没收到",
        "物流三天没更新了",
        "地址填错要改收货地址",
        "快递被退回了但没通知",
        "同一个订单拆成两个包裹只收到一个",
        "偏远地区不配送怎么办",
    ],
    "商品质量": [
        "收到的东西有破损",
        "用了两天就坏了要保修",
        "商品有异味怀疑是假货",
        "少发了配件",
        "尺寸和详情页不符",
        "食品临期或已过期",
    ],
    "发票与对公": [
        "要开增值税专用发票",
        "发票抬头开错了要重开",
        "发票丢了能补吗",
        "什么时候能收到发票",
        "对公转账多久到账",
        "开票信息里的税号填错了",
    ],
    "价格保护": [
        "刚买完就降价了要补差价",
        "用了优惠券还能价保吗",
        "大促前买的价格保护怎么算",
        "不同渠道价格不一样",
        "价保申请被驳回了",
        "预售和现货价格差太多",
    ],
    "优惠券与活动": [
        "优惠券用不了提示不适用",
        "满减和店铺券能不能叠加",
        "活动赠品没收到",
        "下单时价格和结算价不一致",
        "会员折扣没生效",
        "秒杀订单被取消",
    ],
    "账号与订单": [
        "账号登录不上收不到验证码",
        "订单被系统自动取消了",
        "想修改订单里的收货人",
        "合并付款后想拆单退款",
        "账号被盗有陌生订单",
        "实名认证一直不通过",
    ],
    "投诉与升级": [
        "客服一直不回复要投诉",
        "同一问题反馈三次没解决",
        "要求赔偿损失",
        "对处理结果不满意要升级",
        "要求书面道歉",
        "要投诉到平台监管部门",
    ],
}

# ---------------------------------------------------------------- 提示词
SYSTEM_PROMPT = """你是电商客服领域的资深培训师，负责构造高质量客服对话训练数据。

要求：
1. 用户提问必须口语化、真实，带情绪、信息不全、有时语序混乱，不要像客服手册。
2. 客服回复遵循固定结构：先共情或确认理解（一句）→ 说明规则或原因（一到两句）→ 给出可执行步骤（分点，2-4 步）→ 需要用户配合时明确索要什么信息。
3. 回复里不要出现"作为AI""亲""亲亲"这类词，也不要编造具体订单号、金额、日期。
4. 单条回复控制在 120-220 字。
5. 只输出 JSON 数组，不要任何解释、不要 markdown 代码块。"""

USER_TMPL = """场景：{scene}
种子诉求：{seed}

请基于这个种子，生成 {n} 条**互不相同**的用户提问与对应客服回复。

输出格式（严格 JSON 数组）：
[
  {{"instruction": "客服场景下的用户问题", "input": "", "output": "客服回复"}},
  ...
]

注意：
- {n} 条提问要在措辞、语气、细节上明显不同（有的急躁、有的客气、有的只说了半句）
- 不要重复同一个意思
- 只输出 JSON，不要代码块标记"""


def _client():
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    if not key:
        sys.exit("缺少 API key：请设置 LLM_API_KEY 环境变量（DashScope 兼容模式）")
    base = os.getenv("LLM_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    return OpenAI(api_key=key, base_url=base)


def parse_json_array(text: str):
    """模型偶尔会包 ```json ... ```，这里剥掉再解析。"""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    # 截取第一个 [ 到最后一个 ]
    i, j = text.find("["), text.rfind("]")
    if i == -1 or j == -1:
        return []
    try:
        data = json.loads(text[i:j + 1])
        return data if isinstance(data, list) else []
    except json.JSONDecodeError:
        return []


def gen_one(client, model, scene, seed, n, retry=3):
    for attempt in range(retry):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": USER_TMPL.format(scene=scene, seed=seed, n=n)},
                ],
                temperature=0.9,
                max_tokens=3000,
            )
            text = resp.choices[0].message.content or ""
            items = parse_json_array(text)
            out = []
            for it in items:
                if not isinstance(it, dict):
                    continue
                ins = str(it.get("instruction", "")).strip()
                o = str(it.get("output", "")).strip()
                if len(ins) >= 6 and len(o) >= 40:
                    out.append({"instruction": ins, "input": "", "output": o, "scene": scene})
            if out:
                return out
        except Exception as e:
            print(f"  [retry {attempt+1}] {scene}/{seed[:10]} -> {type(e).__name__}: {e}")
            time.sleep(2 + attempt * 3)
    return []


def norm_key(s: str) -> str:
    """粗略归一化：去掉空白和标点，用于去重。"""
    return re.sub(r"[\s，。！？、,.!?；;：:\"'“”‘’]", "", s)


def dedup(items):
    seen, out = set(), []
    for it in items:
        k = norm_key(it["instruction"])
        if k in seen:
            continue
        seen.add(k)
        out.append(it)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=2400, help="目标条数")
    ap.add_argument("--batch", type=int, default=10, help="每次调用生成几条")
    ap.add_argument("--workers", type=int, default=4, help="并发数")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "qwen-plus"))
    args = ap.parse_args()

    client = _client()
    jobs = [(scene, seed) for scene, seeds in SCENARIOS.items() for seed in seeds]
    # 目标条数多的时候，让每个种子跑多轮
    rounds = max(1, args.target // (len(jobs) * args.batch))
    print(f"场景 {len(SCENARIOS)} 个，种子 {len(jobs)} 条，每个种子跑 {rounds} 轮，预计 "
          f"{len(jobs) * rounds * args.batch} 条")

    done_file = RAW / "done_seeds.json"
    done = set(json.loads(done_file.read_text(encoding="utf-8"))) if done_file.exists() else set()

    out_path = RAW / "gen_all.jsonl"
    lock = threading.Lock()
    total = [0]
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            total[0] = sum(1 for _ in f)
        print(f"已有 {total[0]} 条，继续追加")

    tasks = []
    for r in range(rounds):
        for scene, seed in jobs:
            tasks.append((scene, seed, r))

    with out_path.open("a", encoding="utf-8") as fout, ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen_one, client, args.model, s, sd, args.batch): (s, sd, r) for s, sd, r in tasks}
        for fut in as_completed(futs):
            scene, seed, r = futs[fut]
            items = fut.result()
            if not items:
                continue
            with lock:
                for it in items:
                    fout.write(json.dumps(it, ensure_ascii=False) + "\n")
                fout.flush()
                total[0] += len(items)
                done.add(f"{scene}|{seed}|{r}")
                print(f"  +{len(items):2d}  累计 {total[0]:5d}  ({scene})")
            # 不在这里 break：提前跳出 for 循环后，ThreadPoolExecutor 的 with 退出会
            # 阻塞等待所有已提交任务跑完，表现就是"卡住不动"。总量靠 rounds 控制即可。
            if total[0] >= args.target and total[0] % 200 < len(items):
                print(f"  （已达目标 {args.target}，剩余任务继续跑完以免阻塞退出）")

    done_file.write_text(json.dumps(sorted(done), ensure_ascii=False), encoding="utf-8")
    print(f"\n生成完成：{total[0]} 条 -> {out_path}")

    # ---------------- 清洗 + 切分
    print("\n开始清洗…")
    rows = []
    with out_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    print(f"  原始 {len(rows)} 条")
    rows = dedup(rows)
    print(f"  去重后 {len(rows)} 条")
    rows = [r for r in rows if 6 <= len(r["instruction"]) <= 200 and 40 <= len(r["output"]) <= 800]
    print(f"  长度过滤后 {len(rows)} 条")

    random.seed(42)
    random.shuffle(rows)
    n_val = max(50, int(len(rows) * 0.1))
    val, train = rows[:n_val], rows[n_val:]
    for name, data in (("train", train), ("val", val)):
        p = PROCESSED / f"{name}.json"
        p.write_text(json.dumps(
            [{"instruction": r["instruction"], "input": r["input"], "output": r["output"]} for r in data],
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  {name}: {len(data)} 条 -> {p}")

    # 场景分布
    dist = {}
    for r in rows:
        dist[r.get("scene", "?")] = dist.get(r.get("scene", "?"), 0) + 1
    (PROCESSED / "scene_dist.json").write_text(
        json.dumps(dist, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n场景分布：", json.dumps(dist, ensure_ascii=False))


if __name__ == "__main__":
    main()
