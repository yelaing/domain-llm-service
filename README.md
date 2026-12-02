# 客服领域大模型微调与推理服务

> 把一个 1.5B 通用模型，用 218 条自建客服数据微调成"会按客服规范说话"的领域模型，
> 然后用**同一套评测集**证明它真的变好了——而不是"感觉像人话了"。

[![Python](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-ee4c2c.svg)](https://pytorch.org/)
[![transformers](https://img.shields.io/badge/transformers-5.25.0-yellow.svg)](https://huggingface.co/docs/transformers)
[![LoRA](https://img.shields.io/badge/fine--tuning-LoRA%20r%3D8-purple.svg)]()
[![GPU](https://img.shields.io/badge/GPU-RTX%204060%208GB-76b900.svg)]()
[![API](https://img.shields.io/badge/API-OpenAI%20compatible-412991.svg)]()

**30 秒版**：单卡 8G 笔记本上，用 218 条数据把 Qwen2.5-1.5B 微调成客服模型，
格式合规率从 **46% 提到 74%**、空话表达**清零**；再用 50 题评测集、量化对比、
locust 压测把每个数字的来源说清楚——**包括不好看的那些**（量化掉速 67%、单实例 QPS 只有 0.3）。

这个仓库的重点不是"我微调了一个模型"，而是**每一步都有数字，每个数字都能复现**。

---

## 目录

- [关键结果](#关键结果)
- [架构](#架构)
- [快速开始](#快速开始)
- [五个关键取舍](#五个关键取舍每个都有数据支撑)
- [下游接入：被真实 Agent 调用](#下游接入被真实-agent-调用跨仓库验证)
- [训练与评测踩过的三个坑](#训练与评测踩过的三个坑都是真的不是编的)
- [已知局限](#已知局限这版做不到的事)
- [目录结构](#目录结构)
- [环境](#环境)
- [数据与权重说明](#数据与权重说明)

---

## 关键结果

| 阶段 | 指标 | 基线 | 微调后 |
|---|---|---|---|
| **训练** | 可训练参数 | — | 923 万（占全模型 0.59%） |
| | 峰值显存 | — | **3.44 GB**（单卡 8G 笔记本） |
| | 训练耗时 | — | **204 秒 / 126 步** |
| | loss | 3.05（前 4 步均值） | **1.65**（末 10 步均值） |
| **质量** | 格式合规率 | 46% | **74%** |
| | 平均空话数 | 1.2 | **0.0** |
| | 平均字数 | 331 | **140** |
| | 有共情比例 | 94% | **100%** |
| **推理** | fp16 生成速度 | 32.1 tok/s | 32.1 tok/s |
| **量化** | NF4 显存 | 2.88 GB | **1.12 GB（−61%）** |
| | NF4 生成速度 | 32.1 tok/s | **10.6 tok/s（−67%）** |
| **压测** | QPS（并发 1→8） | 0.24 → **0.26**（饱和） | — |
| | P95（并发 1→8） | 3.8s → **31.0s** | — |

评测集 50 条,同一套题、同一套判分口径跑两遍。原始数据在 `results/`。

---

## 架构

```mermaid
flowchart TD
    subgraph Data["① 数据层 · build_dataset.py"]
        D1["8 个售后场景 × 种子诉求"] --> D2["qwen-plus 批量扩写"]
        D2 --> D3["去重 / 长度过滤 / 9:1 切分"]
        D3 --> D4[("data/processed<br/>218 条")]
    end

    subgraph Train["② 训练层 · train_lora.py"]
        T1["Qwen2.5-1.5B-Instruct + LoRA<br/>r=8, alpha=16, 全线性层"] --> T2["bf16 + 梯度检查点<br/>余弦退火"]
        T2 --> T3[("output/lora-...<br/>46.2 MB adapter")]
    end

    subgraph Eval["③ 评测层 · run_eval.py"]
        E1["50 题同一口径"] --> E2["规则判分<br/>格式合规 / 答非所问 / 拒答"]
        E2 --> E3["可选 LLM Judge 交叉验证"]
    end

    subgraph Serve["④ 服务层 · serve/app.py"]
        S1["FastAPI<br/>OpenAI 兼容 + SSE"] --> S2["tools / tool_calls"]
    end

    subgraph Bench["⑤ 压测层 · locust"]
        B1["并发 1 / 2 / 4 / 8"] --> B2["找 P95 拐点"]
    end

    D4 --> T1
    T3 --> E1
    T3 --> S1
    S1 --> B1
    T3 --> Q["⑥ 量化对比<br/>compare_quant.py<br/>fp16 vs NF4"]
    S1 -.->|被调用| Agent["下游 Java 工单 Agent"]

    style Data fill:#1f2937,stroke:#4b5563,color:#e5e7eb
    style Train fill:#1e3a5f,stroke:#3b82f6,color:#e5e7eb
    style Eval fill:#3b2f1e,stroke:#f59e0b,color:#e5e7eb
    style Serve fill:#1e3b2f,stroke:#10b981,color:#e5e7eb
    style Bench fill:#3b1e2f,stroke:#ec4899,color:#e5e7eb
```

## 快速开始

```bash
# 0. 环境
pip install -r requirements.txt
export USE_HUB_KERNELS=NO          # transformers 5.x 会去拉 hub kernel，没有 GPU 编译环境会崩
export TOKENIZERS_PARALLELISM=false

# 1. 下模型（国内建议走 hf-mirror，带断点续传）
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen2.5-1.5B-Instruct', local_dir='E:/models/Qwen2.5-1.5B-Instruct')"

# 2. 造数据（要 DashScope key，成本约 1 元）
set LLM_API_KEY=sk-xxx
python scripts/build_dataset.py --target 240 --batch 5 --workers 6

# 3. 微调（单卡 8G，约 4 分钟）
python scripts/train_lora.py --epochs 3 --batch 1 --accum 4 --lr 2e-4

# 4. 评测（跑两遍，基座 vs 微调）
python eval/run_eval.py --model E:/models/Qwen2.5-1.5B-Instruct --eval-set data/processed/val.json --limit 50 --out results/eval_base_50.json
python eval/run_eval.py --model E:/models/Qwen2.5-1.5B-Instruct --adapter output/lora-qwen2.5-1.5b-cs --limit 50 --out results/eval_lora_50.json

# 5. 起服务
python serve/app.py --port 8000

# 6. 压测（另开一个终端）
locust -f bench/locustfile.py --host http://127.0.0.1:8000 --headless -u 8 -r 8 -t 40s --only-summary
```

---

## 五个关键取舍（每个都有数据支撑）

### 1. 用 NF4 而不是 AWQ

AutoAWQ / GPTQModel 都要**编译 CUDA 扩展**,Windows 上基本装不成。
`bitsandbytes 0.50` 起有官方 Windows wheel,NF4 是 QLoRA 的标准做法,精度损失和 AWQ 同量级(都在 1–2 个点)。

> **简历/面试照实说 NF4,不说 AWQ。** 写错型号,面试官一问就露。

### 2. 4bit 只适合显存受限的离线场景

数据说话:显存 −61%,速度 −67%。

```
fp16      2.88 GB   32.1 tok/s
NF4 4bit  1.12 GB   10.6 tok/s
```

省下来的显存是拿算力换的——每次前向都要反量化。
**在线高并发场景应该用 fp16 + vLLM,而不是 4bit。**

### 3. 手写训练循环,不用 Trainer

`transformers 5.x` 的 `Trainer` 参数改名较多,且默认会挂 deepspeed / fsdp / accelerate 一堆用不到的东西。
训练逻辑本身就几步(前向 → 反向 → 累积 → 步进),写清楚反而好调试,也方便逐行讲。

### 4. bf16 而不是 fp16 训练

4060 是 Ada 架构,原生支持 bf16,不需要 `GradScaler`。
而且客服回复里数字多(单号、金额、天数),fp16 更容易溢出成 inf。

### 5. 接口层和推理层分开

`serve/app.py` 做成 **OpenAI 兼容**,下游(工单助手 Agent、前端)换模型只改 `base_url`。
以后从 transformers 换到 vLLM,**只动 engine 层,接口层一行不改**。

```python
# 现在:transformers 逐条 generate
out = model.generate(**inputs, **gen_kwargs)

# 以后:vLLM 换成 AsyncLLMEngine,PagedAttention + continuous batching
# 上层 FastAPI 路由、SSE 封装、请求体结构全部复用
```

---

## 下游接入：被真实 Agent 调用（跨仓库验证）

模型不是停在 notebook 里,它真的被一个 Java Agent 用起来了。链路在另一个仓库
（`smart-library-agent`,Spring Boot + AgentScope）里跑通:

```
Java AgentScope（ReAct 循环）
   └→ POST /v1/chat/completions   (带 5 个工单工具 schema)
        └→ Qwen2.5-1.5B-Instruct + LoRA
             └→ 输出 <tool_call>{"name":"query_ticket",...}</tool_call>
                  └→ 本服务解析成 OpenAI tool_calls 返回
                       └→ Java 执行 TicketTool（悲观锁 + 审计日志 + H2）
                            └→ 工具结果回传 → 模型生成自然语言
```

**实测输出**（Java 端收到的最终回复）:

> 该工单目前处于「处理中」状态,由陈志远负责处理。由于超出了首次响应 SLA,
> 建议您联系高级管理员进行紧急升级或催办。

状态、处理人、SLA 超时三个事实全部来自数据库,不是模型编的。

**接入方只需要改一行配置:**

```yaml
agentscope:
  local:
    base-url: http://127.0.0.1:8000/v1     # 留空则回落到云端 DashScope
    model-name: qwen2.5-1.5b-cs
```

工具、状态机、审计、并发控制全部复用——换模型不影响任何业务代码。

### 接入时踩的三个坑

**① `Upgrade: h2c` —— 422 报 body 缺失,其实是传输层**

AgentScope 默认发 `Connection: Upgrade, HTTP2-Settings` 做 HTTP/2 明文升级,uvicorn 不支持。
表现是 FastAPI 回 `422 {"loc":["body"],"type":"missing"}`——看起来像参数问题,
但 `curl` 同一个接口完全正常。抓包看到请求头才定位到。

> 修复:客户端显式锁定 `HttpVersion.HTTP_1_1`。
> **教训:客户端和服务端"各说各话"的 bug,只能抓包,看代码看不出来。**

**② 两条 system prompt 打架**

AgentScope 发了一条工具导向的 system prompt,服务端又硬插了一条"客服人格"的,
模型被后者带偏——该调工具的时候开始追问"请问您是哪位"。

> 修复:`build_prompt()` 先检查调用方有没有 system,有就不再插入。
> **教训:拼 prompt 前先看调用方给了什么,别默认自己最懂。**

**③ 10 个工具超出 1.5B 的选择能力**

同一个问题、同一份 prompt:

| 工具数量 | 模型行为 |
|---|---|
| 1 个（只有 `query_ticket`） | 准确输出 tool_call ✅ |
| 10 个（5 图书 + 5 工单） | **放弃调用,改成追问用户** ❌ |

> 这不是"不会调工具",是"工具多了选不出来"。1.5B 适合固定几类工具的场景,
> 工具集一大就得靠大模型做规划、小模型做生成——**大小模型分工**。

---

## 训练与评测踩过的三个坑（都是真的,不是编的）



### ① LambdaLR 的 lambda 返回的是"乘数",不是学习率

第一版写成:

```python
def lr_at(step):
    return args.lr * step / warmup      # ❌ 又乘了一遍 base_lr
scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
```

结果实际 lr 掉到 `1e-8` 量级,126 步跑完 **loss 从 3.21 只降到 3.14**,看起来像"模型学不动"。
修成返回乘数后,同样 126 步 **loss 从 3.05 干到 1.65**（均为“若干步滑动均值”,单个 batch 的 loss 波动很大,不宜单独引用）。

> 教训:**看到 loss 不降,先看 lr,别急着换模型。**

### ② 评测规则第一版太松,基座都能拿 0.9

初版 `format_ok` 只看"有没有步骤词"。结果基座模型靠「首先……同时……请随时联系我们」就能拿 **0.9 分**,完全测不出微调有没有用。

收紧成三条后才有区分度:

| 判据 | 初版 | 收紧后 |
|---|---|---|
| 有共情 | ✓ | ✓ |
| 步骤词 ≥ 2 | ✓ | ✓ |
| 索要信息 | ✗ | ✓ |
| **具体动作词 ≥ 1** | ✗ | ✓ |
| **空话 ≤ 1 句** | ✗ | ✓ |
| 长度 100–500 | 60–600 | ✓ |

基座从 0.9 掉到 **0.46**,微调后 **0.74**。

> 教训:**判分标准本身也要调优,否则你测出来的提升是假的。**

### ③ 10 条样本骗了我,50 条才看清

10 条样本时:基线 **10%**,"索要信息"显示从 90% **掉到 70%**(看起来微调造成了退化)。
跑到 50 条:基线变 **46%**,那个"退化"只剩 **−2pt**。

差一点把一个假数字写进简历。

> 教训:**小样本的百分比会骗人,尤其是分母个位数的时候。**

---

## 已知局限（这版做不到的事）

| 局限 | 影响 | 下一步 |
|---|---|---|
| **单实例 QPS 只有 0.3** | 并发 8 时 P95 到 31s,请求全在排队 | 换 vLLM(PagedAttention + continuous batching),预期 10–20 倍吞吐 |
| **无 continuous batching** | 每次 `generate` 独占 GPU,并发纯排队 | 同上 |
| **多实例部署不共享状态** | 会话记忆在进程内,同一 session 打到不同实例会拿到不同记忆 | 记忆外置到 Redis |
| **数据是蒸馏不是人工标注** | 训练数据由 qwen-plus 生成,风格上限受限于教师模型 | 补一批真实客服对话做增量训练 |
| **只有单轮 SFT** | 不支持多轮上下文理解 | 补多轮对话数据 |
| **量化只对比了 NF4** | 没跑 AWQ / GPTQ / INT8,结论只对 bnb 成立 | 补其他量化方案的横评 |
| **评测全自动** | 规则判分,没有人工复核全部 50 条;LLM Judge 有波动 | 抽 20% 人工标注做交叉验证 |
| **1.5B 的工具选择上限** | 工具超过 5 个左右就选不准，会退化成追问用户（实测 10 个工具时 100% 放弃调用） | 工具多的场景改成大小模型分工：大模型规划、小模型生成 |
| **1.5B 的容量天花板** | 复杂多跳推理明显不如 7B | 换 7B + QLoRA(需 16G+ 显存,本机跑不动) |

---

## 目录结构

```
domain-llm-service/
├── scripts/
│   ├── build_dataset.py     # 造数据：8 场景 × 种子 → qwen-plus 扩写 → 清洗切分
│   ├── train_lora.py        # LoRA 微调（手写训练循环，支持 --max-steps 冒烟）
│   ├── compare_quant.py     # fp16 vs NF4 的显存/速度对比
│   └── run_baseline.py      # 首次推理 + 测速（prefill / decode / 显存峰值）
├── eval/
│   └── run_eval.py          # 规则判分（格式合规/答非所问/拒答）+ 可选 LLM Judge
├── serve/
│   └── app.py               # FastAPI，OpenAI 兼容 + SSE 流式
├── bench/
│   └── locustfile.py        # 并发梯度压测
├── data/
│   ├── raw/gen_all.jsonl    # 原始生成结果（断点续跑用）
│   └── processed/           # train/val + 场景分布
├── output/lora-qwen2.5-1.5b-cs/   # adapter（46.2 MB，不含基座权重）
└── results/                 # 所有 benchmark / eval / 压测原始数据
```

---

## 环境

| 项 | 版本 |
|---|---|
| GPU | RTX 4060 Laptop（**8 GB**，CUDA 12.6） |
| Python | 3.12 |
| PyTorch | 2.14.1+cu126 |
| transformers | 5.25.0 |
| peft | 0.22.0 |
| bitsandbytes | 0.50.2 |
| 基座 | Qwen2.5-1.5B-Instruct |

> 全程在**一台 8G 显存的笔记本**上跑完,没有租卡、没有多机。所有数字都是这台机器上的实测值。

---

## 数据与权重说明

- `output/` 里只有 **adapter（46.2 MB）**，不含 1.5B 基座权重（约 3 GB），
  复现时先按「快速开始」第 1 步下基座，再用 peft 挂 adapter。
- `data/raw/gen_all.jsonl` 保留了全部原始生成结果，便于重新切分或扩充。
- 训练数据由 LLM 生成，**不是真实用户对话**，涉及隐私的字段（手机号、订单号）在 prompt 中已要求模型不要编造具体值。
