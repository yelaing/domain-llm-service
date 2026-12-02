# -*- coding: utf-8 -*-
"""隔离测试：带/不带 system prompt 时，服务端是否正确返回 tool_calls。"""
import json
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8")

SYS = ("你是企业 IT 服务台的智能助手，可以用中文帮员工查工单、建工单、升级和解决工单。\n"
       "查工单用 query_ticket，按人查用 list_my_tickets，升级用 escalate_ticket。\n"
       "回答必须以工具返回的真实数据为准，禁止编造工单号。")

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "query_ticket",
            "description": "按工单号查询工单的当前状态、优先级和处理人",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticketNo": {"type": "string", "description": "工单号，形如 IT-2026-000123"}
                },
                "required": ["ticketNo"],
            },
        },
    }
]


def call(payload, tag):
    body = json.dumps(payload, ensure_ascii=False).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
    )
    r = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
    c = r["choices"][0]
    print(f"\n--- {tag} ---")
    print("finish_reason:", c["finish_reason"])
    print("content:", (c["message"].get("content") or "")[:200])
    print("tool_calls:", json.dumps(c["message"].get("tool_calls"), ensure_ascii=False))


call(
    {
        "model": "m",
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": "帮我查一下工单 IT-2026-000101"},
        ],
        "tools": TOOLS,
        "stream": False,
        "max_tokens": 150,
    },
    "A 带 system",
)

call(
    {
        "model": "m",
        "messages": [{"role": "user", "content": "帮我查一下工单 IT-2026-000101"}],
        "tools": TOOLS,
        "stream": False,
        "max_tokens": 150,
    },
    "B 不带 system",
)
