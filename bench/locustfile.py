# -*- coding: utf-8 -*-
"""
locustfile.py —— 对 /v1/chat/completions 做并发梯度压测

用法（先启动 serve/app.py）：
  locust -f bench/locustfile.py --host http://127.0.0.1:8000 --headless -u 16 -r 4 -t 60s --csv results/bench

为什么不用 --users 一把拉满：
  要的是"拐点"——P95 在哪个并发开始跳。所以按 1/2/4/8/16/32 一档一档加，
  每档跑 60 秒，记 P50/P95/P99，再看曲线在哪一段变陡。
"""
import json
import random

from locust import HttpUser, task, between

QUESTIONS = [
    "我买的东西还没到，物流三天没更新了",
    "收到的商品有破损，怎么退货",
    "刚买完就降价了，能补差价吗",
    "发票抬头开错了要重开",
    "优惠券用不了，提示不适用",
    "账号登录不上，收不到验证码",
    "退货寄回去了商家一直不退款",
    "同一问题反馈三次没解决，要投诉",
]


class CustomerServiceUser(HttpUser):
    wait_time = between(0.5, 1.5)

    @task
    def ask(self):
        payload = {
            "model": "qwen2.5-1.5b-cs",
            "messages": [{"role": "user", "content": random.choice(QUESTIONS)}],
            "stream": False,
            "max_tokens": 128,
        }
        with self.client.post("/v1/chat/completions", json=payload,
                              name="/v1/chat/completions", catch_response=True) as resp:
            if resp.status_code != 200:
                resp.failure(f"status {resp.status_code}")
                return
            data = resp.json()
            if not data.get("choices"):
                resp.failure("no choices")
                return
            # 把服务端自报的 tokens/s 记进日志，便于和客户端延迟对照
            if data.get("tokens_per_s"):
                resp.success()
            else:
                resp.failure("missing tokens_per_s")
