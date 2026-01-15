import argparse
import asyncio
import aiohttp
import numpy as np
import time

np.random.seed(42)  # 设置随机种子，42可以换成任意整数

HOST = "localhost"
PORT = 8000
TTFT_LIST = []

# 四种负载场景参数
LOAD_SCENARIOS = [
    {"name": "低频率短prompt", "prompt_length": 10, "request_rate": 10,  "num_requests": 2000},
    {"name": "高频率短prompt", "prompt_length": 10, "request_rate": 1000, "num_requests": 2000},
    {"name": "低频率长prompt", "prompt_length": 100, "request_rate": 10,  "num_requests": 2000},
    {"name": "高频率长prompt", "prompt_length": 100, "request_rate": 100, "num_requests": 2000},
]

def generate_payload(request, schedule_policy):
    """
    根据调度策略生成payload
    """
    payload = {
        "model": "./dir",
        "messages": [{"role": "user", "content": request["prompt"]}],
        "n": 1,
        "temperature": 0.1,
        "max_tokens": request["max_tokens"],
        "stream": True,
    }
    prompt_len = len(request["prompt"])
    if schedule_policy == "priority":
        payload["priority"] = prompt_len
    elif schedule_policy == "edf":
        payload["ddl"] = prompt_len * 1.0
    return payload

async def generate_request(prompt_length: int, request_rate: float, num_requests: int):
    for _ in range(num_requests):
        pl = 0
        while pl < 4:
            pl = np.random.poisson(prompt_length)
            pl += np.random.randint(-1, 2)
            pl = max(pl, 4)
        prompt = "x" * pl

        max_tokens = 0
        while max_tokens < 4:
            max_tokens = np.random.poisson(prompt_length)
            max_tokens += np.random.randint(-1, 2)
            max_tokens = max(max_tokens, 4)

        yield {"prompt": prompt, "max_tokens": max_tokens}

        if request_rate != float("inf"):
            interval = np.random.exponential(1.0 / request_rate)
            await asyncio.sleep(interval)

async def send_request(payload):
    api_url = f"http://{HOST}:{PORT}/v1/chat/completions"
    request_start_time = time.perf_counter()
    ttft = 0.0
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(api_url, json=payload) as response:
                if response.status != 200:
                    print(f"Request failed: {response.status}")
                    return
                first_token = False
                async for _ in response.content:
                    if not first_token:
                        ttft = time.perf_counter() - request_start_time
                        first_token = True
                TTFT_LIST.append(ttft)
        except Exception as e:
            print(f"Request failed: {e}")

async def test(prompt_length: int, request_rate: float, num_requests: int, schedule_policy: str):
    global TTFT_LIST
    TTFT_LIST = []
    tasks = []
    start_time = time.perf_counter()
    async for req in generate_request(prompt_length, request_rate, num_requests):
        payload = generate_payload(req, schedule_policy)
        tasks.append(asyncio.create_task(send_request(payload)))
    await asyncio.gather(*tasks)
    total_time = time.perf_counter() - start_time
    throughput = num_requests / total_time if total_time > 0 else 0
    avg_ttft = np.mean(TTFT_LIST) if TTFT_LIST else 0
    return total_time, throughput, avg_ttft

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--schedule-policy", type=str, default="fcfs", choices=["fcfs", "sjf", "priority", "edf"])
    args = parser.parse_args()

    for scenario in LOAD_SCENARIOS:
        print(f"\n=== 运行场景: {scenario['name']} ===")
        total_times = []
        throughputs = []
        avg_ttfts = []
        for i in range(3):
            total_time, throughput, avg_ttft = asyncio.run(test(
                prompt_length=scenario["prompt_length"],
                request_rate=scenario["request_rate"],
                num_requests=scenario["num_requests"],
                schedule_policy=args.schedule_policy
            ))
            total_times.append(total_time)
            throughputs.append(throughput)
            avg_ttfts.append(avg_ttft)
        print(f"  平均总时间: {np.mean(total_times):.2f} s")
        print(f"  平均吞吐: {np.mean(throughputs):.2f} req/s")
        print(f"  平均TTFT: {np.mean(avg_ttfts):.4f} s")