import argparse
import asyncio
import random
import time
from typing import AsyncGenerator, List, Tuple

import aiohttp
import numpy as np
from transformers import AutoTokenizer

# 存储结果：(prompt_len, output_len, ttft(time to first token), latency)
RESULTS: List[Tuple[int, int, float, float]] = []


# 数据生成
def sample_requests(
        request_length: int,
        num_requests: int,
        tokenizer,
) -> List[Tuple[str, int, int]]:
    sampled_requests = []
    for i in range(num_requests):
        # 模拟生成随机长度的字符串
        length = np.random.poisson(request_length)
        request = 'a ' * length

        prompt_token_ids = tokenizer.encode(request)
        prompt_len = len(prompt_token_ids)

        # 模拟预期的输出长度
        output_len = np.random.poisson(request_length)

        # 长度过滤逻辑
        if prompt_len < 4 or output_len < 4:
            continue
        sampled_requests.append((request, prompt_len, output_len))

    return random.sample(sampled_requests, min(len(sampled_requests), num_requests))


async def send_request(
        api_url: str,
        prompt: str,
        prompt_len: int,
        output_len: int,
) -> None:
    request_start_time = time.perf_counter()
    ttft = 0.0

    pload = {
        "model": "./dir",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "n": 1,
        "temperature": 0.1,
        "max_tokens": output_len,
        "stream": True,
    }

    timeout = aiohttp.ClientTimeout(total=3 * 3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        try:
            async with session.post(api_url, json=pload) as response:
                if response.status != 200:
                    error_text = await response.text()
                    print(f"Request failed with status {response.status}: {error_text}")
                    return

                first_token_received = False
                # 遍历流式输出计算 TTFT
                async for line in response.content:
                    if not first_token_received:
                        ttft = time.perf_counter() - request_start_time
                        first_token_received = True

                request_end_time = time.perf_counter()
                latency = request_end_time - request_start_time
                RESULTS.append((prompt_len, output_len, ttft, latency))
        except Exception as e:
            print(f"Request failed: {e}")


# 控制用户的请求频率
async def get_request(
        input_requests: List[Tuple[str, int, int]],
        request_rate: float,
) -> AsyncGenerator[Tuple[str, int, int], None]:
    # 使用指数分布模拟泊松过程的到达间隔
    for request in input_requests:
        yield request
        if request_rate != float("inf"):
            # 泊松到达的间隔时间符合指数分布（两个请求的时间间隔）
            interval = np.random.exponential(1.0 / request_rate)
            await asyncio.sleep(interval)


async def benchmark(
        api_url: str,
        input_requests: List[Tuple[str, int, int]],
        request_rate: float,
) -> None:
    tasks = []
    async for request in get_request(input_requests, request_rate):
        prompt, p_len, o_len = request
        task = asyncio.create_task(send_request(api_url, prompt, p_len, o_len))
        tasks.append(task)
    await asyncio.gather(*tasks)


def main(args):
    print(f"Loading tokenizer from: {args.tokenizer}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=args.trust_remote_code, local_files_only=True)
    except Exception as e:
        print(f"Error loading tokenizer: {e}")
        return

    input_requests = sample_requests(args.dataset, args.num_prompts, tokenizer)
    api_url = f"http://{args.host}:{args.port}/v1/chat/completions"

    print(f"Starting benchmark: {len(input_requests)} requests at rate {args.request_rate}")

    start_time = time.perf_counter()
    asyncio.run(benchmark(api_url, input_requests, args.request_rate))
    end_time = time.perf_counter()

    # 统计数据处理
    total_time = end_time - start_time
    throughput = len(RESULTS) / total_time
    avg_ttft = np.mean([r[2] for r in RESULTS]) if RESULTS else 0
    avg_latency = np.mean([r[3] for r in RESULTS]) if RESULTS else 0

    print("\n" + "=" * 40)
    print(f"Total time: {total_time:.2f} s")
    print(f"Throughput: {throughput:.2f} requests/s")
    print(f"Average TTFT: {avg_ttft:.4f} s")
    print(f"Average Latency: {avg_latency:.4f} s")
    print("=" * 40)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--dataset", type=int, default=32, help="Average prompt length")
    parser.add_argument("--num-prompts", type=int, default=100)
    parser.add_argument("--request-rate", type=float, default=float("inf"))
    parser.add_argument("--tokenizer", type=str, required=True, help="Path to local tokenizer or HF name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--trust-remote-code', action='store_true')
    main(parser.parse_args())
