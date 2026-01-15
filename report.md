# 实时系统与调度大作业
## vllm安装与配置

我们的实验环境是在windows下的wsl环境中以源码形式安装vllm并对其调度方面的源码进行修改并展开相关的benchmark实验，vllm的安装总体分为以下两步：

1. **vllm基本环境的配置**：具体的配置方法如ubuntu系统的安装，cuda的安装以及python环境的搭建可以参考https://zhuanlan.zhihu.com/p/1974777809776968503

2. **以源码的形式安装vllm**：具体的安装方式首先`git clone https://github.com/vllm-project/vllm.git`，在其工作目录下`git checkout v0.8.5`，接着`git clone https://github.com/NVIDIA/cutlass.git`到指定的文件夹下，然后在vllm的工作目录下将我们项目源码的vllm文件夹替换原有的vllm文件夹，并将test.py文件复制到工作目录下，最后在vllm的工作目录分别执行以下命令行等待执行完成即可安装vllm：

   ```bash
   export MAX_JOBS=1
   export VLLM_CUTLASS_SRC_DIR=/home/zbmds/cutlass
   pip install -e .
   ```

3.**下载大模型并运行实验**：首先使用以下指令下载`Qwen/Qwen3-0.6B`模型：

```bash
pip install modelscope -i https://mirrors.aliyun.com/pypi/simple/
modelscope download --model Qwen/Qwen3-0.6B --local_dir ./dir
```

完成上面的操作既将模型安装至工作目录的dir文件夹下。

后续可以根据以下指令来通过vllm部署大模型，其中`--scheduling-policy`可以配置我们模型的调度策略，目前是vllm自带的fcfs，priority以及我们新增的sjf和edf调度算法。

```bash
# Linux/WSL 终端
export VLLM_USE_V1=0
# 后续执行 vLLM 命令即可继承该环境变量
vllm serve ./dir --dtype bfloat16 --gpu-memory-utilization 0.7 --max-model-len 8192 --enforce-eager --host 0.0.0.0 --scheduling-policy fcfs
```

然后我们可以通过以下命令来进行我们的实验（调度策略需要与部署大模型时的调度策略一致）

```bash
python test.py --schedule-policy fcfs
```

## 调度逻辑

vllm调度的基本单位是SequenceGroup，代表用户发起的一个模型推理请求，又因为其包含相同的prompt并且可能需要生成多个输出序列，这些序列共享KV cache，因此必须作为一个整体调度。

vllm的调度器维护着waiting、running和swapped三个Deque：

1.Waiting队列：存放还没有开始运行，只包含prompt的SequenceGroup；

2.Running队列：存放当前正在GPU上进行推理的SequenceGroup；

3.Swapped队列：存放因显存不足被抢占，并且其KV cache已被从显存swap out到CPU Memory的SequenceGroup；

整体调度过程如下：

1.在每个调度周期开始时，scheduler需要确定系统当前的可用资源预算（算budget），包括max_num_batched_tokens和max_num_seqs。然后遍历running队列中的所有SequenceGroup，计算占用的资源，并从budget中扣除，得到还有多少余量资源可用。

2.在尝试分配余量资源前，调度器需要根据预设的调度策略，对waiting、running和swapped队列进行排序。

3.如果swapped队列为空，scheduler会从排序后的waiting队列中按顺序提取新的任务进入running队列（当遇到资源不足或max_num_seqs限制时，直接break，不会跳过当前的任务而去调度下一个）。

4.scheduler继续处理已经在GPU上运行的任务，对running队列中的每个任务，为其生成新的Token分配物理块。如果BlockManager无法分配新的块，会触发抢占机制，将running队列末尾的任务状态改为SWAPPED或WAITING，以释放显存给更高优先级的任务。抢占机制分为recompute和swap两种，前者会回到waiting队列，后者会回到swapped队列。

5.如果没有发生抢占，scheduler最后会尝试处理swapped队列，检查是否有足够的显存将之前swap out的任务重新加载回来。

6.最后scheduler将上述步骤的结果封装为SchedulerOutputs对象返回。

可以观察到，三个队列的任务顺序是调度的核心，因此我们在本次作业中的调度逻辑修改主要集中在流程的第二个步骤。


## 调度算法实现
在本次作业中，我们为vllm增加了最短作业优先（SJF）与最早截止时间（EDF）两种调度算法，并在config.py中增加了策略字段，允许用户在启动时通过参数指定使用调度策略：
```python
    SchedulerPolicy = Literal["fcfs", "priority", "sjf", "edf"]
```
在scheduler.py文件中，使用方法如下：
```python
        policy_name = self.scheduler_config.policy
        if policy_name == "priority":
            sort_key = self._get_priority
        elif policy_name == "sjf":
            sort_key = self._get_sjf_key
        elif policy_name == "edf":
            sort_key = self._get_edf_key
        else:
            sort_key = lambda sg: sg.arrival_time
        # waiting 队列：仅非 FCFS 策略排序
        if policy_name != "fcfs":
            self.waiting = deque(sorted(self.waiting, key=sort_key))
        # running/swapped 队列：所有策略都排序
        self.running = deque(sorted(self.running, key=sort_key))
        self.swapped = deque(sorted(self.swapped, key=sort_key))
```
vllm中的调度策略是基于优先级的，键值排序的具体实现如下：
### SJF
在SJF调度策略下，越短的任务越被优先调度。我们选用了sampling_params中自带的max_tokens字段作为衡量Job长短的指标，若长度相同，则按照到达时间做升序排序：
```python
    def _get_sjf_key(self, seq_group: SequenceGroup) -> Tuple[int, float]:
        if seq_group.sampling_params is None or seq_group.sampling_params.max_tokens is None:
            max_tokens = float('inf')
        else:
            max_tokens = seq_group.sampling_params.max_tokens
        return max_tokens, seq_group.arrival_time
```
### EDF
在EDF调度策略下，距离Deadline越近的Job越被优先调度。然而，在vllm自带的字段中，没有ddl可用于调度。因此我们首先修改了sampling_params.py文件，在class SamplingParams中，增加了ddl字段，使得其能够接收到该字段：
```python
    ddl: Optional[float] = None
    ......
    return SamplingParams(
                ......
                ddl = ddl
            )
```
然后，为了能够使得前端发送请求时可以携带ddl字段并被成功解析，还需要在entrypoints/openai/protocol.py文件中的class ChatCompletionRequest中，增加对ddl字段的支持：
```python
    ddl: Optional[float] = Field(
        default=None
    )
```
此时，在to_sampling_params函数的return中增加ddl字段后，前端发送携带着ddl字段的request时，scheduler可通过sampling_params.ddl获取到ddl字段信息：
```python
    return SamplingParams.from_optional(
        ......
        ddl=self.ddl
    )
```
EDF的排序逻辑如下，因为request传入的ddl是一个相对时间段，因此使用了class SequenceGroup自带的arrival_time字段：
```python
    def _get_edf_key(self, seq_group: SequenceGroup) -> Tuple[float, float]:
        if seq_group.sampling_params.ddl is None:
            ddl = float('inf')
        else:
            ddl = seq_group.sampling_params.ddl + seq_group.arrival_time
        return ddl, seq_group.arrival_time
```
## 测试设计

本章节将详细介绍针对 vllm 推理服务多调度策略的测试设计，包括测试框架的实现思路、各主要函数的设计方式，以及四种负载场景和统计方法的具体说明。

### 1. 测试框架设计

测试框架的核心目标是：**在不同负载场景下，自动化测试多种调度策略下的推理服务性能（吞吐量与TTFT）**，并保证测试的可复现性和灵活性。

#### 主要流程

1. **参数化调度策略与负载场景**：通过命令行参数选择调度策略，预设多种负载场景。
2. **请求生成**：模拟真实用户请求，控制请求频率、数量和prompt长度，采用泊松分布和指数分布建模。
3. **异步并发测试**：利用 `asyncio` 并发发送请求，统计每个请求的首token延迟（TTFT）。
4. **性能统计**：多轮测试后，输出每种场景下的平均总耗时、吞吐量和TTFT。

### 2. 主要函数设计说明

本测试框架的核心函数包括：请求payload生成、异步请求生成、异步发送请求和测试主控。下面分别介绍每个函数的作用，并附上源代码。

#### generate_payload

该函数根据不同的调度策略生成请求payload。对于不同的调度策略，payload中会添加不同的字段：

- **FCFS（先来先服务）/SJF（最短作业优先）**：不需要额外字段。
- **priority（优先级调度）**：添加 `priority` 字段，优先级的设置依据是 prompt 的长度，prompt 越长，priority 值越大， 优先级越低。
- **edf（Earliest Deadline First）**：添加 `ddl` 字段，ddl（deadline）设置为 prompt 长度的浮点数，长度越短，ddl 越小，表示更早的截止时间。

```python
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
        payload["priority"] = prompt_len  # 优先级设置为prompt长度
    elif schedule_policy == "edf":
        payload["ddl"] = prompt_len * 1.0  # ddl设置为prompt长度
    return payload
```

#### generate_request

该异步生成器函数用于异步生成指定数量的请求，每个请求的prompt长度和max_tokens均服从泊松分布，并引入微小扰动，保证最小长度为4。请求间隔服从指数分布（泊松过程），模拟真实用户的到达模式。

```python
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
```

#### send_request

该异步函数负责发送单个请求，统计从发送到收到首个token的延迟（TTFT）。采用aiohttp异步流式读取响应，首个token到达即记录TTFT。

```python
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
```

#### test

该异步函数是测试主控函数，在指定负载参数和调度策略下，批量生成并并发发送请求，统计总耗时、吞吐量和平均TTFT。每轮测试独立统计，便于后续多轮取平均。

```python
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
```

### 3. 负载场景设计

为全面评估调度策略在不同压力下的表现，设计了四种典型负载场景，覆盖短/长prompt与低/高请求频率的组合：

| 场景名称         | prompt长度 | 请求频率 (req/s) | 请求总数 |
|------------------|------------|------------------|----------|
| 低频率短prompt   | 10         | 10                | 2000       |
| 高频率短prompt   | 10         | 1000              | 2000      |
| 低频率长prompt   | 100        | 10                | 2000       |
| 高频率长prompt   | 100        | 100               | 2000      |

- **prompt长度**：控制生成句子的平均长度，分别为10和100，模拟不同复杂度的输入。
- **请求频率**：分别为10 req/s（低）和100 req/s（中） 和1000 req/s（高），覆盖不同负载场景。
- **请求总数**： 统一为2000次，保证测试统计的充分性。

### 4. 统计方法说明

- **吞吐量（Throughput）**：指单位时间内服务完成的请求数，计算方法为  
  `吞吐量 = 请求总数 / 总耗时`  
  在每轮测试结束后，统计所有请求完成所用的总时间，并用请求总数除以总时间得到吞吐量。

- **TTFT（Time to First Token）**：指每个请求从发送到收到首个token的延迟。每个请求的TTFT会被记录到 `TTFT_LIST`，测试结束后计算所有请求TTFT的平均值，作为该场景下的平均TTFT。

- **多轮统计**：每个负载场景和调度策略组合会重复测试多轮（如3轮），最终输出各项指标的平均值，以减少偶然波动带来的影响。

### 5. 总结

本测试框架通过异步并发、泊松分布建模和参数化设计，能够灵活、自动化地评估vllm多调度策略在不同负载下的性能表现。负载场景设计兼顾了实际应用的多样性和极端情况，统计方法科学，为后续性能分析和调度策略优劣比较提供了坚实基础。

## 测试结果

##### 各调度算法性能

| 调度算法 | 模拟场景   | 总执行时间（s） | 平均吞吐量（r/s） | TTFT（s） |
| -------- | ---------- | --------------- | ----------------- | --------- |
| FCFS     | 稀疏短对话 | 207.02          | 9.66              | 0.0367    |
|          | 稀疏长对话 | 202.85          | 9.86              | 0.0437    |
|          | 密集短对话 | 13.02           | 153.59            | 4.6999    |
|          | 密集长对话 | 101.03          | 19.80             | 33.9302   |
| PRIORITY | 稀疏短对话 | 207.01          | 9.66              | 0.0358    |
|          | 稀疏长对话 | 203.05          | 9.85              | 0.0442    |
|          | 密集短对话 | 12.57           | 159.15            | 4.5017    |
|          | 密集长对话 | 107.40          | 18.62             | 35.9010   |
| SJF      | 稀疏短对话 | 207.01          | 9.66              | 0.0351    |
|          | 稀疏长对话 | 202.88          | 9.86              | 0.0428    |
|          | 密集短对话 | 11.98           | 167.18            | 4.1564    |
|          | 密集长对话 | 101.04          | 19.79             | 32.3019   |
| EDF      | 稀疏短对话 | 207.00          | 9.66              | 0.0364    |
|          | 稀疏长对话 | 202.83          | 9.86              | 0.0440    |
|          | 密集短对话 | 12.61           | 158.64            | 4.5785    |
|          | 密集长对话 | 102.76          | 19.46             | 34.5837   |

**结果分析**

通过对同一种调度方式的不同场景和对比和分析，可以得出以下通用结论：

- 一般来说，随着输入的prompt的长度的显著提高，请求负载增加，网络需要处理的token数量显著增加，整体请求时延会显著增加，进而吞吐量来说短对话的吞吐量显著高于长对话。但是在稀疏对话场景下，由于低资源竞争特性，模型处理完一个请求后有足够的空闲时间处理下一个请求，本身每个请求被执行处理到完成的时间花费较少，随着时间跨度拉长（总请求数多），在稀疏场景下长对话和短对话总的执行时间差异不大，所以此时执行时间和吞吐量的差异较小；而在密集高频的场景下，存在严重的资源竞争，长prompt的模型prefill耗时这些劣势被显著放大，导致总执行时间大幅度增加，吞吐量大幅下降。最后对于所有长对话而言，TTFT普遍大于短对话，这是因为长prompt无论是prefill阶段还是模型推理阶段理论上都普遍更加耗时。
- 随着请求频率的增加，服务器短单位时间内需要处理的请求数量增加，吞吐量显著增加，我们的总请求数量时一个固定值，显然增加请求频率会降低总执行与等待时间。密集场景下，大量请求会在短时间内涌入 vLLM 服务，可能导致队列拥堵—— 后到的请求需要等待前面数个请求的 Prefill 完成，这部分排队等待时间会直接计入 TTFT；而稀疏对话的请求间隔较大，GPU 有足够的空闲时间处理单个请求的 Prefill，几乎没有排队等待耗时，因此TTFT指标普遍小于密集场景。

不同调度算法的对比与分析：

我们以FCFS调度算法（先来先服务）为我们对比的基准算法，实现简单符合我们的常规直觉。

我们首先来说明SJF调度算法，在该算法中，我们会倾向于优先调用长度偏小的请求，在稀疏的场景下资源竞争没有那么激烈，所谓的“短对话请求优先”不具备明显优势“，总体上与FCFS调度算法差异不大。在密集场景下，我们的长对话与短对话的prompt的长度来自于一个泊松分布，泊松分布理论上的取值大部分分布在 `[λ-3√λ, λ+3√λ]` 上（λ是平均取值），我们短对话均值是10，整体在[1，19],长对话是100，整体在[70,130],在短对话的情况小不同长度的prompt的差异明显（最大的与最小的差了18倍），而在长对话下不同长度的prompt的差异就没有那么明显（最大的与最小的还没有差过1倍），所以在密集短对话场景下，可以看到SJF相比于FCFS调度算法的吞吐量还是有所提升，时延有所下降。但是在密集长对话场景中，由于不同长度prompt之间的差异没有那么显著，加上长prompt需要prefill和推理的时间带来的时间开销往往也不能忽视，另外FCFS的waiting队列在处理新到达的请求时会直接添加到队列尾部，省去了SJF根据长度来排序的这个过程，时间开销在这一方面甚至还有所降低，所以整体上在密集长对话场景下两者的吞吐和时延差异不大。但是无论在哪种对话场景下，显然SJF优先处理短对话的算法让更少的对话被等待，所以它们的TTFT也优于FCFS。

在PRIORITY调度算法中，对于每个请求我们的优先级设置关系是越长的prompt设置更低的优先级，总体上的优先级原则与SJF一致，所以与上面SJF的分析一致，在稀疏场景下差异不大，在密集短对话场景下吞吐量有所提升，时延有所下降，而在密集长对话场景下与FCFS相比没有优势且可能因为额外的waiting队列的排序开销吞吐量不如FCFS。PRIORITY调度算法的priority的设置相对主观，如果不能清晰辨认每个请求间的优先级，效果可能会远不如基准的FCFS调度算法。

在EDF调度算法中，我们倾向于优先调度绝对ddl偏小的请求，我们的ddl设置是prompt越短相对ddl设置越短，请求越优先，总体上而言也是优先偏向于调用长度偏小的请求，所以结论与上面两者基本一致。稀疏场景与SJF类似，”特殊“的请求不具备显著优势，差异不大。密集场景下短对话效果优于FCFS（理由与SJF一样），长对话与FCFS基本持平，与上面一致，EDF引入的对waiting队列的额外排序开销可能造成了整体调度性能的下降。

其实就总体而言，四种调度算法不同场景下有所差异，但也没有那么的显著。由于我们主机硬件资源的限制，将请求频率过高时wsl内存占用显著提高，所有请求的处理时间被无限拉长甚至系统崩溃，我们很难再去进一步量化密集场景。同时Qwen/Qwen3-0.6B的单个序列最大长度在实验中设置为了8192，所以我们的prompt长度也不能无限增大。

