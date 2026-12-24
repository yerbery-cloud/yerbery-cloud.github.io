---
title: Enter AI Serving
subtitle: Orca, Distserve, vlllm, sglang
date: 2026-12-24 14:00:00

categories:
  - 学习

tags:
  - AI Serving
  - AI Infra
  - Efficient AI


mathjax: true


---
## 0. Introduction

### 0.1 什么是 AI Serving

一个模型在完成训练后，想要真正投入使用，还需要经历部署、推理和服务化等过程。我们将模型接收输入并生成输出的过程称为 **Inference（推理）**，而 **Serving（服务化）** 则是在此基础上，进一步解决如何利用有限的计算资源，持续、稳定且高效地处理来自不同用户的请求。

以 ChatGPT 为例，当我们向模型提出一个问题时，后台不仅需要完成模型本身的推理计算，还需要考虑大量并发请求的调度、GPU 显存的分配、中间计算结果的存储与复用，以及如何控制用户等待的时间。这些问题并不直接涉及模型本身的智能水平，却很大程度上决定了模型在实际应用中的性能和运行成本。

简单来说，Inference 更关注模型如何完成一次计算，而 Serving 更关注如何将大量这样的计算组织成一个高效的服务系统。
### 0.2 为什么需要 Serving Framework

LLM推理并非简单的API调用，不同的用户请求有不同的到达时间和延迟，同时GPU的计算能力、显存容量也是有限的，一个合理的Framework设计可以更好的解决资源浪费、资源利用率低等问题。

另外，LLM自回归生成机制自身也包含一些结构和特性上的问题，例如模型需要逐个生成 Token，推理过程中产生的 KV Cache 会随着序列长度不断增长，而处理输入和生成输出的两个阶段——Prefill 和 Decode，也具有不同的计算与访存特性。

设计Framework需要主要面对的问题：
① Request scheduling: To arrange the order of different requests in order to enhance GPU utilization.  **请求调度**
② Memory Management: To allocate continuously expanding KV Cache, so that finite memory could accomodate more requests. **显存管理**
③ Resource Allocation: To allocate hardware resources according to traits of different inference sections **资源分配**
④ Cache Reuse: To reuse completed calculation and avoid repetitive consumption **缓存复用**
⑤ Performance Optimization: To keep a balance in latency, throughput, resource utilization and service cost. **性能优化**

为了解决这些问题，研究者和工程师开发了专门面向 LLM 推理服务的 Serving Framework，例如 vLLM 和 SGLang。它们在模型与底层硬件之间提供了一套运行时系统（Runtime System），负责组织请求、调度计算、管理显存和缓存，并通过各种优化机制提高整体服务效率。
### 0.3 学习路线与参考资料
本文将从 LLM 推理的基础知识入手，逐步学习 AI Serving 中具有代表性的系统设计与优化方法，并通过四篇经典论文建立对现代 Serving Framework 的整体认识。

首先，从 **LLM Inference Fundamentals** 开始，理解 Transformer 的推理过程、GPU 的计算与存储特性、Prefill 和 Decode、KV Cache 以及常见的推理性能评价指标。这些知识是理解后续系统设计的基础。

随后，从请求调度的角度出发，学习 **Orca**。由于不同请求的输出长度不同，传统的 Static Batching 容易造成 GPU 资源浪费。Orca 通过 Iteration-level Scheduling，使系统能够在每轮生成迭代之间动态调整正在执行的请求，为后来的 Continuous Batching 奠定了基础。

当系统能够同时处理更多请求时，KV Cache 所带来的显存压力也会随之增加。**vLLM** 借鉴操作系统中的分页思想，提出 PagedAttention，通过动态、非连续的内存块分配管理 KV Cache，减少显存浪费，提高系统能够支持的并发请求数量。

除了请求调度与显存管理，Prefill 和 Decode 两个阶段之间的资源干扰也是影响 Serving 性能的重要因素。**DistServe** 从两个阶段不同的计算特性出发，提出 Prefill-Decode Disaggregation，将它们分配到不同的计算资源上进行独立调度和配置，以提高满足延迟约束的有效吞吐量（Goodput）。

另一方面，在多轮对话和复杂的 LLM 应用中，不同请求之间往往存在大量相同的输入前缀。**SGLang** 提出的 RadixAttention 利用 Radix Tree 管理和复用这些前缀对应的 KV Cache，从而减少重复的 Prefill 计算，并提高结构化 LLM 程序的执行效率。

在此基础上，后续还将学习 SGLang 的源码及 **KVFlow**。KVFlow 将研究对象进一步扩展至 Agent Workflow，尝试利用工作流中任务之间的依赖关系和未来执行信息，优化 KV Cache 的管理、淘汰与预取。

| 论文        | 主要研究问题                 | 核心机制                       |
| --------- | ---------------------- | -------------------------- |
| Orca      | 请求调度与 GPU 利用率          | Iteration-level Scheduling |
| vLLM      | KV Cache 与显存管理         | PagedAttention             |
| DistServe | Prefill 与 Decode 的资源干扰 | P/D Disaggregation         |
| SGLang    | 结构化执行与前缀缓存复用           | RadixAttention             |
| KVFlow    | Agent Workflow 中的缓存管理  | Workflow-aware Caching     |

贯穿本文的一个研究思路是：**理解 AI 模型及其工作负载的特性，发现现有系统设计与实际需求之间的不匹配，再利用计算机系统的思想解决这些问题。**

本文不仅希望整理相关论文的核心知识，也希望通过公式推导、系统架构分析、源码阅读和实验验证，逐渐建立对 AI Serving 的独立理解，为后续深入学习 AI Systems 和开展相关研究打下基础。

### References

- [Fast & Efficient LLM Inference with vLLM — DeepLearning.AI & Red Hat](https://www.deeplearning.ai/courses/fast-and-efficient-llm-inference-with-vllm/)
    
- [Orca: A Distributed Serving System for Transformer-Based Generative Models — OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)
    
- [Efficient Memory Management for Large Language Model Serving with PagedAttention — SOSP 2023](https://arxiv.org/abs/2309.06180)
    
- [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving — OSDI 2024](https://arxiv.org/abs/2401.09670)
    
- [SGLang: Efficient Execution of Structured Language Model Programs — NeurIPS 2024](https://arxiv.org/abs/2312.07104)
## 1. LLM Inference Fundamentals


本章以 DeepLearning.AI × Red Hat 的 *Fast & Efficient LLM Inference with vLLM* 为学习主线，补充 Transformer 推理、GPU 性能分析、Serving 机制与实验评价的必要知识。主要讨论使用标准因果注意力的 decoder-only LLM。

### 1.1 LLM 自回归推理过程


一次在线 LLM 推理涉及三个主要层次：

- **Model**：如 Qwen，定义网络架构及参数，负责计算下一个 Token 的分布。

- **Inference Server**：如 vLLM，负责接收请求、调度、显存管理、模型执行及输出。

- **Hardware Accelerator**：通常是 GPU，负责实际的数值计算与数据搬运。

  

自回归生成（Autoregressive Generation）是指模型根据已有上下文预测下一个 Token，再将新 Token 加入上下文，重复上述过程，直到满足终止条件。标准逐 Token 解码每生成一个新 Token 通常需要一次新的前向传播；Speculative Decoding 是后续会接触的例外。

  

```text

Prompt → Tokenizer → Token IDs → Embedding

       → Transformer Blocks × N → LM Head → Logits → Sampling

       → Next Token → 下一轮生成

```

  

Tokenizer 将文本转换为离散 Token ID；Token Embedding 将 ID 映射为高维向量。Transformer Block 通常包含 Self-Attention、Feed-Forward Network（FFN）、Normalization、Residual Connection 等。位置编码（如 RoPE）帮助模型区分序列位置。

  

#### Self-Attention

  

Self-Attention 使 Token 之间发生信息交互。Q（Query）表示当前 Token 用于查询的特征，K（Key）表示供匹配的特征，V（Value）表示被加权聚合的内容。Q/K/V 由输入经过线性投影得到，O Projection 将各注意力头的结果映射回隐藏表示空间。


$$

\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}+M\right)V

$$

  
其中 $M$ 为 Causal Mask，阻止当前位置关注未来 Token。$QK^T$ 得到匹配分数，Softmax 将其归一化为注意力权重，再对 V 加权求和。Q/K/V/O Projection 是线性层，但 Self-Attention 整体不是线性层。
#### Feed-Forward Network

FFN 独立地对每个 Token 的表示进行非线性变换。以 Qwen、Llama 常见的 SwiGLU 结构为例（以列向量记法）：


$$

\operatorname{FFN}(x)=W_{down}[\operatorname{SiLU}(W_{gate}x)\odot (W_{up}x)]

$$

  

Attention 负责位置间的信息交互，FFN 负责进一步变换每个位置的表示。最终 LM Head 将隐藏表示映射为词表维度的 Logits，再通过 Greedy Decoding 或 Sampling 等策略选出下一个 Token。

  

### 1.2 GPU Architecture & Memory

  

GPU 适合大规模并行计算。神经网络包含大量矩阵乘法及逐元素运算，许多操作可并行执行。GPU 性能应从三个方面理解：

  

| 指标 | 单位 | 含义 |
| --- | --- | --- |
| Compute | FLOPS | 每秒可完成的浮点运算 |
| Memory Bandwidth | GB/s | 每秒可传输的数据量 |
| Memory Capacity | GB | 可容纳的数据总量 |
  

#### GPU Memory Hierarchy

  

- CPU DRAM：主机内存，通常容量较大，经 PCIe 等互连访问 GPU。

- GPU VRAM：HBM 或 GDDR 等显存，存放模型权重、KV Cache、激活与运行时数据。

- GPU On-chip Memory：L2 Cache、Shared Memory、Registers 等，通常更快但容量更小；SRAM 是存储而非矩阵乘法计算单元。

- Tensor Cores / CUDA Cores：负责实际计算，Tensor Cores 专门加速支持的数据类型和形状的矩阵乘加。


模型权重通常在服务启动时加载到显存。在执行 Kernel 时，权重、激活和 KV Cache 的所需数据在存储层次间搬运并参与计算。优化可以从减少数据搬运、提高数据复用、优化 Kernel、改善显存管理等方面入手。

#### Arithmetic Intensity & Roofline Model


算术强度衡量每搬运一个字节能够执行多少浮点运算：

  

$$

AI=\frac{FLOPs}{Bytes}

$$

理想 Roofline 上限：
  

$$

P\le\min(P_{peak}, BW\times AI)

$$

当 $AI<P_{peak}/BW$ 时，理论上更容易受带宽限制；反之更容易受算力限制。实际性能还取决于 Kernel、并行度、访存模式等。例：100 TFLOPS、1 TB/s 的理想 GPU 平衡点为 100 FLOP/Byte；AI 为 20 时理论上限为 20 TFLOPS。

### 1.3 Prefill and Decode

  

**Prefill（预填充）**：一次处理 Prompt 中多个输入 Token，执行 Q/K/V 投影、因果注意力和 FFN，并在每一层保存各位置的 K/V。标准生成流程可根据最后一个输入位置的 Logits 采样出首个输出 Token。较长 Prompt 的 Prefill 通常具有较高并行度和权重复用率，常呈 compute-bound 特征，但并非绝对。它是影响 TTFT 的主要计算阶段之一。

  

**Decode（解码）**：首 Token 生成后，标准解码每轮对每个请求输入一个新 Token，计算其 Q/K/V，将 K/V 追加到历史缓存，用当前 Q 查询历史和当前 K/V，然后生成下一个 Token。低 Batch Size 的 Decode 通常需要为较少的 Token 访问大量权重及历史 KV，算术强度较低，容易 memory bandwidth-bound。TPOT、ITL 和输出吞吐量是重要指标。

  

| 对比 | Prefill | Decode |
|---|---|---|
| 每请求每轮处理 | 多个 Prompt Token | 通常一个新 Token |
| 并行性 | Prompt 位置可并行计算 | 跨生成步骤存在自回归依赖 |
| 常见瓶颈 | 计算 | 访存带宽 |
| 主要延迟指标 | TTFT（亦受排队、网络等影响） | TPOT / ITL |
| 优化方向 | Prefix Caching、Chunked Prefill、Attention Kernel | Batching、量化、KV 管理、Speculative Decoding |

Chunked Prefill 将长 Prompt 的计算拆分成块，方便与 Decode 交错调度，但可能带来额外调度开销或延长 TTFT。P/D Disaggregation 将两阶段放在不同资源池，减轻相互干扰并分别配置资源，但会引入 KV 传输、排队与资源分配问题，不一定需要不同型号的 GPU。

### 1.4 KV Cache
KV Cache 是一种以存储换计算的推理机制。在标准因果注意力中，历史 Token 的 K/V 不受未来 Token 影响，因此可以保存每一层历史位置的 K/V。后续每轮只需计算新位置的 Q/K/V，读取历史 K/V 并追加新 K/V。

不缓存历史 Q，因为后续生成只需要当前 Token 的 Q 查询历史 K，再聚合对应的 V。忽略固定维度，单步全序列注意力从无缓存时重新计算的 $O(n^2)$ 降到增量注意力的 $O(n)$，但整个生成过程仍需要累加各轮计算量，并非整体变成线性。标准全注意力 KV Cache 随上下文长度线性增长；滑动窗口等架构存在例外。

#### KV Cache Memory

对于层数、KV Head 数量及 Head Dimension 一致的标准 Transformer，未压缩、无共享情况下的总理论缓存大小为：

$$

M_{KV}=2L H_{KV}d_h b\sum_{i=1}^{B}S_i

$$

其中 2 代表 K 和 V，$L$ 为层数，$H_{KV}$ 为 KV Head 数量，$d_h$ 为 Head Dimension，$b$ 为每元素字节数，$S_i$ 为第 i 个请求已缓存的序列长度。若所有请求等长，则 $\sum S_i=B\times S$。

例如 32 层、8 KV Heads、128 Head Dimension、BF16（2 bytes）模型：每 Token 需要 128 KiB；4096 Token 单请求需要 512 MiB；16 个这样的请求需要 8 GiB。此计算不包括权重、激活、元数据、分配开销与共享前缀，也不表示单个 GPU 必然承担全部缓存。

  

#### MHA / GQA / MQA

- MHA（Multi-Head Attention）：每个 Q Head 对应独立的 K/V Head。

- GQA（Grouped-Query Attention）：若干 Q Head 共享一组 K/V Head。

- MQA（Multi-Query Attention）：所有 Q Head 共享一组 K/V Head。

减少 KV Head 可降低 KV Cache 容量和带宽需求；质量影响取决于训练、架构及任务，不能保证无损。

### 1.5 Model Optimization

模型优化的目标是在满足质量约束的条件下，减少模型计算、存储或数据传输成本。

#### Quantization（量化）

量化使用更低精度表示权重、激活或 KV Cache。常见数据类型包括 FP32、FP16、BF16、FP8、INT8、INT4。BF16 与 FP16 都是 16 bit，但指数和尾数位数不同，数值范围与精度不同。

以简化的对称均匀整数量化为例：

  

$$

q=\operatorname{clip}(\operatorname{round}(x/s),q_{min},q_{max}),\quad \hat{x}=sq

$$

  

$s$ 为 Scale。将浮点值映射至有限整数表示会产生量化误差。实际方法可能采用分组 Scale、Zero Point、校准等。

  

| 量化对象 | 作用 | 注意点 |
|---|---|---|
| Weight-only（如 W4A16） | 减少权重存储和读取量 | 激活仍为 16 bit；反量化及 Kernel 支持影响速度 |
| Weight & Activation（如 W8A8） | 降低权重与激活的数据开销，可能加速矩阵乘法 | 依赖硬件及 Kernel；需控制量化误差 |
| KV Cache Quantization | 减少 KV Cache 容量及相关访存 | 与权重量化独立，可能影响长上下文质量 |

  

7B 模型的理想权重大小约为 FP16 14 GB、INT8 7 GB、INT4 3.5 GB（十进制），不含运行时内存和量化元数据。4 bit 权重不意味着显存整体缩小四倍，也不保证推理速度提高四倍。需结合 Roofline、Kernel 与质量测试分析。

PTQ（Post-Training Quantization）在训练后压缩模型，通常不需要完整重新训练；QAT（Quantization-Aware Training）在训练或微调时模拟量化误差，提高模型对低精度的适应性。课程涉及 LLM Compressor 进行模型压缩。

  

#### 其他优化概览


- FlashAttention：采用分块等方法减少 Attention 中间数据的显存读写；不等同于 KV Cache。

- Speculative Decoding：由较轻量的 Draft 机制提出多个候选 Token，再由目标模型验证；收益取决于接受率及验证开销。采用正确的验证算法时可保持目标分布。

- Model Parallelism：如 Tensor Parallelism、Pipeline Parallelism，将模型计算或存储分布至多个设备；代价是设备间通信。


### 1.6 LLM Serving Framework

Serving Framework 并不主要改变模型参数，而是组织模型的执行过程。在典型系统中，请求经 API 前端、Tokenizer、等待队列进入 Scheduler，随后进行显存分配、缓存匹配、模型执行、采样以及流式返回。真实框架的模块和调用次序因版本而异。

  

```text

Client → API Server / Tokenizer → Waiting Queue

                                      ↓

                                 Scheduler

                                      ↕

                           KV Cache / Memory Manager

                                      ↓

                             Model Runner / GPU

                                      ↓

                             Sampling / Streaming

```

  

#### Static Batching & Continuous Batching

Static Batching 将一批请求一起执行；若请求生成长度不同，短请求完成后，整批未结束前可能无法让新请求占用腾出的槽位。Continuous Batching（Orca 的 Iteration-level Scheduling 思想）允许在生成迭代之间更新 Batch，完成的请求退出，新的请求在资源允许时进入，提高 GPU 利用率。更多并发会增加 KV Cache 占用，且高负载可能恶化排队和单请求延迟。


#### PagedAttention

  

借鉴分页思想，将每个请求的逻辑 KV 序列划分为固定大小的 Block，按需映射至不要求连续的物理存储块，从而降低大块预分配和碎片带来的浪费。仍可能存在最后一个 Block 的内部碎片及管理开销。它主要解决 KV Cache 如何存储和分配的问题。

#### Prefix Caching

在模型、位置及其他影响计算的条件兼容时，具有相同 Token 前缀的请求可以复用已有前缀 KV Cache，从而避免该部分的重复 Prefill 计算。它主要降低 Prefill 开销和 TTFT，不会直接消除后续 Decode 对历史上下文的注意力访问。SGLang 的 RadixAttention 使用 Radix Tree 组织共享前缀。

  
#### 三种Cache 技术 Summary


| 机制 | 解决的问题 |
|---|---|
| KV Cache | 单次自回归生成中如何避免历史 K/V 重算 |
| PagedAttention | 如何高效存储、分配和管理 KV Cache |
| Prefix Caching | 如何跨请求复用共享前缀对应的 KV Cache |

后续将通过 Orca、vLLM、DistServe 和 SGLang 四篇论文进一步学习 Scheduling、Memory Management、Resource Disaggregation 和 Prefix Reuse。


### 1.7 Benchmarking & Evaluation


Serving 系统的评价不仅关注生成速度，也需要考虑并发负载、响应质量、资源利用率与成本。
  

#### Latency Metric
  

设请求发出时间为 $t_0$，首 Token 到达时间为 $t_1$，最后一个 Token 到达时间为 $t_N$，输出 Token 数为 $N$：

  

$$

TTFT=t_1-t_0

$$

$$

ITL_i=t_i-t_{i-1},\quad i\ge2

$$

$$

TPOT=\frac{t_N-t_1}{N-1},\quad N>1

$$

$$

E2E\ Latency=t_N-t_0=TTFT+(N-1)TPOT

$$

TTFT 含排队、网络和服务端前后处理等开销；不等于纯 Prefill 时间。TPOT 是单请求首 Token 之后的平均每 Token 时间。ITL 表示连续 Token 到达间隔；实际流式系统一次可能返回多个 Token，测量口径需注明。

#### Throughput, Concurrency & Goodput

- Request Throughput：单位时间完成的请求数量，req/s。

- Output Token Throughput：单位时间所有请求生成的输出 Token 总数，tok/s。

- Total Token Throughput：输入与输出 Token 数之和除以测量时长；应与输出吞吐量区分。

- Request Rate：客户端发送请求的速率；不等于成功完成的速率。

- Concurrency：同时处于处理或等待状态的请求数量（以具体测试口径为准）。

- Goodput：满足指定 SLO（如 TTFT 与 TPOT 上限）的成功请求数量除以测量时长，具体也可按 GPU 等资源归一化。

SLO（Service Level Objective）描述服务性能目标，例如 TTFT 不超过 500 ms、TPOT 不超过 50 ms。若某系统完成 100 req/s，但仅 60% 达标，则按该口径 Goodput 为 60 req/s。

P50 是中位数，P95/P99 表示相应分位数，用于观察 Tail Latency。

#### Benchmark 方法


- Performance Benchmark：使用 GuideLLM 或 `vllm bench serve` 等工具测试不同请求速率、输入长度、输出长度及并发条件下的延迟和吞吐。

- Quality Evaluation：使用 lm-eval 等工具评估模型任务表现；Perplexity（PPL）可用于比较相同语料、Tokenizer 和评估设置下的语言模型预测质量，但不能代替完整任务评测。

  

$$

PPL=\exp\left(-\frac{1}{T}\sum_{i=1}^{T}\log p(x_i\mid x_{<i})\right)

$$

比较优化前后系统时，应控制模型、硬件、框架版本、输入输出长度、请求到达分布、采样设置、缓存冷暖状态及测量时长等因素。记录错误率、重复实验结果、平均值与分位数；如果比较量化模型，还应报告质量变化。不能只用单一 Batch Size 或平均吞吐量判断 Serving 系统的整体优劣。


### 1.8 Summary & Research Insights

#### 1. 模型计算：从 Transformer 到自回归生成

LLM 的推理本质上是不断进行 Forward Pass，并根据当前上下文预测下一个 Token。输入文本经过 Token Embedding 转化为向量，再通过多层 Transformer Block，其中 Self-Attention 负责不同 Token 之间的信息交互，FFN 负责对各个 Token 的表示进行进一步变换，最终由 LM Head 得到下一个 Token 的概率分布。由于自回归生成中后一个 Token 依赖于前一个 Token 的生成结果，输出序列无法像输入序列一样完全并行处理。这种天然的计算依赖关系，是理解 LLM 推理性能瓶颈的起点。

#### 2. 硬件瓶颈：从 GPU Architecture 到 Prefill & Decode

GPU 的性能主要受到计算能力（FLOPS）、显存带宽（Memory Bandwidth）和显存容量（Memory Capacity）的限制。Arithmetic Intensity 衡量单位数据搬运量所对应的计算量，而 Roofline Model 则帮助我们判断计算任务主要受到算力还是带宽的限制。Prefill 阶段可以同时处理大量输入 Token，通过矩阵乘法充分复用模型权重，因此通常具有较高的算术强度，更容易受到计算能力的限制；Decode 阶段每个请求每轮只处理一个新 Token，却仍然需要访问大量模型权重和历史 KV Cache，因此在低并发时更容易受到显存带宽的限制。两个阶段的性能特性不同，共享 GPU 时又可能相互干扰，这便引出了 Prefill-Decode Disaggregation 的研究思路。

#### 3. 缓存机制：从 KV Cache 到显存管理与计算复用

由于 Causal Attention 的特性，历史 Token 的 K、V 不会因未来 Token 的生成而改变，因此可以通过 KV Cache 保存历史计算结果，将单步标准注意力计算的序列长度复杂度从 $O(n^2)$ 降低至 $O(n)$。但这种以空间换时间的机制也带来了新的问题：KV Cache 随上下文长度和并发请求数增长，不仅占用大量显存，还增加了 Decode 阶段的访存开销。于是，GQA 和 MQA 通过减少 KV Head 数量来降低缓存需求，KV Cache Quantization 通过降低存储精度来压缩缓存，PagedAttention 通过动态分页减少显存分配浪费，而 Prefix Caching 则通过跨请求复用相同前缀的 KV Cache 来避免重复的 Prefill 计算。它们分别从缓存大小、存储管理和计算复用三个层面改善 KV Cache 的使用效率。

#### 4. 模型优化：从数值精度到计算与访存成本

模型权重、中间激活以及 KV Cache 都需要占用存储空间，并在推理过程中进行数据搬运和计算。Quantization 通过降低这些数据的表示精度，减少存储容量和数据传输需求，因此对于 Memory-bound 的推理任务尤其具有价值。但低精度表示可能引入数值误差，反量化过程也可能带来额外的计算开销，因此模型压缩比例并不等于实际推理加速比例。除此之外，FlashAttention 通过优化 Attention 的数据访问方式减少 HBM 读写，Speculative Decoding 则尝试通过候选 Token 的生成与并行验证，减少昂贵的目标模型串行解码轮次。这些优化虽然针对不同的计算环节，但其共同目的都是减少不必要的计算或数据搬运，在模型质量与推理效率之间取得平衡。

#### 5. 系统调度：从单请求推理到多请求 Serving

前面的优化主要帮助我们理解如何降低模型推理的资源消耗，而 Serving Framework 则进一步考虑如何组织大量并发请求。传统 Static Batching 无法及时利用提前完成的请求所释放的执行槽位，因此 Continuous Batching 通过在每轮迭代之间动态调整 Batch，减少 GPU 空闲时间，并使多个请求能够共同复用模型权重，提高算术强度和整体吞吐量。然而，更大的并发数量也意味着更多的 KV Cache 和更复杂的资源竞争，因此 Scheduler 必须与 Cache Manager 协同工作，在计算资源、显存容量、请求优先级和延迟要求之间作出权衡。vLLM 和 SGLang 等 Serving Framework 正是通过整合请求调度、显存管理、缓存复用和模型执行等机制，将单次模型推理转化为能够持续处理并发请求的高效服务系统。

#### 6. 性能评估：从局部优化到整体系统收益

任何推理优化最终都需要通过实验验证其实际价值。对于单个用户，TTFT 衡量等待首个 Token 的时间，ITL 和 TPOT 衡量后续 Token 的生成速度，E2E Latency 则反映完成整个请求所需的时间；对于整个服务系统，Throughput 衡量单位时间内完成的工作量，而 Goodput 进一步衡量满足 SLO 的有效请求数量或服务能力。由于提高并发和资源利用率可能带来排队延迟、尾延迟以及显存压力，因此不能仅凭单一指标判断系统设计的优劣。在 Benchmark 中，需要结合实际 Workload，控制模型、硬件、输入输出长度、请求到达率和缓存状态等实验变量，同时评估性能、模型质量和资源消耗，从而判断优化是否真正解决了目标场景中的性能瓶颈。

#### 7. Overall Research Logic

从模型自身的自回归计算特性出发，可以发现 LLM 推理存在计算依赖、数据搬运和动态显存占用等问题；而当研究对象从单个请求扩展到大量并发请求时，这些问题又进一步演化为请求调度、显存分配、资源竞争和缓存复用等系统问题。AI Serving Research 的核心，便是理解这些问题产生的根本原因，针对特定 Workload 设计更合理的系统机制，并通过可控实验验证其性能收益及适用边界。

#### References

  

- [DeepLearning.AI × Red Hat — vLLM 课程官方介绍](https://vllm.ai/blog/2026-06-03-deeplearning-ai-vllm-course)

- [Red Hat — Optimize, Deploy and Benchmark LLMs](https://developers.redhat.com/blog/2026/06/03/learn-optimize-deploy-and-benchmark-llms-vllm-new-free-course)

- [Hugging Face Transformers — Cache Explanation](https://huggingface.co/docs/transformers/main/cache_explanation)

- [vLLM — Automatic Prefix Caching](https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/)

- [vLLM — Benchmark CLI](https://docs.vllm.ai/en/v0.32.0/benchmarking/cli/)

- [Orca — OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu)

- [vLLM — PagedAttention](https://arxiv.org/abs/2309.06180)

- [DistServe](https://arxiv.org/abs/2401.09670)

- [SGLang](https://arxiv.org/abs/2312.07104)

## 2. Orca — Request Scheduling

### 2.1 Background & Motivation

2022 年前后，要把 GPT-3 这样的大模型做成在线服务，常见的搭法是两层：上层是 NVIDIA Triton 这样的**推理服务系统**，负责接请求、排队、把若干请求凑成一批；下层是 FasterTransformer 这样的**执行引擎**，负责在 GPU 上真正把模型算一遍。这套分工原本是为图像分类、BERT 这类“一个请求只要把模型跑一遍”的任务设计的。生成式模型不一样：它每次只吐出一个 token，一个请求要把模型反复跑几十到几百遍才能结束，而且每个请求要跑多少遍事先不知道。于是，同一批里先生成完的请求只能陪着最长的请求一起跑完才能返回，批开始之后才到的新请求只能干等整批结束。

Orca 的核心想法是把调度的粒度从“一个请求”缩小到“模型的一次前向计算”（论文叫一次**迭代**）：调度器每次只让引擎跑一次迭代，跑完立刻收回控制权，生成完的请求马上返回，新到的请求下一次迭代就能加入。这就是**迭代级调度**（iteration-level scheduling），今天大家更常叫它**连续批处理**（continuous batching）。为了让进度各不相同的请求真的能放进同一批一起算，论文又提出**选择性批处理**（selective batching）：线性层这类逐个 token 计算的算子把所有请求的 token 摊平成一个大矩阵一起算，只有注意力按请求拆开分别算。作者在这两个想法之上做了一个能跨多台机器运行千亿参数模型的系统，在 GPT-3 175B 上，延迟相同时吞吐量是 FasterTransformer 的 36.9 倍。

今天几乎所有主流推理引擎都以连续批处理为基础，所以这篇论文是读 vLLM、Sarathi-Serve、DistServe 等后续工作的起点。
### 2.2 传统 Batching 存在的问题

对 ResNet 或 BERT 这样的模型，一个请求只需要把模型跑一遍，服务系统把一批请求交给引擎、引擎算完交回，一来一回就结束了。GPT 这类自回归生成模型则不同：它每跑一遍只产出一个 token，这个 token 要作为下一遍的输入，所以一个请求要生成多少个 token，就得把模型跑多少遍。论文把这叫**多迭代特性**（multi-iteration characteristic）。

问题出在两层之间的接口上。当时的服务系统把“一批请求”整个交给引擎，引擎要把批里所有请求都生成完，才一次性把结果交回。由于不同请求需要的迭代次数不同，这带来两个后果：

- **先完成的请求不能返回。** 批里某个请求已经生成了结束符，但只要批里还有请求没结束，它的结果就交不回服务系统，客户端只能干等，延迟被白白拉长。
- **后到达的请求不能加入。** 批一旦交给引擎，中途新来的请求只能在队列里等这一整批全部结束，排队时间可能非常长。

而按迭代调度后，同一批里的请求进度各不相同，有的刚到、要处理整段输入，有的已经生成了几十个 token。Transformer 的注意力算子要求批里每个请求的张量形状一致，进度不同的请求凑不成一个规整的批。作者的办法是**选择性批处理**：只对一部分算子拼批，注意力按请求拆开单独算。作者观察到，不给注意力拼批对效率影响很小，因为注意力本身没有模型参数，拼批本来也省不下读参数的开销。
### 2.3 Iteration-level Scheduling

ORCA 把 serving 系统与引擎的交互从“批粒度”降到“迭代粒度”。每个迭代循环做三件事：

1. **选**：调度器从请求池中选择本轮要跑的请求；
2. **跑**：引擎对这批请求只执行一次模型迭代；
3. **收**：调度器收回该迭代产出的输出 token。

完成请求被请求池移除、端点立刻发响应；新请求在下一迭代即可被选中。调度器从“发号施令后不管”变成“每步都在场”。

核心伪代码 (参考AI Infra Guide)：
``` Python

n_scheduled ← 0; n_rsrv ← 0
while true:
    batch, n_rsrv ← Select(request_pool, n_rsrv)      # 每迭代重新选一批
    调度 engine 对 batch 执行模型的一次迭代
    for req in batch:
        req.state ← RUNNING; n_scheduled += 1
        if n_scheduled = n_workers:                   # pipeline 关键:攒满 n_workers 批才等返回
            wait for return of a scheduled batch
            for req in returned batch:
                req.state ← INCREMENT
                if finished(req): n_rsrv -= req.max_tokens; n_scheduled -= 1

def Select(pool, n_rsrv):
    batch ← {}
    pool ← {req ∈ pool | req.state ≠ RUNNING}
    SortByArrivalTime(pool)                           # iteration-level FCFS
    for req in pool:
        if batch.size() = max_bs: break
        if req.state = INITIATION:                    # 首次调度的请求预留 K/V
            new_n_rsrv ← n_rsrv + req.max_tokens
            if new_n_rsrv > n_slots: break            # 内存约束
            n_rsrv ← new_n_rsrv
        batch ← batch ∪ {req}
    return batch, n_rsrv
```

对比 FasterTransformer 的做法：它按**最大序列长度(2048)** 为每个请求预分配 K/V 内存，固定预分配导致 13B 模型 batch ≥ 8、101B 模型 batch ≥ 16 即 OOM。

ORCA 按每请求 max_tokens 单独分配，避免这种冗余（具体算法和实现见 2.5）

### 2.4 Selective Batching

选择性批处理的想法是：不必把模型里所有算子都改成批量形式，只对其中能批量化的那些算子拼批。上面三种情况的共同点是张量形状不规则，没法堆成一个大张量送进批量算子。但并非所有算子都在乎形状不规则。第 2.2 节说过，线性层、LayerNorm、Add、GeLU 都是逐 token 计算的，不需要区分 token 属于哪个请求。所以可以干脆去掉批这一维：把所有请求的 token 摊平，按顺序堆成一个形状为 $【∑_𝑖𝐿_𝑖,𝐻】$的二维张量。例如图 4 里 x3 和 x4 的输入 $[2,H]$、$[3,H]$ 可以拼成 $[5,𝐻]$，直接送进所有非注意力算子。

![](/attachment/3c64e4a0e4015a2fcc910925912f6d1a.png)

注意力则需要“请求”这个概念，因为它只能在同一个请求的 token 之间计算，通常用 cuBLAS 的批量矩阵乘来实现。所以选择性批处理在注意力前插入一个 Split 操作，把摊平的张量按请求拆开，对每个请求单独做注意力；注意力的输出再用一个 Merge 操作拼回摊平的张量，后面的算子又可以批量计算了。论文把这概括为：注意力按请求拆开，其余算子按 token 而不是按请求来拼批。

![](/attachment/855c36ae541db17104008994dd8a33ee.png)

为了让增量阶段的请求能用上之前迭代算出的 key 和 value，Orca 用一个 **Attention K/V 管理器**（Attention K/V manager）按请求分别保存它们，直到调度器明确通知“这个请求结束了，可以删掉”为止。x1 做注意力时，从管理器取出 x11、x12、x13 的 key 和 value，再加上 Split 给出的当前 token x14 的 query、key、value，计算当前 token 与之前所有 token 的注意力；x2 同理，只是历史里只有 x21 一份。

**为什么拆开注意力几乎不吃亏？** 
批处理之所以能提高吞吐量，主要靠“参数读一次，给很多请求用”。线性层的权重矩阵很大，7 个 token 一起乘，权重只从显存读一次；如果分 7 次乘，就要读 7 次。所以线性层一定要拼批。注意力则没有参数：x1 的注意力只读 x1 自己的 key、value，x2 只读 x2 自己的，两个请求之间没有任何共享的数据。无论把它们放在一次批量调用里，还是分开调用，需要从显存读的数据总量完全一样。拼批对注意力来说只能省下一点启动内核的开销、提高一点并行度，而 Orca 在实现时还用内核融合把这部分也找了回来（第 5 节）。所以，把拼批的好处集中在带参数的算子上，就能拿到批处理的大部分收益，同时允许批里请求的进度各不相同。
### 2.5 System Design

当模型参数多到一张 GPU 放不下时，就要把参数和对应的计算拆到多张 GPU 上。论文用的两种拆法都来自训练系统（Megatron-LM、Mesh-TensorFlow）：

- **层内并行**（intra-layer parallelism，今天通常叫**张量并行**）：把每一层里的矩阵乘（线性层和注意力）按行或列切开，分给多张 GPU 各算一部分，每层算完后用 all-reduce 之类的集合通信把各自的部分结果合起来。它的通信很频繁（每层都要通信），所以一般放在同一台机器内、用 NVLink 这样的高速互连。
- 
- **层间并行**（inter-layer parallelism，今天通常叫**流水线并行**）：把连续的若干层整块分给一张 GPU（或一组 GPU），数据算完前几层后，把中间激活发给负责后几层的 GPU。它只在分区边界通信一次，通信量小，适合跨机器。Orca 给每个层间分区分配相同数量的 Transformer 层。

![](/attachment/7ff0ffb0c947288b3685a5a0f45a6894.png)

原文图 7 画出了 Orca 执行引擎的分布式结构。引擎由一个**引擎主进程**（engine master）和若干个 **worker 进程**组成。每个 worker 负责一个层间分区，不同的 worker 可以在不同的机器上；每个 worker 里有一个**控制器**（controller）和若干个 CPU 线程，每个线程专门控制一张 GPU，线程数等于层内并行的份数。

一次迭代在引擎里是这样执行的：

1. 调度器让引擎在某一批请求上跑一次迭代，引擎主进程把这批请求的信息转给第一个 worker。信息包括两部分：这次迭代的 token，以及一条**控制消息**。控制消息里有批里各请求的编号、增量阶段请求当前处理到第几个 token、初始阶段请求有几个输入 token。
2. 第一个 worker 的控制器把这些信息交给它的各个 GPU 控制线程；每个线程解析信息，向自己的 GPU 发出相应的内核。例如注意力内核会根据请求编号和当前 token 的位置，找到 K/V 管理器里这个请求历史 key、value 所在的显存地址。
3. 与此同时，控制器**不等**这些内核在 GPU 上执行完，就把控制消息转发给下一个 worker 的控制器。
4. 最后一个 worker 的控制器和前面不同：它要等自己发出的内核全部执行完（即与 GPU 同步），才能取出每个请求的输出 token，交回引擎主进程。

> **先补一点背景：CPU 和 GPU 之间的“同步”为什么贵。**

*CPU 给 GPU 发内核是异步的：CPU 把一个个内核放进 GPU 的执行队列后就可以去干别的，GPU 按顺序执行。只要 CPU 发得比 GPU 算得快，GPU 就一直有活干。但如果 CPU 需要读取某个 GPU 上算出来的值（比如一个数据放在 GPU 显存里的控制信息），它就必须等 GPU 把排在前面的内核全部执行完、再把数据拷回来，这叫一次**同步**。同步期间 CPU 不能继续发内核，同步结束后 GPU 又可能要等 CPU 发下一批内核，两边轮流空等。每次迭代都同步一次，这些空隙累积起来就很可观。*

为了尽量减少这种同步，Orca 把**控制消息和张量数据分开走两条通道**。作者观察到，FasterTransformer 和 Megatron-LM 等已有的分布式推理系统通过 NCCL（GPU 之间的通信库）交换控制消息（批大小、序列长度、某个请求是否结束等元数据），而 NCCL 的数据在 GPU 显存里，CPU 要用这些控制信息就得和 GPU 同步。这种交换每次迭代都会发生，开销不可忽视。Orca 则只用 NCCL 交换 GPU 产生、GPU 消费的中间张量（数据面），控制消息和 token 则在引擎主进程和各 worker 控制器之间用不经过 GPU 的通道（例如 gRPC）传递（控制面）。

#### Orca Scheduling

有了选择性批处理，引擎可以把**任意**一组请求放在一起算，调度器选请求时就有了很大的自由。剩下的问题是每次迭代具体选哪些。Orca 的调度器用了一个简单的原则：不改变客户端请求的处理顺序，先到的先处理。论文把它定义为**迭代级的先来先服务**（iteration-level FCFS）：对请求池里的任意两个请求，如果 $x_i$​ 比  $x_j$​ 先到，那么 $x_i$​ 跑过的迭代次数必须不少于 $x_j$​。注意，这并不意味着先到的一定先结束：后到的请求如果需要的迭代少，完全可能更早返回。

除了顺序，调度器还要考虑两个因素。

**第一，批变大的收益递减。** 批越大吞吐量越高，但每次迭代也越慢，延迟随之上升；而且批大到一定程度后，吞吐量的增长越来越小。所以和其他服务系统一样，Orca 设了一个**批大小上限**（max batch size，下文记作 `max_bs`）：一个批里最多放多少个请求。运维人员可以调这个参数，在满足延迟要求的前提下尽量提高吞吐量。

**第二，显存有限。** 中间结果的缓冲区可以在不同算子之间复用，这是 FasterTransformer、TensorRT 等系统常用的技巧，Orca 也用了。但 K/V 管理器里存放 key 和 value 的缓冲区不一样：它们要等调度器通知“这个请求结束了”才能回收。如果实现得太天真，调度器可能陷入**死锁**：显存里已经没有空间存放下一个 token 的 key 和 value，于是请求池里没有任何一个请求能再跑一次迭代；而没有请求能跑完，也就没有显存能被释放。


Orca 的做法是：一个请求**第一次被调度时**，就按它的 `max_tokens` 一次性为它预留足够的 K/V 空间。`max_tokens` 是每个请求自带的选项，表示这个请求处理完后最多会有多少个 token（输入加输出）。论文把“存放一个 token 的 key 和 value 所需的显存”叫一个**槽位**（slot），`n_slots` 是分给 K/V 管理器的显存一共有多少个槽位，`n_rsrv` 是当前已经预留出去的槽位数。只要预留成功，因为请求的 token 数不可能超过 `max_tokens`，就能保证它从开始到结束都有地方存新的 key 和 value，死锁不会发生。

论文还指出，`n_slots` 不像 `max_bs` 那样需要做实验权衡：给定模型规格（隐藏维度、层数等）和两种并行的份数，Orca 的显存占用主要取决于 `n_slots`，所以运维人员只要在显存允许的范围内把它设到最大即可。

原文的 Algorithm 1 把这些规则写成了伪代码。请求有三种状态：**INITIATION**（还没被调度过）、**RUNNING**（正在引擎里跑）、**INCREMENT**（跑完一次迭代回来了，等下一次）。主循环和选批函数 `Select` 简单来说是这样的：

1. **选批**：从请求池里取出所有当前**不在引擎里跑**的请求，按到达时间从早到晚排序，依次考虑。批里已经有 `max_bs` 个请求就停止。
2. 如果正在考虑的请求还没被调度过（INITIATION），先看 `n_rsrv`加上它的 `max_tokens` 是否超过 `n_slots`：超过就**停止选批**（不是跳过它去看下一个）；不超过就记下预留，把它放进批里。处在 INCREMENT 状态的请求已经预留过了，直接放进批里。
3. **发出**：让引擎在选出的批上跑一次迭代，批里的请求都标为 RUNNING，在途批数加一。
4. **等待**：只有当在途批数等于 worker 数（`n_workers`）时，才等待其中一批返回（这一点和流水线有关，见第 4.3 节）。返回的请求标为 INCREMENT；其中已经结束的请求释放它的 `max_tokens` 个槽位；在途批数减一。然后回到第 1 步。

#### 流水线并行切批的问题

Algorithm 1 里“在途批数达到 worker 数才等待”这一条，是为了让层间并行的多个 worker 形成流水线。调度器发出一批后不急着等它返回，而是接着选下一批、再发出，直到引擎里同时有 `n_workers` 个批在跑。这样每个 worker 手里随时都有一个批在算，不会闲着。

原文图 8a 用 3 个 worker、`max_bs` = 2 举例，请求按 A、B、C、D、E、F 的顺序到达。调度器先选出最早的 A、B 组成批 AB 发出，由 Worker 1、2、3 依次处理；它不等 AB 返回，又发出 CD 和 EF。AB 返回后，A、B 又是池里最早到达的请求，于是再次被选中、发出，如此循环。

当时的服务系统和执行引擎（例如 Triton 加 FasterTransformer）做不到这一点：按请求调度意味着当前这批没结束之前，Triton 不能把下一个请求 C 交给 FasterTransformer。为了让多个层间分区形成流水线，FasterTransformer 只能把一批请求再切成若干**微批**（microbatch，GPipe 的做法），让各分区在不同微批上交错执行（原文图 8b 把批 AB 切成微批 A 和 B）。这带来一个两难：每个分区一次只能批量处理一个微批，微批比原来的批小，批处理的收益就变小了；可如果微批开得太大、数量少于分区数，流水线里又会出现空闲的**气泡**。FasterTransformer 必须在“批处理效率”和“流水线效率”之间取舍，Orca 因为本来就按迭代调度、可以直接塞进别的请求组成的批，不需要切微批，也就没有这个取舍。

### 2.6 Kernel Experiment and achieving

>**先补一点背景：内核、线程块和内核融合。**

*在 GPU 上，每个计算操作都要以一个**内核**（kernel）的形式启动。一个内核由许多 **线程块** （thread block）组成，GPU 把这些线程块分派到各个计算单元上并行执行。每启动一个内核都有固定的开销，而且一个内核如果只有很少几个线程块，GPU 的大部分计算单元会闲着。把几个连续的小操作合并成一个内核一次做完，叫**内核融合**：既省下了多次启动的开销，也省掉了中间结果在显存里写进写出。*

和其他训练、推理系统一样，Orca 为 LayerNorm、注意力和 GeLU 实现了融合内核。例如注意力的三步——query 和 key 的点积、softmax、对 value 的加权平均——被融合进一个 CUDA 内核。

Orca 还往前多走了一步：把 Split 之后各个请求的注意力内核也融合在一起，做法很直接，**就是把不同请求的内核的线程块全部拼进同一个内核里一起启动**。这样一来，同一个内核里的线程块处理的张量形状不同，执行时间也不同。CUDA 编程的常规建议是避免这样做，因为形状不一的线程块会让负载不均衡；但作者发现这种融合是划算的：它减少了内核启动的开销，也让 GPU 更满。

这个做法值得多看一眼，因为它就是后来“一个内核处理一个批里长短不一的请求”的雏形。vLLM 的 PagedAttention 内核、FlashAttention 的变长（varlen）接口、FlashInfer 等，都是在一个内核里按请求划分线程块，各自读各自的 KV。
### 2.7 Discussion

可以把 Orca 的系统逻辑收束为一条**从矛盾到执行**的链条：

**根本矛盾**（自回归多迭代 × 静态批处理刚性）  
↓  
**时间解耦**：迭代级调度——每步都能换人  
↓  
**空间解耦**：选择性批处理——不同形状的人也能同坐（非注意力拼接批处理，注意力按请求拆分—合并）  
↓  
**状态支撑**：KV Manager——成员流动，状态不丢（保守预留保证前进）  
↓  
**执行基座**：分布式并行（TP/PP + 控制/数据通道分离）——让流动的批次在切分模型上（多卡）不空转  
↓  
**落地层**：内核融合——拆分/合并/逐请求注意力在 GPU 上高效兑现

与后续工作的关系和该论文的重要性：

#### 保留的部分

**迭代级调度几乎原样成了行业标准，选择性批处理的思想也被保留下来**

- vLLM、SGLang、TensorRT-LLM、Hugging Face 的 TGI 等主流引擎都以它为基础调度方式
- TensorRT-LLM 的文档写明，in-flight batching 要求输入张量是“打包的”、没有填充，初始阶段的序列和生成阶段的序列可以在同一批里处理，这就是选择性批处理里 $[∑_iL_i,H]$ 的做法。

#### 被改掉的部分

**K/V 显存管理。** Orca 一接纳请求就按 `max_tokens` 预留连续的 K/V 空间，并靠这一点避免死锁。vLLM 把 KV 缓存切成固定大小的块、按需分配，显存不够时再用换出或重算把请求请出去，从而不必预留；它在论文里把 Orca 作为主要对照，并认为两者是互补关系：正是 Orca 让同时在跑的请求变多，显存管理才成了新的瓶颈。

**一次迭代的大小。** Orca 的批大小上限按请求数计，新请求的整段输入和其他请求的单个生成 token 混在同一次迭代里，这一步可能很长，正在生成的请求都会卡住。早期的 vLLM 为了吞吐优先做新请求的初始阶段（初始阶段和增量阶段分开成不同的迭代），同样有卡顿。**Sarathi-Serve**  把长输入切成等大的块，每次迭代先放所有生成 token、再按 token 预算捎带一块输入，同时解决了卡顿和流水线气泡

**两个阶段放在同一组 GPU 上。** 初始阶段吃算力、增量阶段吃显存带宽，放在同一批 GPU 上会互相干扰，也没法分别选并行方式。**DistServe、Mooncake** 等干脆把两个阶段放到不同的 GPU 上（PD分离）

**调度策略。** Orca 只做不抢占的先来先服务；后来的引擎普遍支持抢占，也出现了优先级、公平性、前缀缓存感知（SGLang 的 RadixAttention）等更复杂的调度策略。

## 3. vLLM — PagedAttention 

主要参考：[ Research Atlas](https://suckl.github.io/research-atlas/papers/vllm.html)

### 3.1 Background & Motivation

KV 缓存有两个让人头疼的特点。第一，它很大：一个请求可以占到上 GB。第二，它的大小一直在变：请求每多生成一个 token，KV 缓存就长一点；请求结束时，它就整个被释放。而一个请求最终会生成多长，开始时谁也不知道。

![](/attachment/139eb01d1c6f3aa30e64f9968bda2d54.png)

左图是 OPT-13B 在 A100-40GB 上运行时显存的分配：参数占 26 GB（约 65%），KV 缓存占 30% 以上，剩下一小块给计算时的临时数据。右图上半部分的横轴是批大小（同时处理的请求数），纵轴是占用的显存：现有系统（橙色）的显存占用随批大小飞快上涨，批开到 8 左右就碰到了 40 GB 的上限；vLLM（蓝色）涨得慢得多，能开到约 40。下半部分是对应的吞吐量：现有系统停在批大小 8 时的水平，vLLM 随着批变大继续上升。这张图就是整篇论文的结论缩影：同样的显存，管理得好，就能放下几倍的请求。

论文实测，在现有系统里，KV 缓存占用的显存中只有 20.4%–38.2% 真正存了数据，其余都浪费了。

除了浪费，还有一个问题：很多场景下不同的输出其实可以共用一部分 KV 缓存。比如让模型针对同一个问题给出 3 个不同的回答，这 3 个回答前面的问题部分是完全一样的，KV 缓存本来只需要存一份。但在“每个请求独占一整段连续显存”的做法下，没法让两个请求指向同一段数据，只能各存各的。
### 3.2 KV Cache 与显存碎片

**先算一下 KV 缓存有多大。** 每生成一个 token，模型的每一层都要存下它的一个 key 向量和一个 value 向量。以 OPT-13B 为例：
![](/attachment/56e7ca1d67e3900195734ebffdd660d2.png)

也就是说，一个 token 的 KV 缓存要 800 KB。OPT 最长能处理 2048 个 token，一个请求写满时 KV 缓存就是 1.6 GB。

更麻烦的是，显存涨得比算力慢。论文举了个例子：从 A100 到 H100，计算能力提高了两倍多，显存最大却还是 80 GB。模型越来越大、算力越来越强，KV 缓存占用的显存只会越来越成为瓶颈。

除了大，KV 缓存还有三个特点，让内存管理更难：

- **能被共享。** 有些解码方式会针对同一个输入生成多个输出。比如代码补全常常一次给出几个候选（并行采样），输入部分的 KV 缓存就可以让几个候选共用一份；论文的实验里，这部分占全部 KV 缓存的约 12%。束搜索（§4.4 会解释）能共享的部分更多，最多能省下 55% 的显存。但共享的模式会随着生成过程不断变化。

- **长度事先未知。** 输入有长有短，输出更是要等生成结束才知道多长。系统必须能随时给请求追加空间。

- **可能突然不够用。** 既然长度不可预测，就可能出现显存被占满、某个请求再也追加不了空间的情况。这时系统得把一些请求暂时“请出去”，比如把它们的 KV 缓存删掉，或者搬到别的地方。

用住酒店的方式理解3种浪费：

- **预留**：一个团说最多来 2048 人，酒店就先把 2048 间连着的房锁给它；客人是陆陆续续到的，这些房间最终可能会住上人，但在住上之前，别的团也不能用。论文特别指出，预留的空间就算最终被用上，在请求的整个生命周期里一直占着，本可以先拿去服务别的请求。

- **内部碎片**：这个团最后只来了 300 人，剩下的 1748 间房从头到尾都空着。更糟的是，直到这个团退房，酒店才知道到底空了多少。

- **外部碎片**：一段段整排分配下来，走廊上会留下一些零散的空房间，每一处都凑不够下一个团需要的整排，于是永远也分不出去。这部分在请求开始之前就已经注定浪费。

操作系统里有一个对付碎片的经典办法：**内存紧缩**（compaction），也就是把分散的已用空间挪到一起，腾出整块的空地。但 KV 缓存动辄几十 GB，推理服务又对延迟很敏感，频繁地挪动这么大的数据不现实。而且就算挪了，每个请求独占一整段连续空间的做法，仍然让不同请求之间没办法共享同一份 KV 缓存。要同时解决浪费和共享两个问题，得换一种根本不要求连续存放的做法。

### 3.3 PagedAttention

> 前置知识：Page, virtual memory, (Attention 公式)

操作系统同时运行很多程序，每个程序都觉得自己拥有一大段从 0 开始的、连续的内存地址，这叫**虚拟内存**。实际上，物理内存被切成很多大小相同的小块，叫**页**（常见大小 4 KB）。程序眼里连续的地址，被一页一页地映射到物理内存里任意位置的页上；记录“程序的第几页对应物理内存的第几页”的表叫**页表**。

这样做有三个好处，后面 vLLM 都会用到：

- **按需分配**：程序声明要一大段内存时，操作系统并不马上给它全部的物理页，而是等它真正用到某一页时才分配。
- **不怕碎片**：所有页一样大，任何一个空闲的物理页都能分给任何程序，不存在“空地太零碎、凑不出一整段”的问题。
- **可以共享**：两个程序的页表可以指向同一个物理页。比如一个程序用 `fork` 复制出一个子程序时，操作系统并不真的复制内存，而是让父子两个程序的页表都指向同一批物理页，并给每个物理页记一个**引用计数**（有几个程序在用它）。只有当其中一个要修改某一页时，才把那一页复制一份给它单独改，这叫**写时复制**（copy-on-write）。

要把 KV 缓存切块分散存放，首先得解决一个问题：原来的注意力计算内核假设一个请求的所有 key 和 value 都连续地排在一起，按偏移量直接读。如果它们被切成小块散落在显存各处，原来的内核就读不对了。**PagedAttention** 就是一个能处理这种布局的注意力算法。

具体做法是：把每个请求的 KV 缓存按每 B 个 token 切成一块（B叫块大小，vLLM 默认取 16）。第 1 到第 B 个 token 的 key 放在第 0 块，第B+1 到第 2B 个放在第 1 块，依此类推，value 也一样。计算第 i 个 token 的注意力时，内核拿着这个请求的块表，一块一块地去取：

1. 取出第 0 块的 B 个 key，和当前 token 的 query 分别算出相似度分数；
2. 取出第 1 块，同样算出 B 个分数……直到最后一块；
3. 把所有块的分数放在一起做 softmax，得到权重；
4. 再一块一块地取出 value，按权重加权求和，得到输出。

写成公式，就是把注意力公式里的“逐个 token”换成“逐块”：

$$
A_{ij} = \frac{\exp(q_i^\top K_j / \sqrt{d})}{\sum_{t=1}^{\lceil i/B \rceil} \exp(q_i^\top K_t \mathbf{1} / \sqrt{d})}, \quad o_i = \sum_{j=1}^{\lceil i/B \rceil} V_j A_{ij}^\top
$$

注意力公式：

$$
a_{ij} = \frac{\exp(q_i^\top k_j / \sqrt{d})}{\sum_{t=1}^{i} \exp(q_i^\top k_t / \sqrt{d})}, \quad o_i = \sum_{j=1}^{i} v_j a_{ij}
$$

$$
\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V
$$

![](/attachment/fb0fa934a19f897a9fcf7bdfa35abac5.png)

PagedAttention 改变的只是“去哪里读数据”，不改变“算什么”，所以对模型的输出没有任何影响，也不需要重新训练模型。

### 3.4 Block Table & Memory Management

有了能读分散数据的注意力内核，剩下的就是怎么管理这些块。这部分几乎是虚拟内存的一一对应：

- 每个请求看到的是一串**逻辑块**，从左往右依次填满。最后一个逻辑块通常没填满，空着的位置留给接下来生成的 token。
- 每张 GPU 上的**块引擎**在启动时就申请好一大片显存，把它切成许多大小相同的**物理块**。
- **块表**记录每个逻辑块对应哪个物理块，以及这个块里已经填了几个 token。

逻辑块和物理块分开之后，一个请求的 KV 缓存就可以边生成边长，每次只在需要时才多要一个物理块，不必为还没生成的内容提前预留空间。这一下就消除了上一节说的大部分浪费：没有按最大长度划出的大段空间，就没有内部碎片和长期占着的预留；所有物理块一样大，任何空闲块都能给任何请求用，也就没有外部碎片。唯一可能浪费的，是每个请求最后一块里还没填满的几个位置，最多 B−1 个。
### 3.5 KV Cache Sharing

前面讲的是最简单的情况：一个输入生成一个输出。实际应用里还有几种更复杂的生成方式，它们恰好都有大量可以共享的 KV 缓存。有了块表，共享就和操作系统里两个程序共享物理页一样自然。

#### Applications of other decoding scenarios

**并行采样（Parallel sampling）** 代码补全工具常常针对同一段代码给出好几个候选，让用户挑一个。这几个候选的输入完全相同，所以输入部分的 KV 缓存只需要存一份：几个候选的块表都指向同一组物理块，每个物理块记录被几个候选引用着。直到某个候选要往一个被共享的块里写新内容时，才把这一块复制一份给它单独写。

![](/attachment/de88bd66e644f68303185625e431b201.png)

**原文图 8。** 两个候选 A1、A2 共享同一个输入，它们的逻辑块 0 和 1 都指向物理块 7 和 1，所以这两个物理块的引用计数都是 2。生成阶段两个候选开始写不同的内容，这时触发写时复制，见下面的分步说明。

写时复制的过程是这样的。输入 “Four score and seven years ago our” 占了两块，第二块（物理块 1）里还剩一个空位。A1 先生成了一个词，要写进这个空位，但 vLLM 发现物理块 1 的引用计数是 2，说明 A2 也在用它，直接写会把 A2 的数据改坏。于是 vLLM 新分配物理块 3，把物理块 1 的内容复制过去，让 A1 写在物理块 3 里，并把物理块 1 的引用计数减成 1。轮到 A2 写时，物理块 1 的引用计数已经是 1，说明只有它自己在用，就直接写进去，不再复制。总的来说，几个候选之间共享了输入的绝大部分 KV 缓存，只有最后那个没填满的块需要复制一次。输入越长，省得越多。

**束搜索（Beam search）** 机器翻译等任务常用束搜索来找出最可能的几个完整输出。它的做法是：每一步都保留目前概率最高的 k 个候选句子（k 叫束宽），把每个候选往后接上所有可能的词，算出概率，再从这些扩展出来的句子里挑出新的前 k 个。候选之间往往共享一长段前缀，而且随着生成的推进，有的候选被淘汰，有的分叉出新候选，共享关系像一棵不断生长、不断剪枝的树。

![](/attachment/28d5c71f7c5ee74453e9f694c4e00a20.png)

图例说明：束宽 k=4 的例子。虚线之前，四个候选都共享第 0 块（输入）；候选 3 从第 1 块开始和其他候选分开；候选 0–2 共享前 3 块，在第 4 块才分开。虚线之后，新的前 4 名都来自候选 1 和 2，于是原来的候选 0 和 3 被淘汰，它们独占的块引用计数降到 0，立即被释放（图中的块 2、4、5、8）

**在束搜索上的优化：** 以前的系统要为每个候选保存一份完整的 KV 缓存。候选之间切换时，比如淘汰候选 3、让它接着候选 2 的内容往下生成，就得把候选 2 的大段 KV 缓存整个复制过去。在 vLLM 里，这只是让块表指向同一批物理块，最多复制一块。

**共享前缀。** 很多应用会在用户输入前面拼上一段固定的说明，比如任务描述加几个示例（常叫系统提示词）。所有请求的这一段都一样。服务方可以预先算好这段内容的 KV 缓存，存在一组物理块里；新请求来了，直接让它的块表指向这些块，只需要计算用户自己输入的那部分。这和操作系统让多个程序共享同一个动态链接库是一个道理。最后一块同样标记为写时复制。

![](/attachment/ef31f4317d9e55021cb19c8f101042b5.png)

机器翻译的例子。所有请求都以同一段“任务说明 + 翻译示例”开头（共享前缀），后面才是各自要翻译的句子。共享前缀的 KV 只存一份。

**混合解码。** 因为所有的共享关系都藏在块表这一层，注意力内核只看到“每个序列对应的一串物理块编号”，并不关心哪些块是共享的。于是用普通采样、并行采样、束搜索的请求可以放进同一个批里一起算。以前的系统很难做到这一点，因为不同解码方式的内存布局不一样。

#### 调度与抢占的解决

按需分配带来一个新问题：既然开始时不为请求预留全部空间，就可能出现某个请求需要新块、显存里却已经没有空闲块的情况。这时必须让一些请求暂时让出它们的块。vLLM 要回答三个问题：

- **让谁出去？** vLLM 按先来先服务（FCFS）处理请求，所以需要让位时，先请出**最晚到达**的请求。这样能保证先到的请求不会一直被插队、饿着。
- **让出多少？** 一个请求要计算下一步，它的全部 KV 块都必须在显存里，缺一块都算不了。所以 vLLM 对一个请求的块“要么全部移走，要么一块不动”（全有或全无）。另外，像束搜索的几个候选这种彼此共享块的序列被当成一组，总是一起调度、一起被请出。
- **之后怎么恢复？** 有两种办法，见下面的示意图。

![](/attachment/923d6a0d48c385352565ea4bee1d8046.png)


**换出**就是操作系统常用的 swap：把被请出请求的 KV 块拷贝到 CPU 内存里存着，等它重新被调度时再拷回 GPU。为此 vLLM 在 CPU 内存里也管理着一批物理块。被换出的块数不会超过 GPU 上 KV 块的总数，所以 CPU 内存里需要的空间也有上限。

**重计算**是操作系统做不到、LLM 推理才有的办法：干脆把 KV 缓存删掉，等请求重新被调度时，把“原来的输入 + 已经生成的那些词”拼起来，当作一个新的输入一次性算一遍，就能把 KV 缓存全部恢复。因为这一次是像处理输入那样所有位置同时算（§2.2 的第一个阶段），比当初一个词一个词地生成要快得多。

（2.2的第一个阶段：**处理用户的输入（prompt）。** 用户输入了 n 个词，这些词全部已知，所以模型可以一次性把它们同时算完：算出每个词在每一层的 key 和 value，并预测出第一个输出词。这种“一大批数据同时算”的计算是矩阵乘矩阵，正好是 GPU 最擅长的，算力能用得很满。）
### 3.6 Achieving

> **背景：GPU 内核、内核启动开销和访存合并。**

在 GPU 上，每一个计算操作（比如一次矩阵乘、一次拷贝）都要以一个“内核”（kernel）的形式被启动。每启动一次内核，都有一点固定的开销。如果一个操作被拆成很多个小内核依次启动，这些开销加起来就很可观。把几个连续的小操作合并成一个内核一次做完，叫**内核融合**。

GPU 上的线程是以 32 个为一组（称为一个 **warp**）一起执行的。如果同一个 warp 里的 32 个线程读的是显存里挨在一起的地址，硬件就能把它们合并成少数几次大的读取，速度很快，这叫**合并访存**；如果地址分散，就得拆成很多次小读取，速度会慢很多。


分页带来的新的访存方式，是现有内核没有为之优化过的，所以作者写了三个融合内核：

- **写入融合。** 每一层新算出来的 KV 缓存，要先按块切开、重新排成便于按块读取的内存布局，再写到块表指定的物理块里。这三步合并成一个内核一次完成，省掉多次启动的开销。

- **读取与注意力融合。** 作者在 FasterTransformer 的注意力内核基础上修改，让它边按块表取块边做注意力计算，而不是先把分散的块拼成一整段再算。每个块交给一个 warp 去读，保证每次读取的地址是连续的（合并访存）。这个内核还支持同一个批里不同请求的长度各不相同。

- **拷贝融合。** 写时复制会产生很多零散的小块拷贝，每个都单独启动一次拷贝操作太慢，于是把它们合在一个内核里批量完成。

在接口层面，vLLM 把各种解码方式都归结成对“序列”的三种操作：**fork**（从一个已有的序列分出一个新序列，新序列共享原序列的所有块），**append**（给序列追加一个新生成的 token），**free**（删除一个序列，释放它独占的块）。

#### Page 的开销

![](/attachment/d6589a7bcdf09169d41592f9e681cd52.png)

**注意力内核的开销。** PagedAttention 的内核要多做几件事：查块表、执行额外的分支判断、处理同一批里长短不一的序列。所以单看注意力这一个操作，它比高度优化的 FasterTransformer 慢 20%–26%。但注意力只是整个模型计算的一部分，而 vLLM 能把批开大好几倍，端到端的吞吐量仍然大幅领先。这正说明了 vLLM 的取舍：用一点单次计算的速度，换显存的利用率。

**块大小怎么选。** 块太小，每次读的数据太少，GPU 的并行能力用不满；块太大，每个请求最后一块里空着的位置变多（内部碎片又回来了），能和别的请求整块相同、从而共享的机会也变少。实验结果是：在 ShareGPT 上，块大小 16 到 128 都表现最好；在 Alpaca 上，16 和 32 表现好，再大性能就明显下降，因为 Alpaca 的很多请求本身比一个块还短。综合来看，16 已经大到能把 GPU 用好，又小到不会产生明显的碎片，**所以 vLLM 默认块大小为 16。**


### 3.7 Discussion


论文的结论可以这样概括：**大模型推理服务的吞吐量受限于 KV 缓存的显存管理；把操作系统里已经非常成熟的虚拟内存、分页、写时复制等技术搬到 KV 缓存上，就能在不改模型的前提下几乎消除显存浪费，并让不同请求灵活共享 KV 缓存，从而在延迟不变时把吞吐量提高到 2–4 倍。**

一个可以参考的逻辑链条：

**根本矛盾**（承接 Orca：迭代级调度已让成员“时间上能流动、形状上能同坐”，但 KV 状态仍按最大长度连续预留 → 动态多序列 × 连续静态预留刚性）  
↓  
**存储解耦**：分页 KV 存储——逻辑连续、物理离散（把 KV Cache 切成固定 Block，用 Block Table 映射，内外碎片双杀）  
↓  
**复用解耦**：块级共享与写时复制——同源序列共用物理块（并行采样、Beam Search、公共前缀指向同一批块；引用计数，改哪块才抄哪块）  
↓  
**状态支撑**：分页 KV Manager + 抢占式调度——按需发块、不够换出（对 Orca 保守预留的升级：用到才分配，碎片只留在最后一个未满块；显存吃紧就换到 CPU 再换回，保前进）  
↓  
**执行基座**：PagedAttention 核函数 + 迭代级批处理——非连续块直接算（沿用 Orca 的流动批次，按块表逐块取 K/V 完成分块注意力，GPU 不空转）  
↓  
**落地层**：vLLM 推理引擎——内存、调度、算子协同（KV 显存有效利用率从 20%-38% 拉向近 100%，同延迟下吞吐提升 2-4 倍，且数值零损失）

这篇论文针对大模型自回归推理中 KV Cache 动态增长与现有系统按最大长度连续预分配之间的根本矛盾——文中通过 profiling 明确指出 FasterTransformer、Orca 等系统的 KV Cache 实际显存利用率只有 20.4%–38.2%，大量空间浪费在内部和外部碎片上——提出把操作系统虚拟内存分页机制迁移到 KV 管理中的核心思想：将每个请求的 KV Cache 切成固定大小的 KV Block（默认 16 个 token），用 Block Table 把逻辑连续序列映射到物理非连续的显存块，并设计了 PagedAttention 算子，在块粒度上拆解注意力计算（按块遍历 K/V、分别维护 softmax 统计量再合并），从而在非连续存储上完成无损精确注意力且无需搬运数据；系统层面，vLLM 依托集中式调度器实现按需分配块、并行采样/Beam Search/共享前缀下的块级共享与引用计数写时复制（Copy-on-Write），以及显存吃紧时的抢占策略（换出到 CPU 或丢弃后重算），最终把碎片率压到 4% 以下；实验在相同延迟约束下相比 Orca 和 FasterTransformer 取得 2–4 倍吞吐提升，且序列越长、解码算法越复杂（如 beam search）收益越明显，同时输出数值与基线完全一致，证明了 LLM 服务的主要瓶颈不在算子算力，而在 KV 状态的内存抽象与调度机制。

## 4. DistServe — P/D Disaggregation

### 4.1 Background & Motivation

大模型回答一个请求分两步。第一步叫 **prefill**（预填充）：把用户的整段输入一次性算完，得到第一个输出 token。第二步叫 **decode**（解码）：之后每一步只生成一个 token，一直到结束。用户感受到的速度也分成两个数：等第一个字出来要多久（TTFT），之后每个字隔多久出来一个（TPOT）。不同的应用对这两个数有不同的要求，这些要求叫 SLO。

当时几乎所有推理系统，包括 vLLM，都把这两步放在同一组 GPU 上，并且把不同请求的 prefill 和 decode 拼在同一个批里一起算，目标是让 GPU 每秒产出尽可能多的 token。这篇论文指出，一旦对 TTFT 和 TPOT 都有严格要求，这种做法就会出问题：一来，prefill 一步要算很久，它插进来时，同一张卡上正在解码的请求都得停下来等，反过来解码也会拖慢 prefill，两边互相干扰；二来，两个阶段被绑在同一组 GPU 上，只能用同一种并行方式和同样多的卡，而它们的计算特点完全不同，各自最合适的配置并不一样。结果是，为了同时满足两个要求，服务商只能多买卡。

论文的办法很直接：把 prefill 和 decode 拆到**不同的 GPU** 上，各自选最合适的并行方式和卡数，中间把 KV 缓存从 prefill 卡传给 decode 卡。衡量好坏的指标也换了：不再是“每秒产出多少 token”（吞吐量），而是“在至少 90% 的请求同时满足 TTFT 和 TPOT 要求的前提下，每张 GPU 每秒最多能接多少请求”，作者叫它 **per-GPU goodput**。为了自动找到最好的拆分方案，DistServe 用一个模拟器去搜索两边的并行配置和卡数，并且按集群网络带宽的高低给出两种放置算法，让 KV 传输尽量走机内的高速链路。在 OPT-13B 到 OPT-175B 的实验里，DistServe 每张卡能接的请求是 vLLM 的 2.0–5.7 倍、DeepSpeed-MII 的 1.6–7.4 倍；最极端的一组实验里，它能扛住的延迟要求比 vLLM 严 12.6 倍。具体倍数取决于应用、模型和对比对象。
### 4.2 Prefill-Decode Interference

![](/attachment/b397a681c209c4b582ec531808166bfb.png)


横轴是每秒到达的请求数，上图纵轴是 P90 TTFT，下图纵轴是 P90 TPOT，黑色虚线是这个实验设定的要求（从图上读出：TTFT 0.4 秒、TPOT 0.04 秒）。蓝线是现有系统（两个阶段放在同一张卡上）：TTFT 在约每秒 2.9 个请求时超标，TPOT 更早，在每秒 1.6 个时就超标，所以它的 goodput 由更严的 TPOT 决定，是 1.6 个/秒。橙线是一张只做 prefill 的卡，TTFT 到每秒 5.6 个请求才超标；绿线是一张只做 decode 的卡，TPOT 到每秒 10 个请求才超标。两条竖虚线之间的距离，就是“分开做”能多出来的空间。

从图 1 可以算出拆分的收益。只做 prefill 的卡每张能扛 5.6 个/秒，只做 decode 的卡每张能扛 10 个/秒。如果用 2 张卡做 prefill（合计 11.2 个/秒）、1 张卡做 decode（10 个/秒），整个系统能扛 10 个/秒（受 decode 那张卡限制），平均每张卡 3.3 个/秒，是现有系统 1.6 个/秒的 2.1 倍。这是理想估算：它假设 KV 传输不花时间，请求完全均匀，后面几节会逐一检查这些假设。

作者认为差距来自两点，后面的整篇论文都围绕它们展开：

- **两个阶段互相干扰。** prefill 一步比 decode 一步慢得多。两者拼在同一批里时，这一批里所有 decode 请求都得陪着 prefill 算完，TPOT 被拉长；反过来，批里多了 decode 也会让 prefill 变慢，TTFT 变长。就算不拼批、而是轮流执行，正在排队的 decode 也得等 prefill 跑完，反之亦然。优先照顾哪一边，另一边就会超标。
- **资源和并行方式被绑在一起。** 两个阶段在延迟要求和最适合的并行方式上都不一样（第 3 节详细分析），但放在同一组 GPU 上，就只能用同一种配置，没法各取所需。

![](/attachment/b00bef6788355150bcb82c2fe7f05040.png)

图 2 量化了干扰有多大：拿一批正在 decode 的请求，测一步要多久；再往这一批里加一个 prefill，看一步变成多久。横轴是 decode 批的大小，纵轴是这一批执行一步的时间（毫秒）。橙线是只有 decode 的批，蓝线是同样的批再加一个 prefill，蓝色水平虚线是这个 prefill 单独执行的时间。左图 (a) 的 prompt 长 128 个 token，右图 (b) 长 1024 个 token。橙线到蓝线的竖直距离是 decode 被拖慢的量（decoding slowdown），蓝线高出虚线的部分是 prefill 被拖慢的量（prefill slowdown）。

从图上读出：(a) 中批大小约 50 时，decode 一步从约 9 毫秒变成约 16 毫秒；(b) 中 prompt 长到 1024，prefill 本身就要约 120 毫秒，批大小约 40 时 decode 一步从约 17 毫秒变成约 132 毫秒，慢了七倍多。prompt 越长，decode 受的拖累越重；decode 批越大，prefill 也被拖得越慢。

**chunked prefill 能缓解，但除不掉。** Sarathi 和 DeepSpeed-MII 采用的 chunked prefill（分块预填充）把长 prompt 切成几块，每次迭代只算一块，再把一些 decode 请求“捎带”（piggyback）进同一批。这样每次迭代的时长有了上限，decode 不会被一个超长 prefill 卡住太久。但作者指出它有两个绕不开的代价：

- **块大小怎么选都不理想。** 
- **重复读 KV。** 上下文越长，这笔额外的显存读取越多。（因篇幅原因暂时略作了解，之后再补充）

当然还有两个问题：

**问题二：分开调度也没用。** 如果不把两种任务拼进同一批，而是轮流执行，decode 任务就得排队等正在执行的 prefill；而只含 decode 的批又往往用不满 GPU。无论优先哪一边，另一边的延迟都会变差，优先级调度解决不了问题。

**问题三：资源和并行方式被耦合。** 放在同一组 GPU 上，两个阶段只能用同一套并行配置。prefill 算力受限，TTFT 要求紧时更适合多用张量并行来缩短执行时间；decode 的最优配置则取决于正在跑的批有多大。现有系统只能按两个要求中更苛刻的那一个来选配置，对另一个阶段往往不是最优，结果就是多配资源。

### 4.3 Goodput & SLO

> **背景：SLO 和达标率。**

**SLO**（service-level objective，服务水平目标）就是服务商给自己定的延迟要求，比如“TTFT 不超过 0.25 秒，TPOT 不超过 0.1 秒”。一个请求只有**两个要求都满足**才算达标。所有请求里达标的比例叫 **SLO 达标率**（SLO attainment）。实际服务不可能让每个请求都达标，所以通常定一个达标率目标，比如 90%：只要 90% 的请求达标就算合格。图里常见的“P90 TTFT”就是把所有请求的 TTFT 从小到大排好，第 90% 位置上的那个值；P90 TTFT 低于要求，就说明至少 90% 的请求在 TTFT 这一项上达标。


论文定义 **per-GPU goodput**：在满足 SLO 达标率目标（比如 90%）的前提下，系统能承受的最大请求速率，再除以用到的 GPU 数。每张卡的 goodput 越高，每个请求的成本就越低。

>**Throughput 与 Goodput 的关系**

**吞吐量**是系统每秒处理完的 token 数（或请求数），它不管这些请求等了多久。**goodput** 的意思是“有效的吞吐”：只有在延迟达标的前提下处理的请求才算数。DistServe 的具体定义是：逐渐加大请求速率，找出达标率仍不低于目标的**最大**速率。下面用一组虚构的数字说明（仅用来解释定义，不是论文数据）：

|请求速率（个/秒）|1|2|3|4|5|6|
|---|---|---|---|---|---|---|
|系统 A（1 张卡）达标率|99%|93%|80%|70%|—|—|
|系统 B（2 张卡）达标率|100%|100%|99%|97%|92%|75%|

只看吞吐量，系统 A 在每秒 4 个请求时照样能把请求全部处理完，看起来很好；但这时 30% 的请求延迟超标，对用户来说是“卡”。按 90% 的目标，A 的 goodput 是 2 个/秒（3 个/秒时已降到 80%），每张卡 2 个/秒；B 的 goodput 是 5 个/秒，每张卡 2.5 个/秒。所以 B 虽然用了两倍的卡，按每张卡算反而更划算。注意 goodput 不是某一个速率下测出来的数，而是要把速率从低到高扫一遍、找到达标率跌破目标的那个位置。


### 4.4 Disaggregated Serving

拆开解耦后，论文分别单独从Prefill和decode两个不同角度探讨了批的大小和拼批策略。

#### prefill 实例：批不宜大，并行方式要看负载

prefill 实例的目标是：在给定的请求到达速率下，用最少的资源满足 TTFT 要求。

**组批策略。** prefill 是算力受限的，这决定了它不适合组大批。

论文的做法是：针对具体的模型和 GPU 事先测出一个长度阈值 $L_m$ ，即刚好能把 GPU 算满的输入长度。请求的输入短于$L_m$ ​ 时，才值得把几个请求拼成一批；长于 $L_m$ 就单独算。实际用户的 prompt 平均有几百个 token，所以 prefill 实例的批通常很小。

![](/attachment/36495b8109d2a968be669dae9acf40bc.png)

横轴是请求速率，纵轴是平均 TTFT。左图 (a) 是真实实验：橙线（算子内并行）在低速率时更低，约每秒 3 个请求处与蓝线（算子间并行）相交，之后橙线陡然上升。右图 (b) 改变加速系数 K（1.5 到 1.9，颜色越浅 K 越小）：K 越小，橙线越早拐上去，算子内并行的优势越小。

**并行方式：用排队论看清楚。** 作者在 2 张 A100 上部署 66B 模型，只做 prefill，分别用算子间并行（流水线）和算子内并行（张量并行），输入固定 512 token，请求按泊松过程到达，测平均 TTFT 随请求速率的变化（图 4a）。结果是：请求少的时候算子内并行更好，请求多了以后算子间并行反超。为什么？拆分后的 prefill 实例正好可以用一个经典的排队模型来解释。

> **先补一点背景：M/D/1 排队模型。**

排队论用三个字母描述一个排队系统。第一个字母是到达方式，**M** 表示请求按泊松过程随机到达（大量用户各自随机发请求时最常用的模型，平均每秒 R 个，间隔有时密有时疏）；第二个字母是服务时间，**D** 表示每个请求的处理时间是固定的 D（输入长度都一样时，prefill 时间就是固定的）；最后的 **1** 表示只有一个服务台，一次处理一个请求，先来先服务（FCFS）。拆分后的 prefill 实例正好符合这个描述：一个请求就能把 GPU 算满，所以一次只处理一个，不组批。

记 $ρ=RD$为利用率，即服务台忙碌的时间比例，它必须小于 1，否则队伍会无限变长。M/D/1 的平均等待时间有现成的闭式解，于是平均 TTFT 是：

$$
\overline{\text{TTFT}} = D + \frac{RD^2}{2(1 - RD)}
$$​
第一项是执行时间，第二项是排队时间。直觉上：利用率 RD 越接近 1，分母越接近 0，排队时间急剧上升。这就是“延迟—速率曲线”在接近容量时突然拐上去的原因。

在这个模型上加入两种并行（都用 2 张卡）：

- **2 段流水线（算子间）。** 一个请求走完两段的总时间 Ds​ 基本不变，仍约为 D（段间只传激活，通信可忽略）；但最慢的一段只需 Dm≈D/2，流水线每隔 Dm 就能接一个新请求。所以执行时间是 D，排队却像一个服务时间为 D/2 的 M/D/1：
    
$$
\overline{\text{TTFT}}_{\text{inter}} = D_s + \frac{RD_m^2}{2(1 - RD_m)} = D + \frac{RD^2}{4(2 - RD)}
$$​
    
- **2 路张量并行（算子内）。** 两张卡一起算一个请求，执行时间缩短为 D/K。这里 K 是加速系数，1<K<2, 通信开销让两张卡达不到理想的 2 倍。一次仍只处理一个请求，所以它是一个服务时间为 D/K 的 M/D/1：
    
$$
\overline{\text{TTFT}}_{\text{intra}} = \frac{D}{K} + \frac{RD^2}{2K(K - RD)}
$$

#### Decode:组大批

decode 实例接收 prefill 实例送来的 KV 缓存和第一个 token，然后一个一个地生成后续 token。它的目标是：用最少的资源满足 TPOT 要求。

**组批策略。** 单个 decode 任务严重受带宽限制，所以组大批是提高 GPU 利用率的关键（图 3b）。从图 3(b) 读出，输入 128 时批大小 128 约 3,200 token/s，相当于一步约 40 毫秒；而图 1 里一张只做 decode 的卡在负载很轻时，TPOT 约 21 毫秒。两者条件不完全相同，但量级说明：批里的请求多了一百多倍，一步的时间只增加了约一倍（从图上读出后推算）。但在混合部署的系统里，decode 的批很难开大：请求速率越高，prefill 任务越多；如果优先 prefill 来保 TTFT，decode 就被挤占，TPOT 变差。拆分之后，可以让多个 prefill 实例给同一个 decode 实例供货，在专用的卡上攒出大批，而不牺牲 TPOT。

批能开多大，最终受显存容量限制，因为批里每个请求的 KV 缓存都要放在显存里。

并行方式在论文中的结论是：**只有当 TPOT 要求紧到单卡做不到时，才需要张量并行来压低单步延迟；满足了延迟要求之后，再要扩容就用流水线，因为它的吞吐几乎线性增长。** 张量并行降低延迟的收益递减，原因是卡越多通信越多，每张卡分到的矩阵越小、利用率越低。

对比两者的 TTFT 公式就会发现：**请求少时，排队项很小，TP 把执行时间压缩到 D/KD/K，所以延迟更低；请求多时，排队项占主导，PP 的“接单间隔” D/2D/2 比 TP 的 D/KD/K 更短，能承受的请求速率上限更高，因此反超**。一句话概括：**低负载用算子内并行降延迟，高负载用算子间并行扩吞吐**
#### 实际部署的两个麻烦：长度不一，以及 KV 要传过去

**请求长度不一。** 前面的分析假设所有请求的输入一样长。真实负载里长度参差不齐，这会给用流水线并行的 prefill 实例带来**流水线气泡**：长请求在某一段上耗时长，后面跟着的短请求只能等，有的段空转。

**KV 传输的开销。** 拆分后，每个请求的 KV 缓存都要从 prefill 实例传到 decode 实例。

论文的结论是：很多为大模型准备的 GPU 集群配有 InfiniBand（例如 800 Gbps），传输开销可以忽略；跨节点带宽有限的集群，也可以依靠机内的 NVLink（A100 之间峰值 600 GB/s）。但后者给 prefill 和 decode 实例放在哪里加上了额外的约束，下一节专门处理。
### 4.5 Resource Allocation & KV Transfer

#### 高带宽集群：两种实例各自优化，再按流量复制

如果集群配有 InfiniBand 这类高速跨节点网络，KV 传输开销可以忽略，prefill 和 decode 实例放在任意两台机器上都行。这时问题可以拆成两层：先分别为 prefill 实例和 decode 实例找出“每张卡 goodput 最高”的并行配置，再按目标流量复制足够多的份数。

难点在第一层：给定一个并行配置，它的 goodput 是多少？这需要知道在某个速率下，有多少比例的请求能满足 TTFT（或 TPOT）要求。由于真实负载的输入输出长度五花八门、到达时间不规则，没有简单的公式能算出来；在真机上一个个配置去测又太慢。所以作者建了一个**模拟器**：假设事先知道负载的到达过程和长度分布（短时间内的负载无法预测，但按小时或天的规律通常相当稳定），从历史请求记录里拟合出分布，再重新采样生成请求流，喂给模拟器算出达标率。对每个配置，再用二分搜索找出达标率不低于目标的最大速率，就是它的 goodput。

**模拟器怎么估计执行时间。** 模拟器的核心是一个延迟模型（论文附录 A），它统计 prefill 和 decode 的计算量和显存访问量，再用几个系数把它们换算成时间。

####  低带宽集群：同一段的 prefill 和 decode 放在同一台机器

很多真实集群里，机内 GPU 之间有 NVLink，机器之间的带宽却有限（论文的测试床就是跨节点 25 Gbps）。最直接的办法是让每一对 prefill 和 decode 实例都放在同一台机器上，KV 只走 NVLink。但大模型放不下：OPT-175B 的权重约 350 GB，一台 8 卡机器总共 8×80=640，装不下一对实例需要的 700 GB。

作者的关键观察是：**KV 缓存只在两个实例的“对应层”之间传递**。prefill 实例第 1–32 层算出的 KV，只会被 decode 实例的第 1–32 层用到。所以可以借助流水线并行，把两个实例都按同样的方式切成几段（叫**实例分段**，instance segment），然后把 prefill 的第 kk 段和 decode 的第 kk 段放在同一台机器上。这样，体积最大的 KV 只在机内走 NVLink；跨机器传的只是流水线段与段之间的激活值，小得多。

放置方案定下来之后，运行时的架构如图 6。

![](/attachment/d9d753b4785a20adfaf3f267db6eac07.png)
**DistServe 的运行时架构。请求先到达中心控制器（Controller），由它分发给左边的某个 prefill 实例；每个实例持有一份完整的模型（LLM Model），由若干 GPU 组成的并行运行时执行。prefill 完成后，KV 缓存传给右边的某个 decode 实例（KV Cache Transfer），由它完成后续生成。左右两边层叠的方框表示每种实例都可以有多个副本，数量可以不同。**

当然作者还做了几处优化：减少流水线气泡（输入长短不一会让流水线的各段忙闲不均）；应对突发流量：拉取而不是推送，由decode实例在需要时主动去拉；定期重新规划（负载监视器）；没有实现的部分：抢占与容错（留给之后去解决）



### 4.6 Evaluation

DistServe 是一个端到端的分布式推理系统，分四块：放置算法模块、RESTful API 前端、编排层、并行执行引擎。前三块用约 6.5K 行 Python 写成，执行引擎用约 8.1K 行 C++/CUDA 写成。

- **放置算法模块**实现了第 4 节的两种算法和模拟器，针对给定的模型和集群输出放置方案。
- **前端**提供兼容 OpenAI API 的接口，用户可以为每个请求指定最大输出长度、温度等采样参数。
- **编排层**管理所有 prefill 和 decode 实例，负责派发请求、传输 KV 缓存、返回结果。跨节点的 GPU 通信用 NCCL；节点内用**异步**的 cudaMemcpy，这样传输时不会阻塞 GPU 上正在进行的计算。
- **并行执行引擎**驱动每个实例。它用 Ray 的 actor 实现 GPU worker，由这些 worker 执行推理并以分布式的方式管理 KV 缓存；它集成了连续批处理、FlashAttention、PagedAttention 等当时常用的优化，支持 OPT 和 LLaMA 等开源模型。



按官方仓库的说明，这个执行引擎是一个名为 SwiftTransformer 的 C++ Transformer 推理库，支持张量并行和流水线并行；仓库列出的可运行模型包括 GPT-2、OPT 和 LLaMA-2 系列。也就是说，论文里的 DistServe 并不是在 vLLM 上加一层改出来的，而是一个独立的系统，实验中的对比对象 vLLM 是另一套代码。


一些端到端结果：

聊天机器人：在 ShareGPT 上，DistServe 能承受的请求速率是 vLLM 的 2.0–4.6 倍，是 DeepSpeed-MII 的 1.6–7.4 倍。

代码补全与摘要：代码补全上，DistServe 的优势来自两点：去掉了 decode 对 prefill 的干扰，以及搜索算法自动给 prefill 实例加大了张量并行度，缩短了 prefill 的执行时间；摘要上，LongBench 的输入很长，prefill 压力很大；而摘要对 TTFT 很宽松、对 TPOT 很严，vLLM 在长 prefill 的干扰下 decode 被拖得最厉害，满足不了 TPOT。

![](/attachment/37e026e4662cc7ce692cabe71f287304.png)

此外，作者还做了延迟分解和消融实验，用来研究拆分和放置算法的贡献分配与PD的延迟占比；

在消融实验后得到的结论：
两个结论。第一，vLLM++ 和 vLLM 一模一样：搜索下来，vLLM 默认的张量并行度 4 本来就是每张卡 goodput 最高的配置。这说明在混合部署下，两个阶段的干扰让“调并行配置”这件事几乎没有提升空间，DistServe 的优势主要来自拆分本身。第二，DistServe-High 比 DistServe-Low 还能再好一些，因为它不受“同段同机”的约束，prefill 和 decode 可以各自完全自由地选配置。

### 4.7 Discussion

### 什么情况下不该拆，什么情况下更该拆

> **这一节要回答的问题：** 拆分不是万能的。作者自己列出了三种场景：不在乎延迟的离线任务、只有几张卡的小规模部署、超长上下文。拆分在这三种场景里分别是吃亏、受限，还是更有利？

- **只追求吞吐量的场景。** 离线批处理之类的应用对响应时间要求很低，系统的目标从 goodput 回到吞吐量，DistServe 的优势会打折扣。这时 chunked prefill 加捎带 decode 的做法可能更合适，因为它能把每一批都填到算力受限的程度，让每次迭代的 GPU 利用率都更高。这与 goodput 的定义是一致的：没有延迟要求，就没有“超标”，干扰也就无所谓了。
- **资源受限的场景。** 小公司和个人研究者往往只有几张甚至一张 GPU。卡太少时，DistServe 能调的并行配置和资源分配空间非常有限，甚至无从下手。这时不拆分的系统（比如 vLLM、DeepSpeed-MII）部署更简单，运维也更省事。
- **长上下文场景。** 当时已有支持百万 token 上下文的模型（论文举了 Claude 3、Gemini 1.5、Large World Model）。上下文越长，KV 缓存越大，传输量随 prompt 长度线性增长；但 prefill 的计算量里注意力那部分随长度平方增长，所以传输时间相对于 prefill 时间反而越来越小。同时，长上下文让 prefill 和 decode 的计算需求差距更大，混在一起时干扰更严重。所以作者认为拆分在长上下文服务里依然很有前景。这与 §3.3 推出的“所需带宽 ≈ 算力 ÷ 6h”一致：那个估算忽略了注意力的平方项，算上它，长 prompt 对带宽的要求只会更低


**结论。**  DistServe 把 prefill 和 decode 拆到不同的 GPU 上，以每张卡的 goodput 为目标，自动选择两个阶段各自的并行配置和资源分配，并按集群带宽放置实例。在保证达标率的前提下，单个请求的成本最多可降到原来的 1/7.4（即 goodput 最多提高 7.4 倍）。作者的判断是：随着延迟成为大模型服务越来越重要的指标，拆分 prefill 和 decode 会是提升性能和保证服务质量的关键策略。

作者的判断后来基本应验了：prefill/decode 分离（常简称 PD 分离）从一个学术提议，变成了大规模推理服务的常规做法。下面只列能查证的事实。

**两篇最常被并列提起的工作。**

- **Splitwise**（微软，arXiv 2023-11，ISCA 2024）：与 DistServe 同期提出把“处理 prompt”和“生成 token”两个阶段放到不同的机器池上，并利用两个阶段对硬件需求的差异，为每个阶段选用更合适的硬件（例如不同代的 GPU）。论文摘要报告：与现有设计相比，吞吐提高 1.4 倍、成本降低 20%；或者在相同的成本和功耗预算下，吞吐提高 2.35 倍。DistServe 的相关工作一节把它列为同期工作。
- **Mooncake**（月之暗面 Kimi 与清华大学，arXiv 2024-06，FAST 2025 最佳论文）：Kimi 线上服务的架构。它同样把 prefill 和 decode 拆成两个集群，并把集群里闲置的 CPU 内存、SSD 和网卡汇成一个分布式的 KV 缓存池，以 KV 缓存为中心做调度。论文摘要报告：在部分模拟场景中吞吐最多提升 525%，在真实负载下让 Kimi 多处理 75% 的请求。它的 KV 传输引擎后来成了 SGLang 和 vLLM 的传输后端之一。

**进入主流推理引擎与生产部署。**

- **vLLM** 提供“disaggregated prefilling”功能，文档标注为实验性，支持 NixlConnector、LMCache、MooncakeConnector 等多种 KV 传输连接器。它的文档特别说明：这个功能**不提高吞吐量**，作用是让 TTFT 和 ITL（相邻 token 间隔）可以分别调优、并更可靠地控制 ITL 的尾延迟。这几乎就是 DistServe 的核心论点：分离优化的是满足延迟要求的能力，而不是原始吞吐。

- **SGLang** 提供 PD 分离部署，传输引擎支持 Mooncake 和 NIXL。它的文档给出的动机与 DistServe 一致：新来的 prefill 批经常打断正在进行的 decode 批，造成明显的出字延迟。

- **NVIDIA Dynamo** 是一个架在 SGLang、TensorRT-LLM、vLLM 之上的多节点编排层，把“把 prefill 和 decode 分到可以独立扩缩的 GPU 池”列为核心功能。NVIDIA 2025-12-17 的一篇博客写道，Dynamo 等生产推理平台用到了源自 Hao AI Lab 的研究概念，其中包括 DistServe。

- **DeepSeek-V3** 技术报告（2024-12）描述的线上部署同样把 prefill 和 decode 分开：prefill 的最小部署单元是 4 个节点 32 张 GPU，decode 的最小部署单元是 40 个节点 320 张 GPU。两边规模相差十倍，正说明两个阶段的资源需要分别配置。

可以尝试回答的简答题：

#### PD分离优化的指标是什么？为什么它不等于更快？

PD分离优化的目标是**消除两种阶段的互相干扰 + 让每种阶段按自己的SLO独立选并行策略与拼批策略**，从而提高goodput(在延迟允许范围内的TTFT 和 TTPT 请求率)。单条请求甚至可能因为多了一次传输而变得略慢，但总体上更优。

- 混部时 prefill 把同批 decode 的 TPOT 拉长、decode 的小算子又拖慢 prefill——DistServe 实测两边都显著变慢。分离后 decode 的 TPOT 曲线平稳，prefill 不再排队等 decode 步。
- 并行策略解耦：prefill 想要高 TP 压 TTFT，decode 想要大 batch 和适度 TP 压 TPOT；混部只能取一个折中配置。
- 资源配比解耦：prefill 与 decode 的算力需求比例随负载（prompt / 输出长度）变化，分离后可以独立扩缩两类实例；异构时还能把 decode 放到更便宜、带宽充足的卡上（Splitwise 的 Perf/W、Perf/$）。
- 结果以 goodput 衡量：DistServe 在同样的 SLO 下承接 2–4.6× 的请求率，或在同样请求率下 SLO 收紧 12.6×。


#### 若 prefill 与 decode 运行在不同厂商的 GPU 上，最大的困难是什么？

最大的挑战是 **KV cache 的“契约”在两套软硬件栈之间没有共同语言**——布局、数据类型 / 量化格式、数值结果都要一致，而且两边没有共享的高速互连与通信库。

#### 决定 PD 之间 KV 传输量的核心因素是什么？

通信量 = 每条请求的 KV 字节数 × 请求率，而每条请求的 KV 字节数由**模型的注意力架构**（每 token 缓存多少数）、**上下文长度**和**KV 精度**决定：
$$
bytes/request=S×2×L×n_kv​×d_h​×bytes
$$
$$
(MLA:S×L×(d_c​+d_r​)×bytes)
$$

## 5. SGLang — RadixAttention

### 5.1 Background & Motivation

2023 年前后，人们使用大模型的方式发生了变化。最早的用法是“一问一答”：用户发一段话，模型回一段话。后来越来越多的应用变成了一段**程序**：程序里会多次调用模型，前一次的输出决定下一次问什么；有时把同一个问题拆成几路并行去问，再把结果合起来；还经常要求模型的输出严格符合某种格式（比如 JSON），好让后面的代码直接读取。few-shot 评测、多轮对话、思维树搜索、会调用工具的 agent，都属于这一类。论文把它们统称为**语言模型程序**（LM 程序）。

这类程序在当时的推理系统上跑得很浪费。推理引擎（包括 vllm）只看到一个个独立的请求，并不知道它们来自同一个程序、开头有大段内容完全相同。一个请求结束后，它的 KV 缓存就被丢掉；下一个请求哪怕开头一模一样，也要从头再算一遍。要求输出符合格式时，系统每一步只能解码一个 token，哪怕接下来的十几个字符是格式规定死的、根本没得选。

SGLang 从两头解决这个问题。前端是一门嵌在 Python 里的小语言，提供 `gen`、`select`、`fork`、`join` 等原语，让程序的结构（哪里分叉、哪些调用开头相同、哪里要求格式）能被系统看见。后端运行时做了三项优化：

- **RadixAttention**：请求结束后不丢弃 KV 缓存，而是把所有请求的 KV 缓存放进一棵**基数树**，当成一个按“最近最少使用”（LRU）淘汰的缓存来管理。新请求到来时，自动在树上找出最长的已缓存前缀并直接复用；等待队列按“能复用的前缀越长越先跑”来排序，提高命中率。
- **压缩有限状态机**：把格式约束（正则表达式）里唯一确定的一段字符合并成一步，解码到那里时一次性填进去，不再逐个 token 地生成。
- **API 投机执行**：对只能通过 API 调用的模型（如 GPT-4），让一次调用多生成一点，用多出来的内容填上程序里后面的空，省掉后续调用。

论文报告，在 Llama-7B 等开源模型上，和 vLLM、Guidance、LMQL 相比，吞吐量最高提高到 6.4 倍、延迟最多降低到原来的 1/3.7；部署在 Chatbot Arena 一个月，两个模型上的前缀缓存命中率分别为 52.4% 和 74.1%。
### 5.2 Structured Language Model Programs

> **背景：什么是 LM 程序。**

把“调用一次大模型”看成一次函数调用。只调用一次的应用（单轮聊天）就像只有一行代码的程序；而很多实用的做法要调用很多次，调用之间还有逻辑。几个常见的例子：

- **few-shot 提示**：在问题前面放几个“题目 + 答案”的示例，让模型照着格式回答。用 MMLU 这类题库做评测时，成千上万道题前面放的都是同一组示例。
- **自洽采样**（self-consistency）：对同一个问题采样多个答案，再投票选出最常见的那个。
- **多轮对话**：每一轮都把之前全部的对话历史连同新问题一起发给模型。
- **思维树**（tree-of-thought）：把解题过程当作一棵搜索树，在每个节点让模型提出几种下一步，评估之后选出有希望的继续展开。
- **agent**：比如 ReAct，模型交替地“思考—调用工具—看结果”，每一步都把之前的整条轨迹带上。
- **结构化输出**：要求模型输出符合某个 JSON schema 的对象，后面的代码才能直接读取字段。

论文总结了这类程序的两个共同特点。第一，它们包含**多次模型调用，中间穿插着控制流**（条件判断、循环、并行分支），这是完成复杂任务、提高质量所需要的。第二，它们的**输入和输出是结构化的**（可能有图片等多种输入，输出要符合固定格式），这样一个 LM 程序才能和别的程序拼接，嵌进已有的软件系统。论文借用了 LMQL、DSPy 等工作里的说法，把这类程序叫 “Language Model Programs”。

作者指出了两个挑战。**第一个挑战是写起来麻烦。** 模型的输出是不确定的，所以写这样的程序需要大量拼接字符串、反复调整提示词、解析格式不稳定的输出、处理图片等多种输入，还要自己写并行逻辑。即使是一个很简单的程序，代码也会变得难读（§2 有一个具体的例子）。

**第二个、也是更重要的挑战是跑起来浪费**，浪费在重复的计算和重复占用的显存上。当时最好的推理引擎（vLLM、TGI、TensorRT-LLM）在优化延迟和吞吐量时，并不了解上层的负载长什么样。这让它们足够通用、足够稳健，但对任何一种具体的负载都留下了明显的浪费。论文举了两个例子：

- **KV 缓存没有被复用。** 在批量执行 LM 程序时，大量调用的开头是相同的，它们的 KV 缓存本可以共用；但当时的系统缺少有效的机制，只能一遍遍重算，既浪费计算，也浪费显存。

- **约束解码一次只走一个 token。** 要求输出符合正则表达式描述的格式（比如 JSON 模式）时，经常有好几个 token 其实是格式规定死的、可以一次填进去；但现有系统仍然每次只解码一个 token。

为了解决这两个挑战，作者提出了 **SGLang**（Structured Generation Language，结构化生成语言）。它的核心想法是：**系统性地利用 LM 程序里“多次调用”的结构来加速执行**。SGLang 由两部分组成，前端语言负责让程序好写，后端运行时负责让程序跑得快；两者可以配合使用，也可以各自单独使用。

![](/attachment/2596601f9d4b12a00a9d0bd26d42fb5f.png)

前端是一门嵌在 Python 里的领域专用语言，提供生成类原语（`extend`、`gen`、`select`）和并行控制原语（`fork`、`join`），可以和 Python 自带的控制流、库函数混着用。论文为它实现了解释器和编译器：解释器把每个提示当作一条“流”，把原语异步地提交上去执行；编译器把程序追踪成计算图，以便做更多优化。

运行时部分有三项新技术，分别是前面提到的 RadixAttention、压缩有限状态机和 API 投机执行。用 SGLang，作者实现了 agent 控制、逻辑推理、few-shot 评测、JSON 解码、检索增强生成流水线、多轮对话和多模态处理等应用。（已经是非常完善的一个系统了）

> 注意辨别：在本论文中SGLang指的是从前端语言到后端SRT这一套完整的系统，而在后续开源社区比较火爆的通常是指SGLang推理引擎。

论文的端到端实验也比较的是“整个系统”：SGLang 一侧既有运行时的优化，也有前端提供的程序结构信息（比如 `fork` 的提示、程序内并行）；而 vLLM 一侧只通过类似 OpenAI 的补全接口接收一个个独立的请求。所以实验里的加速，一部分来自更好的运行时，一部分来自“让运行时知道程序长什么样”。

> **背景：branch-solve-merge。**

这是一种提示技巧：把一个复杂的任务拆成几个子任务（branch），分别让模型去做（solve），最后把各自的结果合起来（merge）。用它让模型当评委时，可以分别从几个维度打分，再综合成总评，比让模型一次性给出总评更稳定。

论文中使用了作文评委程序作为示例，大概示意图如下：

![](/attachment/c7525cee0a3775f1d11e0f09d6d57e57.png)

#### SGLang的原语

三类：管理提示状态的、调用模型生成的、控制并行的。它们都能和 Python 的语法、库混用。

列出下表以作了解：

![](/attachment/a4a0b80f90921a3ab2cdad24fc8127e8.png)

#### 异步流与解释器


> **背景：异步执行与“流”。**

在 GPU 编程里，CPU 程序调用一个 GPU 内核时并不会等它算完，而是把它放进一个“流”（stream）的队列里就立刻返回，继续执行后面的 CPU 代码；同一条流里的操作按提交顺序执行，不同的流之间可以并行。只有当 CPU 真正需要读取 GPU 的计算结果时，才会停下来等待。这样 CPU 和 GPU 都不会白白空等。

SGLang 的解释器借用了同样的思路。每个提示状态被当作一条**异步的流**，`extend`、`gen`、`select` 这些原语被提交到流上就立刻返回，Python 代码继续往下跑，不用等模型生成完。每条流由后台线程里的一个“流执行器”负责依次执行。只有当程序读取生成结果（比如 `s["related"]`）时，才会阻塞到结果就绪，从而保证同步正确。`fork` 出来的每一份提示是一条独立的流，所以三路评价会被自动并行地提交给后端，这叫**程序内并行**。

另一种执行方式是把**程序编译成计算图**，交给图执行器运行，这样可以做更多优化。论文的实验默认用解释器。后端方面，开源模型跑在 SGLang 自己的运行时 SRT 上，也支持 OpenAI、Anthropic 等 API 模型。

#### 模型程序的分级

论文把“给大模型写程序”的工具分成两类。高层的，如 LangChain、DSPy，会提供预先写好或自动生成的提示词，比如 DSPy 能自动优化提示。低层的，如 LMQL、Guidance 和 SGLang，一般不改动用户的提示词，而是让用户直接操作提示和原语。高层语言可以编译成低层语言，比如 DSPy 程序可以用 SGLang 作为后端执行。

与LMQL、Guidance相比，SGLang在运行时效率有很明显的优势。


### 5.3 Radix Tree & Prefix Caching

RadixAttention 的思路是：**请求结束后不丢弃它的 KV 缓存**，把输入和生成结果的 KV 缓存都留在一棵基数树里，让后来的请求在树上查找、复用；显存不够时再按 LRU 淘汰。论文强调它和连续批处理、PagedAttention、张量并行都兼容，而且在完全没有命中时，额外的显存和时间开销可以忽略。

> 背景：**字典树与基数树。**

**字典树**（trie，也叫前缀树）是一种按前缀组织数据的树。从根出发，每条边上写着一个元素（比如一个字母），从根走到某个节点，沿途的边连起来就是一个前缀。存 “tea”“ten”“to” 三个词时，三个词共用从根出发的 “t” 边；“tea” 和 “ten” 再共用 “e” 边，到这里才分开。查一个词时，从根开始一个字母一个字母地往下走，走的步数等于词的长度，和树里存了多少个词无关。

字典树的缺点是浪费：如果一长串元素中间没有任何分叉，也要为每个元素建一个节点，形成一条长长的单链。**基数树**（radix tree）就是把这种没有分叉的单链压缩成一条边，边上直接写一整段元素。它表达的前缀关系和字典树完全一样，只是节点少得多，论文称之为字典树的一种省空间的替代。往基数树里插入新序列时，如果它和某条边只匹配了一半，就把这条边从匹配结束的位置**拆成两段**，中间新增一个节点作为分叉点。

### 5.4 RadixAttention

RadixAttention 用基数树维护一个映射：**键是 token 序列，值是这些 token 的 KV 缓存**。下面用一个小例子把插入、匹配、拆分、淘汰走一遍。为了画得下，图里每个方块代表一段 token（比如 Sys 是系统提示，Ex1、Ex2 是两个 few-shot 示例，Q 是问题，A 是模型的回答）；真实系统里，匹配是逐个 token 进行的。

![](/attachment/bb877bbb126fe98a14be0af53888a47e.png)


#### 把基数树当作缓存：页大小为 1、引用计数与 LRU 淘汰

**KV 存在哪里。** 树本身（结构和索引）放在 CPU 内存里，维护开销可以忽略；KV 张量放在 GPU 显存中一个**分页的、不要求连续的**内存池里，**每页只放 1 个 token**。页大小取 1 的好处是，树可以在任意一个 token 处拆分，不会出现“一页里前一半属于这条边、后一半属于那条边”的麻烦。作为对比，vLLM 的块默认装 16 个 token以块为单位共享时，只有整块都相同才能共享。

**缓存不占专门的地盘。** RadixAttention 没有为缓存预留一块固定大小的显存。缓存着的 token 和正在运行的请求**共用同一个内存池**，系统动态地在两者之间分配：等待的请求少时，空闲的显存拿来留住旧请求的 KV；等待的请求多到需要更大的批时，系统会把缓存全部淘汰，把显存让给正在运行的请求。

**正在用的不能删：引用计数。** 在连续批处理下，任何时刻都有一批请求正在运行，它们正在读的那些节点绝不能被淘汰。所以每个节点记一个**引用计数**，表示有多少个正在运行的请求在用它；计数为 0 的节点才可以淘汰。

**淘汰最久没用的叶子：LRU。** 显存不够时，系统淘汰**最近最少使用的叶子节点**。只淘汰叶子是有道理的：一个节点的 KV 缓存只有在它所有祖先的 KV 都还在时才有用，如果先删了祖先，子孙节点的缓存就成了占着显存却用不上的“孤儿”。

**前端提示。** 执行 `fork` 时，解释器会先把分叉之前的共享前缀单独发给运行时，作为一个“提示”，确保这段前缀先被算出来、插入树中，然后再发出各个分支的请求。

#### 缓存感知调度：先跑能复用得多的请求

先定义衡量缓存效果的指标。论文把**缓存命中率**定义为：

$缓存命中率=命中缓存的输入 token 数 ÷ 输入 token 总数$​

等待队列里有很多请求时，**执行的先后顺序**会显著影响命中率。如果调度器在几组互不相关的请求之间来回切换，刚缓存好的前缀还没被复用就被挤掉了，接着又要重算，这叫缓存**颠簸**（thrashing）

论文的做法很直接：在批处理的场景下，不按先来先服务，而是**按每个请求能在树上匹配到的前缀长度排序，匹配越长越先执行**（longest-shared-prefix-first）。在对延迟更敏感的场景里，也可以只做有限度的重新排序，换取一部分命中率。


**多张GPU**：
张量并行与数据并行


### 5.5 Scheduling & Runtime

#### 压缩有限状态机：格式里写死的部分一步跳过去

**这一节要回答的问题：** LM 程序经常要求模型输出严格符合某种格式，比如 JSON schema。现有系统是怎么保证格式的？为什么这样做很慢？SGLang 怎么让解码在格式规定死的地方一次前进好几个 token？这样做又带来了哪些新问题？

> **背景：约束解码与有限状态机。**

语言模型每一步输出的是整个词表上的概率分布，任何 token 都有可能被采样到，所以模型只是“大概率”会按要求的格式输出，并不能保证。**约束解码**的做法是：在采样之前，把所有会破坏格式的 token 的概率直接设成 0（实现上是把它们的 logits 改成负无穷，称为 **logits 掩码**），这样采样出来的结果一定合法。

怎么知道哪些 token 会破坏格式？常用的办法（论文引用的 Outlines 的做法）是把格式写成**正则表达式**，再把正则表达式转换成**有限状态机**（FSM）。有限状态机是一张有向图：节点叫“状态”，边上写着字符或字符串；从初始状态出发，每读入一段文字就沿着对应的边走到下一个状态，最后停在“终止状态”上，就说明整段文字符合格式。解码时，系统记住当前所在的状态，看从这个状态出发能走哪些边，只放行那些能让状态机继续走下去的 token。

举个本站的例子：格式是 `"grade": "[ABCD]"`。一开始，状态机要求依次读入 `"`、`g`、`r`……这串固定字符，所以第一步只有和 `"grade"` 对得上的 token（比如 `"`、`"gr`）被放行，`"name` 这样的 token 被掩掉。走到字母那一步时，只有 A、B、C、D 开头的 token 被放行。

**问题在哪里。** 现有系统都是一个 token 一个 token 地解码：每一步做一次完整的模型前向，算出概率，按当前状态掩掉非法的 token，采样一个，更新状态，再进入下一步。可是格式里经常有一长段是**写死的**。

**怎么压缩。** SGLang 先按字符（而不是按 token）构造原始的有限状态机，再找出其中的“单一转移边”并合并.

- **单一转移边**：一条边的起点只有这一个后继状态，并且这条边上只接受一个字符（或字符串）。也就是说，走到这条边的起点时，下一步没有任何选择。
- **压缩边**：如果边 $e_1,…,e_k$ 都是单一转移边，就把它们和前面相邻的边 $e_0$合并成一条边，边上的文字是 $e_0,e_1,…,e_k$​ 上文字的拼接。

从按字符构造的状态机出发，反复把单一转移边并进它前面的边，直到不能再合并为止，就得到**压缩有限状态机**。这个方法适用于任何正则表达式。

![](/attachment/67017b252c5496ceefc3f64cf8aad5e5.png)
**跳跃解码。** 解码过程中，每生成一个 token，系统就拿这个 token 对应的字符串，在当前状态的出边里找以它开头的那条边，沿着走下去。如果走到的状态的出边是一条压缩过的长边，系统就能预知接下来好几轮会生成什么，于是把整段字符串一次性追加上去。

实现细节：跳跃时，SGLang 直接结束当前的请求，再把“原文 + 跳过的那段字符串”作为一个新请求放回队列。因为有 RadixAttention，新请求会在基数树上命中原来那部分的 KV 缓存，真正需要计算的只有新追加的那几个 token。这说明压缩有限状态机能这么简单地实现，靠的正是前一节的前缀缓存。这里有一个直观的例子：让模型按 JSON 填写哈利·波特的信息，学院字段只能是四个学院之一，模型一旦输出 “G”，后面的 “ryffindor” 就是唯一可能，可以直接跳过去。

**效果。** 论文中消融实验在 JSON 解码基准上测得，压缩有限状态机让吞吐量提高到 1.6 倍（和关掉压缩有限状态机的 SGLang 比），因为它能一次解码多个 token。另一个结果同样重要：状态机的预处理必须对一批请求只做一次、反复使用；如果每个请求都重新预处理一遍，吞吐量会降到原来的 1/2.4。

**注意的几点：**

- 只有格式里**写死的部分**能跳过，自由文本字段（比如 summary 的正文）照样逐个 token 解码。所以加速的幅度取决于固定部分在输出里占多大比例：键名多、值很短的 JSON 加速明显，值是长段文字的 JSON 加速有限。
- 正则表达式描述不了任意深度嵌套的结构（那需要上下文无关文法）。论文的方法限定在正则表达式能表达的格式上。

### API投机执行

#### 问题：对于 GPT-4 这种只能通过 API 调用的黑盒模型，运行时既看不到 KV 缓存，也改不了解码过程。多次调用的程序在这种情况下还能怎么加速、怎么省钱？

> **背景：API 怎么收费。**

调用模型 API 时，每次请求都要把完整的提示发过去，服务方按输入 token 数和输出 token 数分别计费。一个程序如果连续调用三次、每次都带着同一段很长的上下文，这段上下文就要付三次钱，每次也都要等服务方重新处理一遍。

#### 论文中的例子

论文的例子是让模型描述一个角色，程序写成 `s += context + "name:" + gen("name", stop="\n") + "job:" + gen("job", stop="\n")`：先给一段上下文，然后让模型写名字（遇到换行停），再写职业（遇到换行停）。按字面执行，两个 `gen` 对应两次 API 调用，上下文的输入费付了两次。

**投机执行**的做法是：在第一次调用时**忽略停止条件**，让模型多生成一些 token。模型很可能顺着模板写下去，比如写出 “Alice（换行）job: engineer（换行）”。解释器把多出来的这部分留着，等程序执行到 `"job:" + gen("job")` 时，先检查多出来的文字是不是正好以 “job:” 开头：如果对得上，就直接把 “engineer” 当作 `job` 的结果，第二次调用就省掉了；对不上，再老老实实发起调用。这和 CPU 的“投机执行”是一个思路：先按最可能的情况往前做，猜对了白赚，猜错了丢掉重来。


### 5.6 Evaluation

**模型。** 稠密模型 Llama-2（7B 到 70B），稀疏的混合专家模型 Mixtral-8x7B，多模态的 LLaVA 图像模型和视频模型，以及 API 模型 GPT-3.5。开源模型都用 FP16 精度。

**硬件。** 大部分实验在 AWS EC2 G5 实例上做，GPU 是 24 GB 显存的 NVIDIA A10G：7B 模型用一张卡，更大的模型用多张卡做张量并行；另有部分实验用 80 GB 的 A100。

**更大的模型。** Mixtral-8x7B（8 张 A10G，张量并行，原文图 7）和 Llama-70B（4 张 A100，附录图 12）上，加速的趋势和 7B 相同，说明这些优化也适用于更大的模型。

**开源模型。** Llama-7B 上的结果画在原文图 5（吞吐量）和图 6（延迟）里。论文的总结是：SGLang 的吞吐量最高提高到 6.4 倍，延迟最多降低到 1/3.7，原因是 KV 缓存复用、程序内并行和更快的约束解码

几条规律：
**共享的前缀越长、输出越短，优势越大。**
**两层共享最赚。**
**并行和格式约束主要改善延迟（主要是前缀复用提升吞吐）**。
**decode 占主导、请求之间不共享时，几乎没有加速。**
### 5.7 Discussion

**KV 缓存复用。** 论文承认很多工作也在探索 KV 复用，其中不少是同期的。它认为自己的独特之处在于：RadixAttention 第一个提出把 KV 缓存当作**基于树的 LRU 缓存**来管理，也是第一个同时支持多层共享、缓存感知调度、前端与运行时协同调度以及分布式场景的方案。逐个对比：

- **vLLM 和 ChunkedAttention** 处理了一些简单的复用场景（比如共享系统提示），但不支持多层的树状共享，也没有 LRU 缓存。
- **PromptCache** 提出按模块复用 KV，可以复用不在开头的片段，但这样算出的结果和原来不同，论文引用说准确率最多会下降 43%。
- **Hydragen、FlashInfer、ChunkedAttention** 关注的是 CUDA 内核层面的优化：当一批请求共享前缀时，怎样让注意力计算对这段前缀只读一次、算得更快。它们没有“LRU 缓存”这个概念。这一层和 RadixAttention 是互补的：一个决定“哪些 KV 留着、谁和谁共享”，一个决定“共享的 KV 怎么算得快”。
- **API Serve 和 LLM-SQL** 研究特定应用里的 KV 复用（与外部 API 调用交错执行、关系数据库查询），但没有基数树和缓存感知调度。

**LLM 编程框架。** Guidance、LMQL、DSPy、LangChain、AutoGen、LLM Compiler 等都属于这一类，其中 Guidance 和 LMQL 与 SGLang 最像（§2 已比较）。论文认为自己的创新在于为这种编程模型配上了新的运行时优化；SGLang 和这些框架是兼容的，可以给它们加速（比如 §6 的 DSPy 实验）。SGLang 也和许多常见的推理优化（连续批处理、PagedAttention、量化、投机解码等）兼容。

**六个未来方向**：支持更多的输出模态；让 RadixAttention 跨越多级存储工作（显存之外再用 CPU 内存、磁盘）；在 RadixAttention 里支持模糊的语义匹配（不要求前缀逐 token 相同）；在 SGLang 之上提供更高层的原语；解决缓存感知调度的饥饿问题；增强编译器，做调度、内存规划等更高级的静态优化。其中“跨多级存储”这一条，后来在 SGLang 里实现了

**后来的发展**  
##### SGLang 成了一个通用的推理服务引擎

论文发表后，SGLang 的重心从“LM 程序的语言 + 运行时”逐渐转向它的运行时部分，成为一个通用的推理服务框架。它的 GitHub 仓库描述今天写的是“面向大语言模型和多模态模型的高性能服务框架”。

#####  论文里的几个想法后来的样子

- **RadixAttention 仍然默认打开。** 今天的 SGLang 文档里，`--disable-radix-cache` 默认为 False（即默认开启前缀缓存），`--page-size` 默认为 1（与论文“每页一个 token”一致），淘汰策略 `--radix-eviction-policy` 默认为 lru，另可选 lfu、slru、priority。


- **缓存感知调度变成了可选项。** 文档里 `--schedule-policy` 的默认值是 fcfs（先来先服务），可选值包括 lpm（最长前缀匹配，即论文 §3.4 的做法）、dfs-weight、random、lof、priority、routing-key。论文的实验用的是最长前缀优先；今天默认改用先来先服务，文档没有说明原因。论文自己承认，最长前缀优先这种贪心策略可能让一些请求“饿死” 。


- **数据并行的缓存感知分发（附录 A.4）产品化了。** SGLang v0.4（2024-12-04 的 LMSYS 博客）推出了缓存感知的负载均衡器：路由器维护一棵近似的基数树，预测请求在各个 worker 上的前缀命中率，把请求发给命中率高的 worker，不需要 worker 之间同步缓存状态，用 Rust 实现。博客在一个由多组长公共前缀构成的负载上（8 张 A100，Llama-3.1-8B，8 路数据并行）测得吞吐量从 82,665 提高到 158,596 token/秒，命中率从 20% 提高到 75%。同一版本还加入了把 CPU 调度和 GPU 计算重叠起来的“零开销”批调度器（相对上一版提速 1.1 倍），它能把基数树操作等 CPU 开销藏在 GPU 计算后面。

- **多级存储（论文的未来方向之一）实现了。** 今天的 SGLang 提供分层缓存 HiCache（`--enable-hierarchical-cache`，默认关闭）：在 GPU 显存之外，再用主机内存（默认大小为显存池的 2 倍）以及 file、Mooncake、3FS、NIXL、AIBrix 等存储后端存放 KV 缓存。

- **约束解码换成了可插拔的语法后端。** 今天的 `--grammar-backend` 可选 xgrammar、outlines、llguidance。有博客说，接入 XGrammar 后 JSON 解码比其他开源方案最多快 10 倍。XGrammar（arXiv 2411.15100）支持上下文无关文法。


## 6. Reference &  Acknowledgement

本篇文章 $Chapter 2-5$ 我大量截取了 Research-Atlas 的论文精读部分的语句，这些论文精读的文章极大帮助了我对这几篇论文的学习，甚至可以称得上是我入门AI Infra 的科研论文教材。其中对论文的解读非常深刻和全面，非常适合新手入门AI Infra。

除此之外，也有部分参考AI-Infra-Guide的语句，该网站也有非常专业的表达和学习指南。

在此特别感谢这两个网站的开发和维护者。

参考网址：
[Research-Atlas](https://suckl.github.io/research-atlas/index.html)
[AI-Infra-Guide](https://xiayihann.github.io/AIInfraGuide/)
