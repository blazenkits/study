https://jax-ml.github.io/scaling-book/inference/

Training보다 Inference에 관심이 있기에 Training Chapter는 스킵하겠음..
## Overview

- Naively, we just sample logits for $p(\text{next token} | \text{previous tokens})$ increasing token length. For long generations where prefill is negligable this takes $O(n^3)$ because SDPA is $O(n^2)$ and $\sum^n k^2=O(n^3)$.
- Therefore we use **KV Cache**. This reduces generation of $n$ tokens to $O(n^2)$.
- Thus inference has 2 parts:
	- **Prefill**: processing the tokens of the prompt
	- **Generation**: Sampling one token from logits sequentially.


### Latency vs Throughput

- Throughput: tokens/sec
- Latency: **Time to First Token (TTFT)**, **Per-token latency**
- Different tasks have different focus on optimization. For instance, batch generation is more about bulk cost of inference, ChatGPT requires decent TTFT and token generation speed.

---
## Breakdown of Transformers

Core considerations of the Transformers architecture include:
- **Weight matmul**: SDPA Projections & MLP weights
- **SDPA**
- Other things, like layernorm, activation, RoPE... usually negligable

### 1. Linear Operations
$$T_\text{math} = \frac{\text{Computation FLOPs}}{\text{Accelerator FLOPs/s}} = \frac{2BDF}{\text{Accelerator FLOPs/s}}$$$$T_\text{comms} = \frac{\text{Communication Bytes}}{\text{Bandwidth Bytes/s}} = \frac{2BD + 2FD + 2BF}{\text{Bandwidth Bytes/s}}$$
(see [[Session 1. All About Rooflines]])

Using Arithmetic Intensity, i.e. $B=AI_{accelerator}$ is the critical point. Above this the work is compute bound, else memory-bound.

- **Effects of quantization**: Accelerator FLOPs increases linearly with $1/N$ quants and bandwidth decreases linearly, so:

	- The general formula is
$$B_{crit}=AI_\text{Accelerator} \times \beta_{\text{quant}}=\frac{\text{Acclerator FLOPs/s at bf16}}{\text{HBM Bandwidth at bf16}}\cdot\frac{\text{bits per param (load)}}{\text{bits per activation (matmul)}}$$
	$B>B_\text{crit}$ means the operation is compute-bound.

| Weights stored in | Math done in | What changes           | $B_{\text{crit}}$ |
| ----------------- | ------------ | ---------------------- | ----------------- |
| bf16              | bf16         | baseline               | 240               |
| **int8**          | bf16         | half the bytes to load | **120**           |
| bf16              | **int8**     | twice the FLOPs/s      | **480**           |
| **int8**          | **int8**     | both, so they cancel   | **240**           |

- For instance, Accelerator AI=240 at same load and matmul quant means prefill longer than 240 tokens is compute-bound. So most prefills are compute-bound.

- Generation is naturally $B=1$ for a single user. So we must batch multiple users' queries, which is harder.

### 2. Dot-Product Attention

> **TLDR: SDPA is compute-bound at prefill, memory-bound at generation.**

1. Read the Q activations of shape $[B, T, D]$ (In generation T=1)
2. Read the KV cache, each shape $[B, S, D]$ ($T=S$ for self-attention prefill)
3. Do QK matmul: $2BSTD$ FLOPs.
4. DO (QK^T) V matmul:  $2BSTD$ FLOPs.
5. Write the resulting $[B, T, D]$  matrix back to HBM.
- Note that using [[Session 6.1. FlashAttention|FlashAttention]] (as noted in the book), each column block writes $O$ once, thus giving
   $N_\text{column blocks}\cdot BTD$ writes. The book considers an idealized case where $O$ crosses the HBM only once.
Anyways, thus the AI is
$$\text{Multiheaded Attention Arithmetic Intensity} = \frac{4BSTD}{4BSD + 4BTD} = \frac{ST}{S+T}$$
for self-attention.
- For **prefill**, S=T. Thus $$AI=T/2=\Theta(T)$$
- This indicates that, SDPA for sufficiently large prefill sequences is compute-bound.

- In **generation**, T=1 and S is the **length of the KV cache** so $S>>T=1$. Then $$AI \approx 1$$
- This means that generation is **nearly always memory-bound!**

### Overall Estimates
- For generation, memory bound is a good lower estimate:

$$\begin{equation*} \text{Latency: Theoretical Min Step Time} = \frac{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}}{\text{Total Memory Bandwidth}} \end{equation*}$$

- Throughput (token/s) is Batch Size divided by that, so 
$$\begin{equation*} \text{Throughput: Theoretical Max Tokens/s} = \frac{\text{Batch Size} \times \text{Total Memory Bandwidth}}{\text{Batch Size} \times \text{KV Cache Size} + \text{Parameter Size}} \end{equation*}$$

- Latency vs Throughput has a tradeoff.

 Roughly,
 $$\text{throughput} = \frac{B}{\text{latency}}$$
 which seems like better latency = better throughput, but since latency depends on batch size, the correct analysis is 

- Latency = $O(B)$
- Throughput = $O(B) \text{ when KV Cache << Param Size, } O(1)$

![](https://jax-ml.github.io/scaling-book/assets/img/latency-cost.png)

- Accounting for a $C$-chip setup:
$$\text{latency} = \frac{B \cdot \text{KV} + \text{Params}}{C \cdot w}, \qquad \text{throughput} = \frac{B \cdot C \cdot w}{B \cdot \text{KV} + \text{Params}}$$
The above graph's y axis is Chip-ms per token, so
$$y = \frac{C}{\text{throughput}}= \frac{C}{B}~x$$ ideally. 

![[Pasted image 20261225234258.png]]

Using the extremely accurate ~~ms paint~~kde gwenview data annotation tool I conclude that analysis seems to be correct.


