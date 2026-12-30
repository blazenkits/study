https://jax-ml.github.io/scaling-book/training/ though only for parallelization tips and nothing TPU-specific
https://jax-ml.github.io/scaling-book/inference/#distributing-inference-over-multiple-accelerators


## Parallelism
- Problem: Data may not fit inside one GPU/TPU's HBM. Thus we *shard* the models.
We have 4 schemes of parallelism:

### 1. Data Parallelism
$$\text{In}[B_X, D] \cdot_D W_\text{in}[D, F] \cdot_F W_\text{out}[F, D] \rightarrow \text{Out}[B_X, D]$$

- 가장 간단한 방법으로, Batch dimension을 기준으로 Input를 sharding해서 모든 코어에 해당 Batch에 대한 결과가 Fully Replicate됨.
- 따라서, Forward Pass에서는 **no communication**.
- Backwards Pass: 각 Batch는 Parallelizable (Loss is summation over batch →  AllReduce 필요.
- 그러나, **no result in the critical path**. AllReduce can be done whenever convenient. (즉 computation graph에서 각 to-be-allreduced element는 leaf)
- $$  
\begin{array}{ccccc}  
\text{layer 6} & \xrightarrow{\ \partial \text{In}\ } & \text{layer 5} & \xrightarrow{\ \partial \text{In}\ } & \text{layer 4} \\  
\downarrow & & \downarrow & & \downarrow \\  
\text{AllReduce } \partial W_6 & & \text{AllReduce } \partial W_5 & & \text{AllReduce } \partial W_4  
\end{array}  
$$
- **Pros**: memory reduced per batch, batch size scaling
- **Cons**: All params + optimizer state must fit on one GPU (not possible for even modestly large LLMs)

### 2. Fully-Sharded Data Parallelism (FSDP)
$$\text{In}[B_X, D] \cdot_D W_\text{in}[D_X, F] \cdot_F W_\text{out}[F, D_X] \rightarrow \text{Out}[B_X, D]$$
- **Forward**
1. $W_{\text{in}}[D, F] = \text{AllGather}(W_{\text{in}}[D_X, F])$  
    _(not on critical path, can do it during previous layer)_
2. $\text{Tmp}[B_X, F] = \text{In}[B_X, D] \cdot_D W_{\text{in}}[D, F]$  
    _(can throw away $W_{\text{in}}[D, F]$ now)_
3. $W_{\text{out}}[F, D] = \text{AllGather}(W_{\text{out}}[F, D_X])$  
    _(not on critical path, can do it during previous layer)_
4. $\text{Out}[B_X, D] = \text{Tmp}[B_X, F] \cdot_F W_{\text{out}}[F, D]$
5. $\text{Loss}[B_X] = \dots$

- What does it solve? When the weights do not fit on a single HBM.
- In the above algorithm, the peak memory needed is  in the order of $$\underbrace{2L \cdot \frac{DF}{X}}_{\text{weight slices}} + \underbrace{DF}_{\text{gathered}} + \underbrace{\frac{B}{X}(D + F)}_{\text{activations}}$$
Note in training optimizer params give higher weight slice count, and activation is stored giving a multiple of $L$.

- **Backward**
For the "leaf" gradients, i.e. We need $$\frac{\partial L}{\partial W_{out}}\leftarrow Temp^T [F, B_X] ~\frac{\partial L}{\partial y_n} [B_X, D]$$
This using the standard result of matmul upon a sharded axis, gives
$$Temp^T [F, B_X] ~\frac{\partial L}{\partial y_n} [B_X, D] = \frac{\partial L}{\partial W_{out}}[F, D]\{U_X\}$$ so we follow this with **ReduceScatter (or AllReduce)**, giving $\frac{\partial L}{\partial W_{out}}[F, D_x]$  and $\frac{\partial L}{\partial W_{out}}[F, D]$  respectively.  

For the non-leaf gradients ("on the critical path"), we need 
$$\frac{\partial L}{\partial Temp}\leftarrow~\frac{\partial L}{\partial y_n} [B_X, D] \cdot W_{out}^T [D_X, F] $$
so we first AllGather, unsharding $W_{out}$ and multiplying to get $$\frac{\partial L}{\partial Temp}[B_X, F]$$ with the sharding across the batch dimension as expected.


- **Pros**: Parallelism across backprop


### 3. Tensor Parallelism
$$\text{In}[B, D_Y] \cdot_D W_\text{in}[D, F_Y] \cdot_F W_\text{out}[F_Y, D] \rightarrow \text{Out}[B, D_Y]$$
- Used on top of FSDP (or not) to **split the input across the non-batch dimension**?
```
**Tensor Parallelism:**

**Forward pass:** need to compute Loss[B]

1. In[B, D] = **AllGather**(In[B, DY]) _(on critical path)_
2. Tmp[B, FY] = In[B, D] *D Win[D, FY] _(not sharded along contracting, so no comms)_
3. Out[B, D] {UY} = Tmp[B, FY] *F Wout[FY, D]
4. Out[B, DY] = **ReduceScatter**(Out[B, D] {UY}) _(on critical path)_
5. Loss[B] = …

**Backward pass:** need to compute dWout[FY, D], dWin[D, FY]

1. dOut[B, DY] = …
2. dOut[B, D] = **AllGather**(dOut[B, DY]) _(on critical path)_
3. dWout[FY, D] = Tmp[B, FY] *B dOut[B, D]
4. dTmp[B, FY] = dOut[B, D] *D Wout[FY, D] _(can throw away dOut[B, D] here)_
5. In[B, D] = **AllGather**(In[B, DY]) _(this can be skipped by sharing with (1) from the forward pass)_
6. dWin[D, FY] = In[B, D] *B dTmp[B, FY]
7. dIn[B, D] {UY} = dTmp[B, FY] *F Win[D, FY] _(needed for previous layers)_
8. dIn[B, DY] = **ReduceScatter**(dIn[B, D] {UY}) _(on critical path)_

```
![](https://jax-ml.github.io/scaling-book/assets/img/mixed-fsdp-model-parallelism.png)


### 4. Pipelining
- Split across **Layers**. 
- Problem: only $1/L$ of the devices are ever active at the same time. ← Microbatching is useful.
- **Microbatching**: Like CPU Pipelining, split batches. In training, because next batch needs updated weights of previous, needs to be microbatched instead