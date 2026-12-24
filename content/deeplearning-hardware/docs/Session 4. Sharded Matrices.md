https://jax-ml.github.io/scaling-book/sharding/

**The problem**: Arrays may not  fit inside the HBM of a single TPU/GPU. 

### Sharding

- We split the data axes and TPU axes into a *mesh* (e.g. `{'X':8, 'Y': 2}`).
![](https://jax-ml.github.io/scaling-book/assets/img/sharding-colored1.png)

- Data chunks can be distributed in many ways across cores, using the following notation:

 - **Fully-replicated Form**: All devices have a gull copy of the matrix.
 ![295](https://jax-ml.github.io/scaling-book/assets/img/sharding-colored2.png)

- **$A[I_X, J]$** : Partition the data I-axis and split it into the processor x-axis. The y-axis gets replicated as it is unsharded.
![302](https://jax-ml.github.io/scaling-book/assets/img/sharding-colored3.png)

- General forms
![](https://jax-ml.github.io/scaling-book/assets/img/sharding-colored5.png)

### Computation with Sharded Matrices

 - **Element-wise operations** are easy as it can be done locally.
 - **Matrix multiplication** is harder.

#### matmul
- Sharding-dependent. For instance $\mathbf{A}[I_X, J] \cdot \mathbf{B}[J, K_Y] \rightarrow \mathbf{C}[I_X, K_Y]$ is easy as matmul can be done in place. Getting  $\mathbf{C}[I, K]$ (i.e. Full Replication) would need `AllGather` to share data.

> **Lemma 1**
> When multiplying sharded matrices, the computation is valid and the output follows the sharding of the inputs _unless_ the contracting dimension is sharded or both matrices are sharded along the same axis.

Self-note: This is akin to computing block matrices so it is obvious.

**Case 2**:  $$\mathbf{A}[I, J_X] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$
Naive method: We gather along J THEN calculate as whole.
$$\textbf{AllGather}_X \mathbf{A}[I, J_X] \rightarrow \mathbf{A}[I, J]$$
$$\mathbf{A}[I, J] \cdot \mathbf{B}[J, K] \rightarrow \mathbf{C}[I, K]$$

- AllGather: Remove sharding along an axis.
 $$\textbf{AllGather}_{XY}(A[I_{XY}, J]) \rightarrow A[I, J]$$

![](https://jax-ml.github.io/scaling-book/assets/img/all-gather.gif)

- Can be uni- or bi-directional
- Speed does not depend on how much the data is sharded. $T_{total} = \frac{V}{W_\text{ici}}$.

**Case 3**: 
$$\textbf{A}[I, J_X] \cdot \textbf{B}[J_X, K] \rightarrow C[I, K]$$
![[Pasted image 20261223232100.png|560]]

The resulting partial sum are outer product components of matmul, which when summed will be C.
$$\begin{align*} A[I, J_X] \cdot_\text{LOCAL} B[J_X, K] \rightarrow &\ C[I, K] \{ U_X \} \\ \textbf{AllReduce}_X C[I, K] \{ U_X \} \rightarrow &\ C[I, K] \end{align*}$$

- AllReduce is made of **ReduceScatter** and **AllGather**.
![[Pasted image 20261223234111.png|550]]
The above diagram shows $\text{ReduceScatter}: A[I_x. J]{U_Y} \rightarrow A[I_X, J_Y]$. Note that the individual partial sums are sharded and shared per row.



**Case 4**:  $$A[I_X, J] \cdot B[J, K_X] \rightarrow C[I_X, K_X]$$
This replicates the diagonal elements for each row and is invalid. An AllGather can be used:

$$\begin{align*} \textbf{AllGather}_X A[I_X, J] \rightarrow &\ A[I, J] \\ A[I, J] \cdot B[J, K_X] \rightarrow &\ C[I, K_X] \end{align*}$$

There is one more advanced communication methodology.

**AllToAll**: 
$$\textbf{AllToAll}_{X, J} A[I_X, J] \rightarrow A[I, J_X]$$

![](https://jax-ml.github.io/scaling-book/assets/img/all-to-all.gif)


**Question 7**이 좀 재미있다. 

![[Pasted image 20261224173851.png]]

일단 $F, D$ 자체가 1GiB이기 때문에 Completely sharded해야지 300MB 메모리 안에 담을 수 있다. 처음에는 다음 알고리즘을 생각했다.

```
			  In[B, Dx]    Win[Dx,Fy]    Wout[Fy, Dx]
  1) mul          \           /                |
			        [B, Fy]{Ux}                |
  2) AllReducex         |                      |
                      [B, Fy]                  |
  3) mul                    \                  /
                                 [B, Dx]{Uy}
  4) AllReducey                       |
                                 Out[B, Dx]
```

이 알고리즘의 경우 각 stage에서 

| Multiply by $W_{\text{in}}$  | $\frac{BDF}{XY}$ | $\frac{2BDF}{XY \cdot 1.97 \times 10^{14}}$ | ≈ 87 μs |
| ---------------------------- | ---------------- | ------------------------------------------- | ------- |
| AllReduce$_X$                | $\frac{BF}{Y}$   | $\frac{4BF}{Y \cdot 9 \times 10^{10}}$      | ≈ 93 μs |
| Multiply by $W_{\text{out}}$ | $\frac{BDF}{XY}$ | $\frac{2BDF}{XY \cdot 1.97 \times 10^{14}}$ | ≈ 87 μs |
| AllReduce$_Y$                | $\frac{BD}{X}$   | $\frac{4BD}{X \cdot 9 \times 10^{10}}$      | ≈ 23 μs |
정도의 시간이 걸린다. 하지만 문제 조건을 보면 $F>>D$ 이다. 즉 sharding을 F에 몰아서 
```
			  In[B, D]    Win[D,Fxy]    Wout[Fxy, D]
  1) mul          \           /              |
			         [B, Fxy]                |
  2) mul                    \                /
                                 [B, D]{Uxy}
  3) AllReducexy                       |
                                 Out[B, Dx]
```
로 할 경우 step 2에서 costly한 $(B, F)$ matrix를 communicate할 필요가 없기 때문에 efficient하다.

| Multiply by $W_{\text{in}}$  | $\frac{BDF}{XY}$ | $\frac{2BDF}{XY \cdot 1.97 \times 10^{14}}$ | ≈ 87 μs |
| ---------------------------- | ---------------- | ------------------------------------------- | ------- |
| Communication                | none             | 0                                           | 0 μs    |
| Multiply by $W_{\text{out}}$ | $\frac{BDF}{XY}$ | $\frac{2BDF}{XY \cdot 1.97 \times 10^{14}}$ | ≈ 87 μs |
| AllReduce$_{XY}$             | $BD$             | $\frac{4BD}{9 \times 10^{10}}$              | ≈ 47 μs |
**tldr**: Sharding the axis with significantly higher dimension is efficient.