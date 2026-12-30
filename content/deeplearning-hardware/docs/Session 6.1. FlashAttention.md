https://jax-ml.github.io/scaling-book/transformers/#appendix-a-how-does-flash-attention-work

https://arxiv.org/abs/2205.14135


### Problem.
- SDPA is $O(n^2)$ compute and memory so problematic in long contexts.
- Modern day agentic LLMs use long contexts. 

### Observations.
- Attention FLOPs become a problem when seqlen is large; i.e. $T > 8D$ (see [[Session 5. Transformers#Transformers]]) 
- **The full output of the Attention matrix need not be materialized.** Thus, compute a small chunk of the array.


![](https://jax-ml.github.io/scaling-book/assets/img/flash-algo.png)

### Idea.

- Calculate the block matrix. (Easy)
$$S = \begin{bmatrix} Q_1K_1^\top & Q_1K_2^\top \\ Q_2K_1^\top & Q_2K_2^\top \end{bmatrix} = \begin{bmatrix} S_{11} & S_{12} \\ S_{21} & S_{22} \end{bmatrix}$$
- The hard part is the softmax, because it requires summation over each row. In the original FlashAttention, we divide the output by the partial row's exponentiated sum of however far we calculated thus far, then for every block, we rescale the previous output of that row.
- The gist of the algorithm (disregarding scaling and numerical stabilization etc), for one row block, is
$$
\begin{aligned}  
\text{Load } & Q_1, K_1, V_1 \\  
S_{11} &\leftarrow Q_1 K_1^T \\  
l_1 &\leftarrow \text{rowsum}(\exp(S_{11})) \\  
O_1 &\leftarrow \frac{1}{l_1} \exp(S_{11})\, V_1 \\  
\text{Save } & O_1,\ l_1 \\[1em]  
\text{Load } & Q_1, K_2, V_2, O_1, l_1 \\  
S_{12} &\leftarrow Q_1 K_2^T \\  
l_1^{new} &\leftarrow l_1 + \text{rowsum}(\exp(S_{12})) \\  
O_1 &\leftarrow \frac{l_1}{l_1^{new}} O_1 + \frac{1}{l_1^{new}} \exp(S_{12})\, V_2 \\  
\text{Save } & O_1,\ l_1 \leftarrow l_1^{new}  
\end{aligned}  
$$ 
- The $P_{ij}$ etc in the algorithm is rescaling for numerical stabilization.
