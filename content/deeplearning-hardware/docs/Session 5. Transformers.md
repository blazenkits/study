https://jax-ml.github.io/scaling-book/transformers/

### Simple Products

Let us assume
$$\def \red#1{\textcolor{red}{#1}} \def \green#1{\textcolor{green}{#1}} \def \blue#1{\textcolor{blue}{#1}} \def \purple#1{\textcolor{purple}{#1}} \def \orange#1{\textcolor{orange}{#1}} \def \gray#1{\textcolor{gray}{#1}} \begin{array}{cc} \textrm{array} & \textrm{shape} \\ \hline x & \textrm{[P]} \\ y & \textrm{[P]} \\ A & \textrm{[N P]} \\ B & \textrm{[P M]} \\ \hline \end{array}$$
.
- Dot product: $2P$ ($2P-1$이지만 책에서는 근사.)
- $Ax: 2NP$
- $AB: 2PM$
- High dimensional tensors:
$$C[GHIJKL] @ D[GHMNKL] = Out[GHIJMN]$$
	Costs $2GHIJMNKL$ (multiply all unique alphabets)

$$\begin{array}{ccc} \textrm{Operation} & \textrm{FLOPs} & \textrm{Data} \\ \hline x \cdot y & 2P & 2P \\ A x & 2NP & NP + P \\ AB & 2NPM & NP + PM \\ [c_0,...,c_N] \cdot [d_0,...,d_N] & 2 \prod c_i \times \prod_{\substack{d_j \notin \blue{BATCH} \\ d_j \notin \red{CONTRACT}}} d_j & \prod c_i + \prod d_j \\ \hline \end{array}$$


### Simple Training

For $C=AB$, we have the backprop formula
$$\frac{\partial L}{\partial B} = \frac{\partial L}{\partial C}\frac{\partial C}{\partial B} = A^T \left(\frac{\partial L}{\partial C}\right)$$
which is a product of $[P N][N M]$  and costs $2NPM$.

A training process costs 1 forward run and 2 backwards run for $A, B$ each, so one forward operation 'layer' costs 3x in backprop. Thus we get the approximation
$$6 * \text{num parameters} * \text{num tokens}$$
.

### Transformers

![](https://jax-ml.github.io/scaling-book/assets/img/transformer-diagram.png)

The complexity analysis of Transformers can be seen in the book, but roughly
$$18BTDF \approx \text{(In)(MLP~Hidden ~Dim)(no of matrices)} ~~~(MLP)\\
12BTD(N+K)H\approx \text{(In)(Attention~Dim)(Total~Projection~Matrices)}~~ (Projection)\\
12BT^2NH\approx (Dot~Product)
$$

Neglecting SDPA cost:
$$\begin{align*} (18BTDF + 12BTD(N+K)H)L = 6 *BT * (3DF + 2D(N+K)H)L \\ = 6 * \textrm{num tokens} * \textrm{parameter count} \end{align*}$$

In smaller models, weight matmul dominates. For instance when $F=4D$, $D=NH$, $N=K$, 

$$\small{\frac{\textrm{attention FLOPs}}{\textrm{matmul FLOPs}} = \frac{12BT^2NH}{18BTDF + 24BTDNH} = \frac{12BT^2D}{4*18 BTD^2 + 24 BTD^2} = \frac{12BT^2D}{96 BTD^2} = \frac{T}{8D}}$$

Thus only when sequence length $T$ > 8 * Dimension  does the SDPA dominate.


### Miscellaneous Math

#### Sparsity and MoE
![](https://jax-ml.github.io/scaling-book/assets/img/moe.png)

- Out of $E$ experts, only $k$ are activated. (e.g. DeepSeek v3: $k=8, E=256$)
- The **sparsity** of the model is $E/k$. 


#### Gradient Checkpointing

These are strategies to save the **activations** for each layer in backprop.
1. Save *nothing*: for layer N, we need to recompute layers 1~N, meaning
   $1 + 2 + ... + N \approx N^2/2$  forward passes. Costs $O(n^2)$.
2. Save *everything*: we need only do backprop, but requires $O(n_{\text{layers}} \times \text{activations per layer which include that param (hidden dim * nodes)})$ .
3. **Block remat**: 1 checkpoint per layer.
4. Save only big matmuls.

