https://jax-ml.github.io/scaling-book/roofline/

Hardware limits how fast a given algorithm can run. There are many types of "roofline" constraints:

- Computation.
- Memory bandwidth (Intra-chip communication)
- Inter-chip communication

Normally, *computation* and *communication* can be overlapped. Thus the boundary for time analysis is
$$max(T_{math}, T_{comms}) \leq T_{math} + T_{comms} $$
- **Compute-Bound**: $T_{math} > T_{comms}$
- **Communication-Bound**: $T_{math} < T_{comms}$

#### Arithmetic Intensity
$$\begin{equation} \text{Arithmetic Intensity} =\frac{\text{Computation FLOPs}}{\text{Communication Bytes}} \end{equation}$$
- AI(Computation) > AI(Accelerator): Compute-bound.
- Optimal is at Intensity(Acceleratoy)

![[Pasted image 20261223172127.png]]

Roofline plot: at two different bandwidths ($BW_1$ and $BW_2$, with $BW_2$ a higher bandwidth. ) Left → Memory-bound, Right→ Compute-bound.

- Example: dot product: Multiply two $R^n$ bf16 vectors:  
$$\begin{equation} \text{Intensity}(\text{dot product}) = \frac{\text{Total FLOPs}}{\text{Total Bytes}} = \frac{N + N - 1}{2N + 2N + 2} = \frac{2N - 1}{4N + 2} \rightarrow \frac{1}{2} \end{equation}$$
- Example: matmul
	`(B,D) x (D, F) bf16` 
	 - Naive implementation: 
	 - Load `2BD + 2DF` bytes , write `2BF` bytes  
	 - Compute ~`2BDF` bytes 	 $$ \begin{equation}\therefore \text{Intensity}(\text{matmul}) = \frac{2BDF}{2BD + 2DF + 2BF} = \frac{BDF}{BD + DF + BF} \end{equation}$$
- Example: matmul split across two accelerators → Now depends on D.
	- Why? Most of the loading takes data transfer of finalized matrices independent of D, so higher D mostly impacts the total calculation

s

