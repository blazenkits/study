https://jax-ml.github.io/scaling-book/gpus/ (Part 12)

## GPU

A ML GPU is a bunch of compute cores that specialize in matmul, connected to HBM.

[![](https://jax-ml.github.io/scaling-book/assets/gpu/gpu-diagram.png)](https://jax-ml.github.io/scaling-book/assets/gpu/gpu-diagram.png)
- Tensor core: Does matmul
- Vector ALU: Warp Scheduler
- L1 Cache: SMEM
- 
### Difference of CUDA Core and Tensor Core

- **CUDA Core**: ALU Inside the Warp Scheduler. 32 fp32 core per subpartition (4 sp per SM). Separate int32, fp64 cores. **1 arithmetic op/cycle. 말그대로 1cycle에 scalar operation 하나를 함**
	- Useful for Activation functions, pointwise vector operstions, reductions (sums)
- **Tensor Core**: Dedicated **matmul** unit. 


[![](https://jax-ml.github.io/scaling-book/assets/gpu/blackwell-sm.png)](https://jax-ml.github.io/scaling-book/assets/gpu/blackwell-sm.png)
	Architecture of a single SM, containing 4 subpartitions each with 1 TC and e.g. 32 fp32 CUDA cores

- CUDA uses **SIMT**, unlike TPUs' **SIMD** 

|              | SIMD                                                                  | SIMT                                                     |
| ------------ | --------------------------------------------------------------------- | -------------------------------------------------------- |
| Control flow | One program counter for the whole vector                              | Each thread logically has its own                        |
| Registers    | One wide register shared by all lanes                                 | Each thread sees its own scalar registers                |
| Branches     | Software uses masks or selects                                        | Hardware masks off inactive threads                      |
| Memory       | Usually contiguous loads, with gather/scatter as special instructions | Every load is naturally a gather, one address per thread |
Example:  
```
if (x[i] > 0) y[i] = f(x[i]);
else          y[i] = g(x[i]);
x[1] x[2] takes f, x[3] x[4] takes g

SIMT: 
Time                      T                     2T
1 ========================|
2 ========================|
3                         |=======================|
4                         |=======================|

SIMD: 
Time                      T                     2T
1 ========================O=======================X
2 ========================O=======================X
3 ========================X=======================O
4 ========================X=======================O

```

	 SIMD takes 2x the computation but time taken is same.

- **Warp**: Group of 32 threads running as one unit. (i.e. 32-wide SIMT)


### Memory

HBM > L2 > L1/SMEM > TMEM > Register

- **Register**: 16K entries per subpartition
	- 1 CUDA core (thread) can only access 256 registers
	- Worst case: only 64 threads (=full 2 warps) can be present per subpartition
	- Worst case: 8 warps per SM is maximum.

- **SMEM (L1 Cache)**: 256kB per SM
	- Can be used as either Shared Memory (Programmable) or Cache
	- Inputs to Tensor Core matmuls / activations

- **L2 Cache**: One 50MB (~5.5TB/s full duplex, 3x bidirectional)
	- Much slower
	- Cache only
- **HBM**: GiB range (~3.5TB/s H100, 8TB/s B200)

| GPU                           | TPU         | What is it?                           |
| ----------------------------- | ----------- | ------------------------------------- |
| Streaming Multiprocessor (SM) | Tensor Core | Core “cell” that contains other units |
| Warp Scheduler                | VPU         | SIMD vector arithmetic unit           |
| CUDA Core                     | VPU ALU     | SIMD ALU                              |
| SMEM (L1 Cache)               | VMEM        | Fast on-chip cache memory             |
| Tensor Core                   | MXU         | Matrix multiplication unit            |
| HBM (aka GMEM)                | HBM         | High bandwidth high capacity memory   |

### GPUs vs TPUs
- **GPUs are more modular**. Can do multiple operations in independent SMs, unlike TPUs where the compiler is important. Hard to understand internals.
- **GPUs are more powerful individually.**
- **TPUs have more cache.**

