https://jax-ml.github.io/scaling-book/tpus/ 

### TPU
- A TPU is basically a compute core that specializes in matrix multiplication (called a TensorCore) attached to a stack of fast memory (called high-bandwidth memory or HBM).

![](https://jax-ml.github.io/scaling-book/assets/img/tpu-chip.png)

- **MXU (Matrix Multiply Unit)**: Calculates `bf16[8,256] @ bf16[256,256] -> f32[8,256]` every 4 cycles. Uses **[[Systolic Arrays]]**
- **VPU (Vector Processing Unit)**: Calculates general math (ReLU, pointwise addition using vectors...)
- **VMEM (Vector Memory)**: Programmer-controlled memory (like an L1/L2 cache but controlled)

### Memory

![](https://jax-ml.github.io/scaling-book/assets/img/tpu-bandwidth.png)


### TPU Networking

- **Toroidal connections** reduce the maximum distance between two nodes![](https://jax-ml.github.io/scaling-book/assets/img/ici-wraparound.png)

- **Difference from GPUs**: GPUs use a hierarchy of switches rather than local connections 
  ($O(log N)$) and is easier to send arbitrary data. TPUs use local connections and are cheap to implement and scale.