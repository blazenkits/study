https://developer.nvidia.com/blog/even-easier-introduction-cuda/

- Learn CUDA
- Implement kernels in CUDA
- Implement FlashAttention in CUDA

![Grid block thread image indexing CUDA](https://developer-blogs.nvidia.com/wp-content/uploads/2017/01/Even-easier-intro-to-CUDA-image.png)

- **Grid-Stride Loop**
```cpp
__global__
void add(int n, float *x, float *y)
{
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    for (int i = index; i < n; i += stride)
        y[i] = x[i] + y[i];
}
```

Single-block: Add with `add<<<1, 256>>>(N, x, y)`:
![[Pasted image 20261229220144.png]]

Multi-block: Add with `add<<<(enough blocks to fit N), 256>>>(N, x, y);`
![[Pasted image 20261229220439.png]]
- This does not speed up the addition very well. Why? 
	- The computation is **memory-bound**.
	- The GPU virtual memory extends to system RAM. Thus when the kernel launches, pagefault causes the data to load into VRAM on demand. Inefficient!

- Solution: prefetch the data.
```cpp
cudaMemPrefetchAsync(x, N * sizeof(float), 0, 0);
cudaMemPrefetchAsync(y, N * sizeof(float), 0, 0);
```

![[Pasted image 20261229224244.png]]
- Over 100x speed increase!!!


### Tangent: Memory Allocation in CUDA

- CUDA는 virtual memory를 사용한다.
- 이 virtual memory는 프로세스의 system RAM도 addressible하다.
- CUDA Driver랑 OS는 동일한 virtual address를 공유한다. 다만 page table이 서로 다르다.
- 일반적으로 CPU가 VRAM을 address할수는 없다. 다만 BAR (ReBAR)을 통해 가능할 수도 있다.
- `cudaMallocManaged`로 GPU가 memory request를 하는 방법은 CPU virtual memory랑 동일하다. 다만 hierarchy에 system ram이 추가된다. 즉 Cache → VRAM → RAM. 차이점은 page 자체가 이사를 한다. VRAM에 page가 없을경우 pagefault가 일어나고 RAM에서 fetch한다. (느림)
-  CPU와 마찬가지로 권한이 없는 address를 요구할 경우 fault가 일어나 커널이 죽는다.


### Tangent: Workflow in CUDA
```cpp
cudaMemPrefetchAsync(x, size, 0, 0);     // job 1: move x
cudaMemPrefetchAsync(y, size, 0, 0);     // job 2: move y
add<<<numBlocks, blockSize>>>(N, x, y);  // job 3: runs after 1 and 2
cudaDeviceSynchronize();
```
- CPU는 job1 → job2 → job3 요청 이후 `cudaDeviceSynchronize()`에서 GPU가 처리가 끝날때까지 기다린다. GPU는 세 job를 in-order 처리한다. 즉 job 3 전에 x, y는 모두 VRAM에 있다.
