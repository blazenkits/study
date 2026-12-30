https://jax-ml.github.io/scaling-book/inference/
### Memory issues of KV Cache
$$\text{KV cache size} = 2 \cdot \text{bytes per float} \cdot H \cdot K \cdot L \cdot T$$
(H: dim of each head, K: # of heads (therefore HK vectors per token per layer), L: layers, T: token length)

- KV caches can use memory very quickly. For instance, in LLaMA-13B at bf16, 
$$40\ (K) \times 128\ (H) \times 40\ (L) \times 2\ (\text{bytes}) \times 2 = 819 \text{KB per Token}$$
	so a 8k context may cost 6.7GB.

How to mitigate?
- Use **MQA/GQA**: Use shared KV heads for N queries, reduces KV cache by N times
- Local attention layers: Let some attentions attend  only to the past k tokens. 
	- This means masking the attention to the diagonal-ish entries
- Share KV caches across layers (learned in training)
- Quantization
- Don't store paddings. If you used 500 tokens, don't store the max seqlen for every request.

 **Ragged reads**: in one batch:
```
don't store 
[ a b . . . . . .
  c d e f . . . .
  g h i j k l m n
]

store [a b c d e f g h i j k l m n] 
 
read
A: a b . . . . . .     read 2, stop
B: c d e f . . . .     read 4, stop
C: x x x x x x x x     read all 8
```

**PagedAttention**: Manage KV caches like paging.
- Problem with fragmentation: like OS processes, multi-request LLM serving can cause fragmentation.
```
[ A: 3000 ][ B: 2000 ][ C: 3000 ][ D: 2000 ]
	 A, C finish and KV is freed
[ free 3000 ][ B: 2000 ][ free 3000 ][ D: 2000 ]
   -> New request of size 6000 has nowhere to live in HBM
```

- **Bigger problem with LLMs**: No guarantee on answer size!
	Naive way would be to just allocate max size, which causes high internal fragmentation akin to traditional systems.

So use paging!!!
