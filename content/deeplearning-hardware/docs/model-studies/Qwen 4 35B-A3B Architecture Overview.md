![Qwen4 35B-A3B architecture diagram](https://sebastianraschka.com/llm-architecture-gallery/images/architectures/qwen4-35b-a3b.webp)
(Source: https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/)

최근 매우 인기있는 Qwen4 35B-A3B 모델의 구조를 조사해봤다. 스펙을 나열하기보다는 기존 LLM과의 다른 점과 흥미로운 점을 위주로 기술하겠다.

일단 구조 자체는 ~~당연히~~ Transformers with Residual Streams 기반이고,  GPT-2와 같은 "정석 Transformers"에 비해 3가지 정도 특징이 있는 것 같다.

- **n-gram embedding**: 단순 RoPE를 넘어 아예 n개의 토큰을 한꺼번에 묶어 벡터로 저장한 대규모 lookup table이다. Embedding을 대체하는 것은 아니고 layer 2에 삽입되어 더 많은 정보를 제공한다.

- **Gated Residual**: 단순 Residual Stream   $x\leftarrow x+F(x)$를 넘어, 
  아예 4개의 Residual Stream $R_1, R_2, R_3, R_4$ 을 만들어버린다. 즉
   $R_i\leftarrow R_i+s_i F(R_1,R_2,R_3,R_4)$ 인 셈이다. $s_i$는 learned parameter로 게이트의 역할을 한다.

- **Qwen Sparse Attention and Gated DeltaNet**: Gated DeltaNet는 기존 Qwen3 계열에서도 본 것이지만,  QSA는 main attention에서 계산되는 토큰의 수를 2048로 제한한 후 Indexer가 그 2048개의 관련있는 토큰을 선택적으로 골라 계산 효율성을 늘린다.  

Layer 1만 보자. 가독성을 위해 파라미터는 $[w]$ 처럼 표기하겠다.
1. Embedding	$$\text{Token ("Hi") → Embedding } e \in\mathbb{R}^{2048}$$ 
2. Create residual streams	$$R_1 = R_2 = R_3 = R_4 = e$$
3. **GR Read**: Attention operation을 위해 게이트 $G_i$를 이용해 flatten한다. $$x\in\mathbb{R}^{2048} = \frac{1}{4}\sum_{i=1}^4 [G_i] \odot \text{RMSNorm}(R_i)$$
4. **Attention**: 추후 설명. 지금은 Black box로 $$y\in\mathbb{R}^{2048}=\text{Attention}(x)$$라 하자.

5. **GR Write**: 각각의 게이트 $s_i$를 통해 선택적으로 residual branch를 업뎃$$R_i \leftarrow R_i + [s_i] \cdot y$$
6. **GR Read → MoE → GR Write**: 위와 동일한데 Attention을 MoE Output로 바꾼다. 
즉 한 Layer은 
$$R_1, R_2, R_3, R_4 \in\mathbb{R}^{2048} \leftarrow F(R_1, R_2, R_3, R_4)$$
인 셈.

---

이제 Layer 2로 진행하는데 여기 **n-gram embedding**이 추가된다. 
- 예로 지금 1word=1token이고 컨텍스트가 `I, love, New, York`라 하자.

- n-gram은 해시로 이루어진다. 현재 토큰 $t_0\in \mathbb{R}=\text{York}, t_1\in\mathbb{R}=\text{New}, t_2\in\mathbb{R}=\text{love}$
라 하면 bigram, trigram에 해당하는 lookup subtable $$T^1_1, ... T^1_8, T^2_1, ...,T^2_8: \{0, 1, ..., |T_i^j|-1\} \rightarrow \mathbb{R} ^{128}$$
이 존재하고 총 16개 해시함수들 $$h^1_i : (t_0, t_1)\rightarrow \{0, 1, ..., |T_i^1|-1\} ~~~\{i=0,1,...,7\}\\
h^2_i: (t_0, t_1,t_2) \rightarrow \{0, 1, ..., |T_i^2|-1\}~~~\{i=0,1,...,7\}$$
이 있다. (해시함수는 별게 아니라 learned sum을 modulo prime ~ 10,000,000이다.)
결과적으로 $$\text{n-gram}(t_0, t_1, t_2; \{h_i^j\})=\text{concatenate}(\{h_i^j\}) \in \mathbb{R}^{128 \cdot 16}= \mathbb{R}^{2048}$$
이고 GR Write랑 동일하게
$$R_i \leftarrow R_i + [g_i]\, v$$
로 각 residual branch에 더해진다. 

---
### Attention

크게 두가지로 나누어진다.

- **Gated Deltanet (30/40)** 전형적인 DeltaNet이다. SDPA의 $O(n)$ per-token generation complexity, KV cache complexity를 해소하기 위한 linear attention의 일종으로 Qwen3 시절부터 꽤 많이 썼다. 부연설명하진 않을것이다. 

- **Qwen Sparse Attention (10/40)** SDPA마저도 과거 토큰 블록의 일부만을 계산하는 방법으로 효율을 올렸다. 구조는 계산할 블록을 구하는 **Indexer**과 **Main Attention**이 나누어진다.

	1. 일단, 과거 토큰을 4개씩 묶는다. 이를 한 block이라 한다. 이를 Indexer의 projection matrix를 통해  $Q_I^h, K_I \in\mathbb{R}^{seqlen\times128}$를 만든다. ($Q_I^h$는 GQA 식이여서 $h=0,1,2,3$ 총 4개가 있다.)

	2. 각 블록마다 $K_I$를 평균을 내서 그 **블록의 key** $k_b$를 만든다.  $$k_b=\text{avg}(K_{I[4i:4i+3]})$$
	3. 그 블록의  점수를 다음과 같이 구한다. $$I_{t,b} = \sum_{h=1}^{4} \text{ReLU}\big(\langle q_t^h, \bar k_b\rangle\big)$$
	   (즉, $I\in\mathbb{R}^{seqlen\times seqlen/4}$. 각 원소 $I_{t,b}$는 Block b가 Token t와 얼마나 관련이 있는지를 계산한다.)
	4. autoregressive attention처럼 각 token이 이전 블록만을 볼 수 있게 마스킹.
	5. 각 row별로 top-512 sampling. (즉, 각 token별로 가장 관련있는 512개 블록을 고름.)
	6. 이 블록 (+ 자기 자신)만을 가지고 main attention 계산. (즉 나머지는 $-\infty$로 마스킹)
		
		따라서, 흥미롭게도 main attention의 per-token generation 계산복잡도는 $O(1)$ 이다. 정확히 512 block, 즉 2048 token만을 계산한다. indexer가  $O(n)$ 을 맞는다. 
		
		그런데 indexer는 main attention보다 **훨씬 싸다**. block로 4x reduction, head size 자체로 8x reduction이 되기 때문이다. 따라서 projection을 2번 하는 overhead를 main attention을 $O(1)$로 하여 justify한 것이다. 

∎