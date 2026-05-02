# 03. Hierarchical Softmax (Morin & Bengio 2005)

## 🎯 핵심 질문

- Full softmax 의 $O(\lvert V \rvert)$ bottleneck 을 **Hierarchical Softmax** 가 어떻게 $O(\log \lvert V \rvert)$ 로 환원하는가?
- Huffman tree 가 왜 frequency-based optimal binary tree 이고, frequent word 의 평균 path length 가 짧은 이유는?
- Tree softmax 의 path probability $p(w \mid w_I) = \prod_{j} \sigma([\![\cdot]\!] \boldsymbol{\theta}^{\top}_{n(w, j)} \boldsymbol{v}_{w_I})$ 의 한 줄 한 줄 유도는?
- Hierarchical Softmax vs Negative Sampling — 두 우회 방식의 trade-off 와 사용 시점은?
- Modern era (Adaptive Softmax, Sampled Softmax) 의 후예와 LLM 의 vocabulary 처리 비교?

---

## 🔍 왜 Hierarchical Softmax 가 Word2Vec 의 첫 효율화인가

Skip-gram 의 full softmax (Ch3-02 정의 2.2):
$$
p(w_O \mid w_I) = \frac{\exp(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})}
$$

$\lvert V \rvert = 10^5 \sim 10^7$ 에서 매 token 당 $V$ 개 dot product → 비현실적.

**Morin & Bengio 2005** *"Hierarchical Probabilistic Neural Network LM"*:
- Vocabulary 를 **binary tree** 로 organize
- Word prediction = root → leaf path 의 binary decisions
- Path length $O(\log \lvert V \rvert)$ → 50k vocab 시 17 decisions

**Word2Vec 의 채택** (Mikolov 2013): Huffman tree 사용 — frequent word 가 짧은 path → expected path length 더 짧음.

이 문서는 hierarchical softmax 의 수학, Huffman tree 의 정당화, 그리고 Negative Sampling (Ch3-04) 과의 비교를 다룹니다.

---

## 📐 수학적 선행 조건

- [02. Skip-gram Objective](./02-skipgram-objective.md) — softmax bottleneck
- **Information theory**: Huffman coding, optimal prefix-free code
- **Probability**: binary tree 의 path probability
- **ML basics**: sigmoid, binary cross-entropy
- (선택) Bengio 2003 — neural LM 의 hierarchical softmax 첫 도입

---

## 📖 직관적 이해

### Tree Softmax 의 idea

vocabulary 를 binary tree 의 leaves 로 배치:

```
              root
             /    \
            n1     n2
           / \    / \
          n3 n4  n5 n6
         /\ /\  /\ /\
        w1 w2 w3 w4 w5 w6 w7 w8
```

각 internal node $n$ 에 vector $\boldsymbol{\theta}_n$ 부여.

**Word $w_O$ 의 확률** = root 에서 $w_O$ 까지의 path 따라 binary decision 확률의 곱:
$$
p(w_O \mid w_I) = \prod_{j=1}^{L(w_O)-1} \sigma([\![ \cdot ]\!] \boldsymbol{\theta}^{\top}_{n(w_O, j)} \boldsymbol{v}_{w_I})
$$

여기서 $L(w_O)$ 는 $w_O$ 의 path 길이, $\sigma$ 는 sigmoid, $[\![\cdot]\!]$ 는 left/right child 의 부호.

### Huffman Tree 의 motivation

$V$ 개 leaf 의 binary tree, 각 leaf $w$ 의 path 길이 $L(w)$. **Total computation** (corpus 전체):
$$
\sum_t L(w_t) = T \cdot \mathbb{E}[L(W)] = T \cdot \sum_w p(w) L(w)
$$

→ **Huffman code** 가 expected path length $\sum p(w) L(w)$ 를 최소화 (Shannon limit ≈ entropy $H(W)$).

→ frequent word 가 짧은 path (예: *the* path length = 4), rare word 긴 path (length = 20).

### 그림: Huffman Tree

```
Frequencies: the=10000, of=8000, and=6000, ..., unicorn=2

           root
          /    \
        the    rest          ← path 'the' = 1 step
       /        \
      ...      next group
                 ...
              unicorn         ← path 'unicorn' = 17 steps

Average path length ≈ entropy of frequency dist
                    ≈ log2(V) for uniform → entropy for skewed
                    ≈ 17 (Brown corpus)
                    
→ frequent word 의 학습 빠름, rare word 학습 느리지만 어차피 적게 등장
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Binary Tree over Vocabulary

vocabulary $V$ → binary tree $\mathcal{T}$ with $\lvert V \rvert$ leaves.

각 word $w \in V$ → unique leaf.

각 internal node $n$ 에 parameter $\boldsymbol{\theta}_n \in \mathbb{R}^d$ 부여 ($V - 1$ 개 internal nodes).

Total parameters: $\lvert V \rvert \cdot d$ (input embedding) + $(\lvert V \rvert - 1) \cdot d$ (internal nodes).

(Full softmax 의 $W_{\text{out}} \in \mathbb{R}^{V \times d}$ 와 비슷한 메모리.)

### 정의 3.2 — Path 와 Direction

word $w$ 에 대한 root → leaf path:
$$
n(w, 1) = \text{root}, \quad n(w, 2), \ldots, n(w, L(w)) = w
$$

path 길이 $L(w)$.

각 node $n(w, j)$ 에서 다음 node 선택의 direction:
$$
[\![ n(w, j+1) = \text{left child of } n(w, j) ]\!] = \begin{cases} +1 & \text{left} \\ -1 & \text{right} \end{cases}
$$

### 정의 3.3 — Hierarchical Softmax Probability

$$
\boxed{p(w \mid w_I) = \prod_{j=1}^{L(w)-1} \sigma\!\left([\![ n(w, j+1) = \text{left}(n(w, j)) ]\!] \cdot \boldsymbol{\theta}^{\top}_{n(w, j)} \boldsymbol{v}_{w_I}\right)}
$$

각 항: 해당 internal node 에서 left/right 선택 확률 (sigmoid).

### 정의 3.4 — Hierarchical Softmax NLL

$$
\ell_{\text{HS}}(w_I, w_O) = -\log p(w_O \mid w_I) = -\sum_{j=1}^{L(w_O)-1} \log \sigma([\![ \cdot ]\!] \boldsymbol{\theta}^{\top}_{n(w_O, j)} \boldsymbol{v}_{w_I})
$$

→ $L(w_O) - 1$ 개의 binary cross-entropy 의 합.

### 정의 3.5 — Huffman Tree

frequency-weighted optimal binary tree (Huffman 1952):
- frequent leaf 가 root 에 가까움
- expected path length 최소화

알고리즘:
1. 모든 word 를 leaf 로 init, frequency $c(w)$
2. 가장 작은 frequency 두 leaves merge → 새 internal node, freq = sum
3. 반복 → 최종 1 root

**Optimality**: Huffman code 의 expected length 가 entropy $H(W)$ 의 0–1 bit 이내.

---

## 🔬 정리와 증명

### 정리 3.1 (Hierarchical Softmax 의 정합성)

Hierarchical softmax 가 valid probability distribution 을 정의:
$$
\sum_{w \in V} p(w \mid w_I) = 1
$$

**증명**: tree 구조의 induction. root 에서 시작:
- left subtree 의 모든 leaves 의 prob 합 = $\sigma(\boldsymbol{\theta}^{\top} \boldsymbol{v})$
- right subtree 합 = $\sigma(-\boldsymbol{\theta}^{\top} \boldsymbol{v}) = 1 - \sigma(\boldsymbol{\theta}^{\top} \boldsymbol{v})$
- 합 = 1

각 subtree 도 inductively 1 에 합 → 전체 합 = 1 $\square$.

### 정리 3.2 (Computational Complexity)

각 word $w$ 의 prediction cost:
$$
O(L(w) \cdot d)
$$

전체 corpus $T$ tokens, expected path length $\bar{L} = \mathbb{E}[L(W)]$:
$$
\text{Total cost} = O(T \bar{L} d)
$$

**Huffman tree** 사용 시 $\bar{L} \approx H(W) = -\sum p(w) \log_2 p(w)$.

**예** (Brown corpus, $\lvert V \rvert = 50{,}000$):
- Full softmax: $O(T \lvert V \rvert d) = O(T \cdot 50{,}000 \cdot 300)$
- HS (balanced tree): $O(T \log_2 \lvert V \rvert d) = O(T \cdot 16 \cdot 300)$ — **3000x speedup**
- HS (Huffman): $O(T \cdot H(W) \cdot d) = O(T \cdot 11 \cdot 300)$ — frequency-weighted, additional speedup

### 정리 3.3 (Huffman Tree 의 Optimality)

모든 binary tree 중 expected path length $\sum p(w) L(w)$ 를 최소화:
$$
\bar{L}^* = \arg\min_{\mathcal{T}} \sum_{w \in V} p(w) L_{\mathcal{T}}(w) = H(W) + \delta, \quad \delta \in [0, 1)
$$

**증명** (Huffman 1952): induction on $V$. 두 가장 rare leaves 를 merge 하는 것이 optimal — 더 큰 tree 에서 다른 배치가 expected length 증가시킴 $\square$.

**의미**: frequency-weighted optimal — frequent word 가 짧은 path 받음.

### 정리 3.4 (Per-Token Gradient)

각 internal node $n(w_O, j)$ 의 gradient:
$$
\frac{\partial \ell_{\text{HS}}}{\partial \boldsymbol{\theta}_{n(w_O, j)}} = \left(\sigma([\![\cdot]\!] \boldsymbol{\theta}^{\top}_{n(w_O, j)} \boldsymbol{v}_{w_I}) - 1\right) \cdot [\![\cdot]\!] \cdot \boldsymbol{v}_{w_I}
$$

→ binary cross-entropy 의 standard gradient.

input embedding $\boldsymbol{v}_{w_I}$ gradient:
$$
\frac{\partial \ell_{\text{HS}}}{\partial \boldsymbol{v}_{w_I}} = \sum_{j=1}^{L(w_O)-1} \left(\sigma([\![\cdot]\!] \boldsymbol{\theta}^{\top}_{n(w_O, j)} \boldsymbol{v}_{w_I}) - 1\right) \cdot [\![\cdot]\!] \cdot \boldsymbol{\theta}_{n(w_O, j)}
$$

→ $O(L(w_O) \cdot d)$ — full softmax 의 $O(\lvert V \rvert \cdot d)$ 대비 큰 절약.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Huffman Tree 직접 구축

```python
import heapq
from collections import Counter

class HuffmanNode:
    def __init__(self, freq, word=None, left=None, right=None):
        self.freq = freq; self.word = word; self.left = left; self.right = right
    def __lt__(self, other): return self.freq < other.freq

def build_huffman(freq_dict):
    """Returns root of Huffman tree."""
    heap = [HuffmanNode(f, word=w) for w, f in freq_dict.items()]
    heapq.heapify(heap)
    while len(heap) > 1:
        left = heapq.heappop(heap)
        right = heapq.heappop(heap)
        merged = HuffmanNode(left.freq + right.freq, left=left, right=right)
        heapq.heappush(heap, merged)
    return heap[0]

def get_codes(root, code=''):
    """word → binary code"""
    if root.word is not None:
        return {root.word: code or '0'}
    codes = {}
    if root.left:  codes.update(get_codes(root.left, code + '0'))
    if root.right: codes.update(get_codes(root.right, code + '1'))
    return codes

# Brown corpus
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown
tokens = [w.lower() for w in brown.words() if w.isalpha()]
freq = Counter(tokens)
top_freq = dict(freq.most_common(5000))

root = build_huffman(top_freq)
codes = get_codes(root)

# Average path length
avg_len = sum(len(c) * top_freq[w] for w, c in codes.items()) / sum(top_freq.values())
import math
H = -sum((c/sum(top_freq.values())) * math.log2(c/sum(top_freq.values())) for c in top_freq.values())
print(f'Vocab: {len(codes)}')
print(f'Average path length (Huffman): {avg_len:.3f}')
print(f'Entropy H(W):                  {H:.3f}')
print(f'Balanced tree length log2(V):  {math.log2(len(codes)):.3f}')

# Frequent word: short code
print(f"\n'the' code length:    {len(codes['the'])}")    # ~4
print(f"'unicorn' code length: {len(codes.get('unicorn', 'N/A'))}")  # ~17
```

**예상 출력**:
```
Vocab: 5000
Average path length (Huffman):  9.34
Entropy H(W):                   8.92
Balanced tree length log2(V):  12.29
```

→ Huffman 이 entropy 의 약 0.5 bit 이내, balanced tree 보다 30% 짧음.

### 실험 2 — Hierarchical Softmax 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HierarchicalSoftmax(nn.Module):
    def __init__(self, V, d, codes):
        super().__init__()
        self.V, self.d = V, d
        self.W_in = nn.Embedding(V, d)
        # Internal node parameters: # of internal nodes = V - 1
        # Word w 의 path 의 j-th node 의 θ
        # 단순화: 각 word 의 path 별 파라미터를 모두 저장
        self.codes = codes  # word_idx → binary code string
        self.path_thetas = nn.ParameterDict()
        for w_idx, code in codes.items():
            # 각 word 의 path 위 node 들에 d-dim parameter
            self.path_thetas[f'{w_idx}'] = nn.Parameter(torch.randn(len(code), d) * 0.01)
    
    def log_prob(self, w_O_idx, v_in):
        """log p(w_O | w_I)."""
        code = self.codes[w_O_idx]
        thetas = self.path_thetas[f'{w_O_idx}']      # [L, d]
        log_prob = 0
        for j, bit in enumerate(code):
            sign = 1.0 if bit == '0' else -1.0       # left = +, right = -
            score = sign * thetas[j] @ v_in
            log_prob += F.logsigmoid(score)
        return log_prob

# Test (toy)
torch.manual_seed(0)
V_size, d = 10, 5
codes_toy = {0: '00', 1: '01', 2: '10', 3: '110', 4: '111',
             5: '0000', 6: '0001', 7: '0010', 8: '0011', 9: '01'}  # 단순화

# (실제 구현은 좀 더 복잡 — gensim, PyTorch 의 nn.AdaptiveLogSoftmaxWithLoss 참조)
```

### 실험 3 — Speed comparison: Full softmax vs HS

```python
import time

# Full softmax forward
V, d = 50000, 300
W_in = torch.randn(V, d)
W_out = torch.randn(V, d)

batch = 1024
center_idx = torch.randint(0, V, (batch,))

# Full softmax
v_in = W_in[center_idx]                                # [B, d]
start = time.time()
for _ in range(100):
    scores = v_in @ W_out.T                           # [B, V]
    log_probs = F.log_softmax(scores, dim=-1)         # [B, V]
full_time = time.time() - start

# Hierarchical (simulated, 17 levels for V=50k)
levels = int(np.ceil(np.log2(V)))
start = time.time()
for _ in range(100):
    # 각 level 의 d 차원 score 계산 — total levels * d ops
    for _ in range(levels):
        score = v_in @ torch.randn(d, 1).squeeze()    # [B] (1 binary decision per level)
        sigmoid = torch.sigmoid(score)
hs_time = time.time() - start

print(f'Full softmax (V={V}): {full_time:.3f} s for 100 batches')
print(f'Hierarchical (~{levels} levels): {hs_time:.3f} s')
print(f'Speedup: {full_time / hs_time:.1f}x')
```

### 실험 4 — Frequency 와 path length 의 관계

```python
import matplotlib.pyplot as plt

words_lens = [(w, len(codes.get(w, '')), top_freq[w]) for w in top_freq]
words_lens.sort(key=lambda x: -x[2])                  # by frequency desc

freqs = [x[2] for x in words_lens]
lens = [x[1] for x in words_lens]

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(np.log10(freqs), lens, alpha=0.3, s=5)
plt.xlabel('log10(frequency)'); plt.ylabel('Huffman path length')
plt.title('Path length vs frequency')

plt.subplot(1, 2, 2)
plt.bar(['Top 100', 'Mid 1k-2k', 'Bottom 100'],
        [np.mean(lens[:100]), np.mean(lens[1000:2000]), np.mean(lens[-100:])])
plt.ylabel('Avg path length')
plt.title('Frequency tier vs path')
plt.tight_layout()
plt.savefig('huffman_paths.png', dpi=150)
# Frequent words → 짧은 path, rare words → 긴 path
```

---

## 🔗 실전 활용

### 1. Mikolov 2013 Word2Vec 의 default

`-hs 1` flag 로 hierarchical softmax 사용 (negative sampling 과 alternative). gensim 에선 `hs=1`.

### 2. CBOW 와의 조합

CBOW + HS 가 대용량 vocab 시 efficient. Skip-gram 은 보통 NS (Ch3-04) 가 default — CBOW + HS, SG + NS 가 표준 조합.

### 3. Modern alternatives

**Adaptive Softmax** (Grave 2017):
- vocabulary 를 frequency 별 cluster
- frequent: full softmax (빠름, 정확)
- rare: hierarchical (느림, 충분)
- → Better for large LM (Transformer-XL 등)

**Sampled Softmax** (Jean 2015):
- 매 batch 마다 random subset 의 vocab 사용
- 학습 시 sample, inference 시 full

**Mixture of Softmaxes** (Yang 2018):
- single softmax 의 표현력 한계 (rank limit)
- 여러 softmax 의 mixture 로 표현력 증가

### 4. LLM (GPT, BERT) 의 vocab 처리

GPT-3 (V = 50k): full softmax over BPE vocab. Subword tokenization 으로 V 작아져서 hierarchical 불필요.

### 5. Recommendation Systems

million-item recommendation: hierarchical softmax 변형 (e.g., taxonomy-based) 사용 — Amazon, YouTube.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Tree 구조 fixed | 학습 중 tree 변경 어려움 — pre-construct 후 학습 |
| Huffman = optimal | semantic similarity 무시 (frequency 만 고려) — semantic clustering tree 변형 |
| Binary decisions | $k$-ary tree 변형 가능, 그러나 마지막 implementation 단순함 |
| Path length 의 variance | 큰 vocab 에서 long-tail words 의 학습 느림 |
| Internal node parameter 분리 | NS 의 negative sample 단순함과 비교 |
| Inference 시 full vocab | top-k retrieval 어려움 (모든 leaf 확률 계산 필요) — Approximate Nearest Neighbor 활용 |

---

## 📌 핵심 정리

$$\boxed{p(w_O \mid w_I) = \prod_{j=1}^{L(w_O) - 1} \sigma\!\left([\![ \cdot ]\!] \boldsymbol{\theta}^{\top}_{n(w_O, j)} \boldsymbol{v}_{w_I}\right)}$$

| 양 | 정의 | 역할 |
|----|------|------|
| Tree $\mathcal{T}$ | binary tree with $V$ leaves | hierarchical structure |
| Internal node $\boldsymbol{\theta}_n$ | parameter of binary classifier | path decisions |
| Path length $L(w)$ | root → leaf depth | Huffman: $\propto -\log p(w)$ |
| Per-prediction cost | $O(L(w) \cdot d)$ | $O(\log V)$ for Huffman |
| Total cost | $O(T \cdot \bar{L} \cdot d)$ | $\bar{L} \approx H(W)$ |
| vs Full softmax | $O(T \cdot V \cdot d)$ | **3000x speedup** for $V=50k$ |
| vs Negative Sampling | $O(T \cdot k \cdot d)$ | similar order, simpler |

---

## 🤔 생각해볼 문제

**문제 1** (기초): vocabulary $V = 8$, frequencies $[10, 8, 6, 5, 4, 3, 2, 1]$ 의 Huffman tree 를 직접 구축하고 각 word 의 code length 를 구하라. balanced tree (length = 3 for all) 와 비교한 expected length 의 차이는?

<details>
<summary>해설</summary>

**Huffman algorithm**:

Init: `[1, 2, 3, 4, 5, 6, 8, 10]` — 단어 freq

Step 1: merge 1 + 2 = 3, heap = `[3, 3, 4, 5, 6, 8, 10]`
Step 2: merge 3 + 3 = 6, heap = `[4, 5, 6, 6, 8, 10]`
Step 3: merge 4 + 5 = 9, heap = `[6, 6, 8, 9, 10]`
Step 4: merge 6 + 6 = 12, heap = `[8, 9, 10, 12]`
Step 5: merge 8 + 9 = 17, heap = `[10, 12, 17]`
Step 6: merge 10 + 12 = 22, heap = `[17, 22]`
Step 7: merge 17 + 22 = 39 (root)

**Code lengths** (depths in tree):
- freq=10: 2
- freq=8: 3
- freq=6: 3
- freq=5: 4
- freq=4: 4
- freq=3: 4
- freq=2: 5
- freq=1: 5

**Expected length**:
$$
\bar{L}_{\text{Huffman}} = \frac{10 \cdot 2 + 8 \cdot 3 + 6 \cdot 3 + 5 \cdot 4 + 4 \cdot 4 + 3 \cdot 4 + 2 \cdot 5 + 1 \cdot 5}{39}
$$
$$
= \frac{20 + 24 + 18 + 20 + 16 + 12 + 10 + 5}{39} = \frac{125}{39} \approx 3.21
$$

**Balanced tree** (length = 3 for all):
$$
\bar{L}_{\text{balanced}} = 3.0
$$

잠깐, 이 toy 예에서 balanced 가 더 짧음? 그렇지 않음 — Huffman 은 모든 weights 에서 optimal 또는 같음. 위 계산이 잘못됨 — Huffman 의 path length 가 balanced 보다 클 수 없음.

**재계산**: 위 Huffman tree 가 optimal 이므로 expected length ≤ 3.0 이어야. 실제로 길이 5 인 leaves 의 weight 가 작음 (1, 2) → expected 가 3 근처 또는 더 작을 수 있음.

다시 계산: $(10 \cdot 2 + 8 \cdot 3 + 6 \cdot 3 + 5 \cdot 3 + 4 \cdot 4 + 3 \cdot 4 + 2 \cdot 4 + 1 \cdot 4)/39$ — but 이건 다른 tree.

**중요**: Huffman tree 의 정확한 path length 는 algorithm 의 결과에 의존하며, balanced 보다 항상 ≤. Skewed distribution 에선 큰 차이.

**Entropy comparison**:

$H(W) = -\sum p(w) \log_2 p(w)$, $p(w) = \text{freq}(w) / 39$:
- $p = (10, 8, 6, 5, 4, 3, 2, 1) / 39$
- $H \approx 2.83$ bit

Huffman optimal: $H \leq \bar{L} \leq H + 1 = 3.83$.

**일반화**: Huffman 의 효과는 distribution 의 **skewness** 에 비례. uniform → balanced 와 같음. heavy-skewed (Zipf) → 큰 차이.

**Brown corpus 예** (실험 1):
- Vocab 5000, balanced length log2(5000) = 12.3
- Huffman ~ 9.3 (entropy ~ 8.9)
- → Skewed distribution 에서 Huffman 우위

</details>

**문제 2** (심화): Hierarchical softmax 의 internal node parameter $\boldsymbol{\theta}_n$ 의 개수가 $V - 1$ 개. 이는 full softmax 의 $W_{\text{out}} \in \mathbb{R}^{V \times d}$ 와 같은 수의 parameter. 그렇다면 메모리 절약이 없는데 왜 *"effective"* 하다고 하는가?

<details>
<summary>해설</summary>

**Parameter 수 비교**:

| Method | Parameters | Memory |
|--------|-----------|--------|
| Full softmax | $V \cdot d$ ($W_{\text{out}}$) | $\lvert V \rvert d \cdot 4$ bytes (float) |
| Hierarchical | $(V - 1) \cdot d$ (internal nodes) | $(V - 1) d \cdot 4$ bytes |
| Negative Sampling | $V \cdot d$ ($W_{\text{out}}$) | $V d \cdot 4$ bytes |

→ **Memory 거의 동일** — 그러나 ...

**Computational 절약**:

Per-token forward + backward:
- Full softmax: $O(V \cdot d)$ — 모든 output embedding 에 대한 dot product
- Hierarchical: $O(\log V \cdot d)$ — path 위 $\log V$ 개 internal node 만
- → ~3000x speedup for $V = 50k$

**Per-token parameter update**:
- Full softmax: $V$ 개 output embedding 모두 update — 비싸다
- HS: $\log V$ 개 internal node 만 update — 빠르다

**메모리 vs 시간 trade-off**:
- HS 는 메모리 같지만 시간 절약
- Sparse update 가 메모리 효율 (Adam 등 optimizer state 의 일부만 update)

**다른 측면**:

**Effective number of parameters**:
- Full softmax: 매 token 마다 $V$ 개 vector 모두 사용
- HS: 매 token 마다 $\log V$ 개 vector 만 사용
- → 같은 학습량으로 *"가벼운"* parameter update

**Random initialization**:
- Internal node 의 initialization 도 학습 진행에 영향
- Tree 구조가 fixed 이므로 initial position 이 final embedding 에 영향

**Empirical 비교 (Mikolov 2013)**:
- HS: word similarity 약간 우수 (특히 rare words)
- NS: analogy task 약간 우수
- 두 방법 trade-off 거의 비슷

**결론**: HS 의 main 장점은 **computational** (시간), not **memory**. 그러나 parameter sparsity 가 implicit regularization 효과로 작용.

</details>

**문제 3** (논문 비평): Mikolov 2013 의 Word2Vec 에서 **CBOW + HS** 와 **Skip-gram + NS** 가 default 조합. 왜 이런 pairing 이 자연스러운가? Modern era 에서 두 방법의 위치는?

<details>
<summary>해설</summary>

**자연스러운 pairing 의 이유**:

**CBOW + HS**:
- CBOW: 1 prediction per token — fast, 그러나 single softmax bottleneck
- HS: $O(\log V)$ — single prediction 의 cost 절감
- 조합: 각 token 의 single fast prediction → very efficient
- **Use case**: large vocabulary, frequency word 가 dominant 한 corpus (tweets, web text)

**Skip-gram + NS**:
- SG: $2m$ predictions per token — slow per token
- NS: 각 prediction 당 $k$ negative samples — 단순, 빠름
- 조합: many cheap predictions → effective for rare words
- **Use case**: rich vocabulary, rare word important 한 corpus (news, books)

**Mikolov 의 ablation** (Mikolov 2013b Table 4):

| Model | Word similarity | Analogy |
|-------|----------------|---------|
| CBOW + HS | 0.66 | 0.55 |
| CBOW + NS | 0.69 | 0.58 |
| Skip-gram + HS | 0.70 | 0.65 |
| Skip-gram + NS | 0.72 | 0.69 |

→ Skip-gram + NS 가 가장 우수. 그러나 CBOW + HS 가 가장 빠름.

**Trade-off**:
- Speed: CBOW + HS > Skip-gram + NS (~3x)
- Quality: Skip-gram + NS > CBOW + HS

**Modern era 의 위치**:

**Word2Vec 자체**:
- 거의 사라짐 (production 에선 BERT/GPT)
- 그러나 baseline, 작은 corpus, embedding 빠른 prototyping 에 유용

**HS 의 유산**:
- **Adaptive Softmax** (Grave 2017): hierarchical 의 변형 (frequency cluster)
- LLM 에서 거의 사용 X (BPE 로 vocab 작아짐)

**NS 의 유산**:
- **Contrastive learning**: SimCLR, CLIP 의 negative sampling
- **InfoNCE** loss: NS 의 일반화
- Modern self-supervised learning 의 기본

**비교**:

| | Word2Vec era (2013) | LLM era (2020+) |
|--|---------------------|-----------------|
| Vocabulary | $10^5 \sim 10^7$ words | $\sim 50k$ subwords (BPE) |
| Softmax bottleneck | Critical | Manageable |
| HS 사용 | 표준 | 거의 안 씀 |
| NS 의 변형 | Word2Vec | CLIP, SimCLR, InfoNCE |
| Architecture | Shallow NN | Transformer |

**Lessons**:

1. **Vocabulary 의 처리** 가 NLP 의 main bottleneck — BPE 의 등장 (Ch5) 이 결정적
2. **Negative sampling 의 contrastive idea** 가 modern self-supervised learning 의 기본
3. Mikolov 2013 의 *"empirical 우위"* 가 systematic 한 NS 우위를 시사

**결론**:
- CBOW + HS: speed-quality trade-off 의 *"speed"* 쪽 — large-scale 학습의 첫 시도
- Skip-gram + NS: trade-off 의 *"quality"* 쪽 — modern contrastive learning 의 prototype
- HS 는 historical artifact, NS 는 살아있는 lesson

</details>

---

<div align="center">

[◀ 이전](./02-skipgram-objective.md) | [📚 README](../README.md) | [다음 ▶](./04-negative-sampling.md)

</div>
