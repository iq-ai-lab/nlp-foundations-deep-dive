# 02. Skip-gram Objective 완전 유도

## 🎯 핵심 질문

- Skip-gram 의 목적함수 $J = -\frac{1}{T}\sum_t \sum_{j \neq 0} \log p(w_{t+j} \mid w_t)$ 의 각 항이 어디서 오는가 — chain rule, conditional independence, MLE?
- Softmax $p(w_O \mid w_I) = \exp(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) / \sum_w \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})$ 의 정당화 — categorical distribution 의 자연스러운 parametrization?
- 두 embedding 의 분리 ($\boldsymbol{v}$ vs $\boldsymbol{v}'$) 가 dot product 의 비대칭성에 어떻게 대응하는가?
- Gradient $\partial J / \partial \boldsymbol{v}_{w_I}$ 와 $\partial J / \partial \boldsymbol{v}'_{w_O}$ 의 분석 — 왜 frequent / rare word 가 다르게 update 되는가?
- Full softmax 의 $O(\lvert V \rvert)$ bottleneck 이 왜 $\lvert V \rvert = 10^5 \sim 10^7$ 에서 critical 한가?

---

## 🔍 왜 Skip-gram Objective 의 한 줄 한 줄 유도가 중요한가

Word2Vec 의 학습은 단순해 보이지만, 그 안에는 **여러 이론적 선택** 이 압축되어 있습니다:
1. **Conditional independence**: 같은 center word 의 여러 context 를 independent prediction 으로 분해
2. **Softmax parameterization**: dot product 를 unnormalized log-probability 로 사용
3. **두 embedding 분리**: input ($\boldsymbol{v}$) ↔ output ($\boldsymbol{v}'$) 의 비대칭
4. **MLE → log-likelihood** 의 표준 ML 절차

이 결정 하나하나가 *"왜 이 형태인가"* 의 답을 가지고 있고, 각 결정이 후속 결과 (Hierarchical Softmax, Negative Sampling, Implicit MF) 의 출발점입니다.

이 문서는 Skip-gram 목적함수의 **모든 단계** 를 한 줄씩 유도합니다. Ch3-03 (HS) 와 Ch3-04 (NS) 가 이 objective 의 efficient approximation 임을 명시화하기 위해.

---

## 📐 수학적 선행 조건

- [01. Skip-gram 과 CBOW](./01-skipgram-cbow.md) — architecture
- [Ch1-01 Language Modeling](../ch1-language-modeling/01-language-modeling-formulation.md) — chain rule, MLE, log-likelihood
- **ML Fundamentals**: softmax, cross-entropy, gradient of NN
- **Probability**: categorical distribution, MLE
- (선택) **Information theory** — KL divergence

---

## 📖 직관적 이해

### Center 와 Context 의 비대칭

같은 단어 *cat* 가:
- **Center** 일 때: 양옆 context 단어 (*the, sat, on*) 를 예측해야 — *"cat 이라는 단어가 어떤 단어들과 함께 나타나는가"*
- **Context** 일 때: center 단어 (*the, mat*) 를 예측당해야 — *"cat 옆에 어떤 단어가 자주 오는가"*

두 역할은 다름 → 두 vector 로 표현 ($\boldsymbol{v}_{\text{cat}}$ as center, $\boldsymbol{v}'_{\text{cat}}$ as context).

이 분리가 **distributional asymmetry** 를 모델링.

### Softmax 의 자연스러움

$\boldsymbol{v}_{w_I}$ 와 $\boldsymbol{v}'_{w}$ 의 dot product 가 *"compatibility score"*. softmax 로 normalize → categorical distribution.

$$
p(w_O \mid w_I) = \frac{\exp(\text{score})}{\sum_w \exp(\text{all scores})}
$$

→ 가장 compatible 한 $w_O$ 가 가장 높은 확률.

### Bottleneck

$\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})$ — **모든 단어의 score 합산**.

$\lvert V \rvert = 10^5$: 매 token 당 100k dot products. 1B token corpus 이면 $10^{14}$ dot products = ~1년 (CPU 단일).

→ Hierarchical Softmax (Ch3-03) 또는 Negative Sampling (Ch3-04) 으로 우회 필수.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Skip-gram Joint Likelihood

corpus $w_{1:T}$, window $m$. 모든 (center, context) pair:
$$
P(\text{corpus} \mid \theta) = \prod_{t=1}^T \prod_{-m \leq j \leq m, j \neq 0} p(w_{t+j} \mid w_t; \theta)
$$

(가정: 같은 center 의 다른 context 들이 conditionally independent.)

### 정의 2.2 — Softmax Conditional

$$
\boxed{p(w_O \mid w_I; \theta) = \frac{\exp(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})}}
$$

여기서:
- $\boldsymbol{v}_{w_I} = W_{\text{in}}[w_I, :] \in \mathbb{R}^d$ — input (center) embedding
- $\boldsymbol{v}'_w = W_{\text{out}}[w, :] \in \mathbb{R}^d$ — output (context) embedding
- $\theta = (W_{\text{in}}, W_{\text{out}}) \in \mathbb{R}^{V \times d} \times \mathbb{R}^{V \times d}$

### 정의 2.3 — Skip-gram Objective (Negative Log-Likelihood)

corpus 의 average NLL:
$$
\boxed{J_{\text{SG}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \sum_{\substack{-m \leq j \leq m \\ j \neq 0}} \log p(w_{t+j} \mid w_t; \theta)}
$$

minimize $J$ → maximize log-likelihood (MLE).

### 정의 2.4 — Per-Pair Loss

각 (center $w_I$, context $w_O$) pair 의 loss:
$$
\ell(w_I, w_O; \theta) = -\log p(w_O \mid w_I; \theta) = -\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I} + \log \sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})
$$

첫 항: positive pair 의 score 최대화. 둘째 항: log-partition function (모든 단어의 score 합).

### 정의 2.5 — SGD Update

```
for each (w_I, w_O) pair sampled from corpus:
    grad_v_in = ∂ℓ / ∂v_{w_I}
    grad_v_out = ∂ℓ / ∂v'_{w_O} (only for sampled w_O)
    grad_v_out_all = ∂ℓ / ∂v'_w (for all w in V — bottleneck!)
    
    v_{w_I}    -= η · grad_v_in
    v'_w       -= η · grad_v_out_all  (모든 단어 update)
```

→ $O(\lvert V \rvert)$ per pair.

---

## 🔬 정리와 증명

### 정리 2.1 (Skip-gram Objective 의 MLE 도출)

corpus log-likelihood 의 minimization:
$$
J_{\text{SG}}(\theta) = -\frac{1}{T} \log P(\text{corpus} \mid \theta)
$$

가 정의 2.3 의 형태가 됨.

**증명**:
$$
\log P(\text{corpus}) = \log \prod_t \prod_{j \neq 0} p(w_{t+j} \mid w_t) = \sum_t \sum_{j \neq 0} \log p(w_{t+j} \mid w_t)
$$

$T$ 로 나누면 정의 2.3 $\square$.

### 정리 2.2 (Per-Pair Gradient)

input embedding $\boldsymbol{v}_{w_I}$ 에 대한 gradient:
$$
\frac{\partial \ell(w_I, w_O)}{\partial \boldsymbol{v}_{w_I}} = -\boldsymbol{v}'_{w_O} + \sum_{w \in V} p(w \mid w_I) \cdot \boldsymbol{v}'_w
$$

$$
= \sum_{w \in V} (p(w \mid w_I) - \mathbb{1}[w = w_O]) \cdot \boldsymbol{v}'_w
$$

**증명**:
$$
\ell = -\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I} + \log Z, \quad Z = \sum_w \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})
$$

$$
\frac{\partial \log Z}{\partial \boldsymbol{v}_{w_I}} = \frac{1}{Z} \sum_w \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I}) \cdot \boldsymbol{v}'_w = \sum_w p(w \mid w_I) \cdot \boldsymbol{v}'_w
$$

따라서:
$$
\frac{\partial \ell}{\partial \boldsymbol{v}_{w_I}} = -\boldsymbol{v}'_{w_O} + \sum_w p(w \mid w_I) \cdot \boldsymbol{v}'_w \qquad \square
$$

**의미**: gradient 는 *"실제 context 의 output embedding"* 과 *"모델 예측의 expected output embedding"* 의 차이.

### 정리 2.3 (Output Embedding Gradient)

각 $\boldsymbol{v}'_w$ 에 대한 gradient:
$$
\frac{\partial \ell}{\partial \boldsymbol{v}'_w} = \begin{cases}
(p(w_O \mid w_I) - 1) \cdot \boldsymbol{v}_{w_I} & \text{if } w = w_O \\
p(w \mid w_I) \cdot \boldsymbol{v}_{w_I} & \text{otherwise}
\end{cases}
$$

**의미**: 
- Positive pair ($w_O$): gradient 가 $\boldsymbol{v}'_{w_O}$ 를 $\boldsymbol{v}_{w_I}$ 방향으로 끌어당김 (similarity 증가)
- All others: gradient 가 $\boldsymbol{v}'_w$ 를 $\boldsymbol{v}_{w_I}$ 와 멀어지는 방향으로 (similarity 감소)
- → contrastive learning 의 형태

### 정리 2.4 (Computational Bottleneck)

per-token computation:
- Forward (softmax): $O(\lvert V \rvert d)$ — all dot products
- Backward (gradient): $O(\lvert V \rvert d)$ — all output embedding update

per-corpus: $O(T \cdot 2m \cdot \lvert V \rvert d)$.

**$\lvert V \rvert = 10^5, d = 300, T = 10^9, m = 5$**:
- $= 10^9 \cdot 10 \cdot 10^5 \cdot 300 = 3 \cdot 10^{17}$ FLOPs
- → 단일 CPU 에서 ~10년

→ **Hierarchical Softmax (Ch3-03)** 로 $O(\log \lvert V \rvert d)$, **Negative Sampling (Ch3-04)** 로 $O(k \cdot d)$ 로 환원 필수.

### 정리 2.5 (Pair-Independence 가정의 한계)

정의 2.1 의 *"같은 center 의 다른 context 가 conditionally independent"* 가정은:
$$
p(w_{t-m}, \ldots, w_{t-1}, w_{t+1}, \ldots, w_{t+m} \mid w_t) = \prod_{j \neq 0} p(w_{t+j} \mid w_t)
$$

→ 실제로는 부정확 (context 단어들끼리 상관 있음). 그러나 **simple training signal** 을 위한 의도적 단순화.

**효과**: 같은 (center, context) 가 corpus 에 여러 번 나타나면 explicit independent training → distributional 학습.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Skip-gram softmax 의 gradient 수치 검증

```python
import torch
import torch.nn.functional as F
import numpy as np

V, d = 10, 5
torch.manual_seed(0)
W_in  = torch.randn(V, d, requires_grad=True)
W_out = torch.randn(V, d, requires_grad=True)

# Single (center, context) pair
w_I, w_O = 3, 7

# Forward
v_I = W_in[w_I]                                        # [d]
scores = W_out @ v_I                                   # [V]
log_probs = F.log_softmax(scores, dim=0)               # [V]
loss = -log_probs[w_O]                                 # scalar
print(f'Loss = {loss.item():.4f}')

# Backward
loss.backward()

# Verify analytic gradient (정리 2.2)
with torch.no_grad():
    p = F.softmax(scores, dim=0)                        # [V]
    grad_v_I_analytic = -W_out[w_O] + (p[:, None] * W_out).sum(dim=0)
    
    err = (W_in.grad[w_I] - grad_v_I_analytic).abs().max()
    print(f'|grad - analytic| = {err.item():.2e}')        # ~0
```

### 실험 2 — Brown corpus 학습 (small vocab, full softmax)

```python
import nltk
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(2000)]
w2i = {w: i for i, w in enumerate(V_words)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V_words)

# Skip-gram pairs
window = 5
pairs = []
for t, w in enumerate(tokens):
    if w not in w2i: continue
    for dt in range(-window, window + 1):
        if dt == 0 or t + dt < 0 or t + dt >= len(tokens): continue
        c = tokens[t + dt]
        if c in w2i:
            pairs.append((w2i[w], w2i[c]))
print(f'Pairs: {len(pairs):,}')

# Training
import random
class SkipGramFull(torch.nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.W_in  = torch.nn.Embedding(V, d)
        self.W_out = torch.nn.Embedding(V, d)
    def forward(self, center):
        return self.W_in(center) @ self.W_out.weight.T

model = SkipGramFull(V_size, d=100)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

random.shuffle(pairs)
batch_size = 128
for epoch in range(2):
    losses = []
    for b in range(0, min(50000, len(pairs)), batch_size):
        batch = pairs[b:b+batch_size]
        c = torch.tensor([p[0] for p in batch])
        ctx = torch.tensor([p[1] for p in batch])
        logits = model(c)
        loss = F.cross_entropy(logits, ctx)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f'Epoch {epoch}: avg loss = {np.mean(losses):.4f}')
```

### 실험 3 — Loss 의 분해: positive score vs partition

```python
def analyze_loss(model, w_I, w_O):
    v_in = model.W_in.weight[w_I]
    scores = model.W_out.weight @ v_in
    pos_score = scores[w_O].item()
    log_partition = torch.logsumexp(scores, dim=0).item()
    loss = -pos_score + log_partition
    return pos_score, log_partition, loss

# 학습 진행에 따른 loss 분해
for w in ['cat', 'dog', 'computer']:
    if w in w2i:
        i = w2i[w]
        for ctx_w in ['the', 'a', 'cat', 'unrelated_word']:
            if ctx_w in w2i:
                pos, lp, l = analyze_loss(model, i, w2i[ctx_w])
                print(f"({w}, {ctx_w}): pos={pos:+.2f}, log Z={lp:.2f}, loss={l:.4f}")
```

### 실험 4 — Bottleneck 측정: softmax 시간 vs vocab size

```python
import time

for V_size in [1000, 5000, 10000, 50000]:
    model = SkipGramFull(V_size, d=300)
    centers = torch.randint(0, V_size, (1024,))
    
    start = time.time()
    for _ in range(100):
        with torch.no_grad():
            _ = model(centers)
    elapsed = time.time() - start
    print(f'V={V_size:>6}: {elapsed:.3f} s for 100 batches '
          f'({100 * 1024 / elapsed:.0f} samples/sec)')
# V 가 10x 커지면 시간도 ~10x → O(V) bottleneck 명확
```

---

## 🔗 실전 활용

### 1. Hierarchical Softmax (Ch3-03)

Huffman tree 로 $O(\log \lvert V \rvert)$ 환원. 큰 vocab 의 경우 표준.

### 2. Negative Sampling (Ch3-04)

NCE 의 단순화 — $k$ 개 negative samples 만 사용, $O(k d)$ 로 환원. Mikolov 의 default.

### 3. Implicit MF (Ch3-05)

Levy & Goldberg 2014: SGNS optimal 이 PMI matrix factorization 과 등가. → distributional embedding 의 통합 이해.

### 4. Sub-sampling (Ch2-04)

frequent word 의 일부 token 무작위 제거 — softmax bottleneck 의 effective $T$ 감소. 학습 시간 단축 + quality 향상.

### 5. Modern Pretrained LM 의 inheritance

- **BERT**: cross-entropy over softmax (mask token prediction) — 같은 형태, sampled instead of full
- **GPT**: 같은 softmax over vocab — KV cache 등으로 efficient
- **CLIP**: contrastive loss — Word2Vec 의 idea 의 multi-modal version

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Conditional independence (같은 center 의 contexts) | 실제로는 부정확 — bidirectional LSTM, Transformer 의 joint 표현 |
| Softmax over fixed vocab | OOV 처리 — subword (FastText, BPE) |
| 두 embedding split | symmetric 변형 가능, 그러나 quality 저하 |
| Uniform pair weight | distance-weighted (dynamic window) 가 개선 |
| MLE | bias 가능 — Bayesian 변형 |
| Local stochastic | global optimum 보장 X, 그러나 empirical 우수 |
| 단어 단위 | character-level, subword-level 변형 |

---

## 📌 핵심 정리

$$\boxed{J_{\text{SG}} = -\frac{1}{T} \sum_t \sum_{j \neq 0} \log \frac{\exp(\boldsymbol{v}'^{\top}_{w_{t+j}} \boldsymbol{v}_{w_t})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_t})}}$$

| 양 | 정의 | 역할 |
|----|------|------|
| $\boldsymbol{v}_{w_I}$ | input (center) embedding | 학습 후 표준 word vector |
| $\boldsymbol{v}'_{w_O}$ | output (context) embedding | 학습 시 분리, 보통 사용 안 함 |
| Softmax denominator | $\sum_w \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})$ | $O(\lvert V \rvert)$ bottleneck |
| Per-pair gradient | $\sum_w (p(w) - \mathbb{1}[w = w_O]) \boldsymbol{v}'_w$ | contrastive form |
| MLE | $\arg\max P(\text{corpus} \mid \theta)$ | 표준 ML procedure |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Skip-gram 의 softmax denominator 가 *"모든 vocabulary 단어의 score 합"* 임을 확인하라. 만약 $\boldsymbol{v}'_w$ 가 모두 0 이면 (random initialization 직후) softmax 의 출력은? 그리고 학습이 진행되면서 어떻게 변하는가?

<details>
<summary>해설</summary>

**Random init ($\boldsymbol{v}'_w \approx 0$)**:
$$
\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I} \approx 0 \quad \text{for all } w
$$

→ $\exp(0) = 1$, denominator $\sum_w 1 = \lvert V \rvert$, numerator = 1
→ $p(w_O \mid w_I) \approx 1 / \lvert V \rvert$ (uniform)

**학습 진행**:

Per-pair gradient (정리 2.2):
$$
\frac{\partial \ell}{\partial \boldsymbol{v}_{w_I}} = -\boldsymbol{v}'_{w_O} + \sum_w p(w \mid w_I) \boldsymbol{v}'_w \approx -\boldsymbol{v}'_{w_O} + 0 = -\boldsymbol{v}'_{w_O}
$$

(초기 $p \approx 1/V$, $\sum p \boldsymbol{v}'_w \approx 0$ since $\boldsymbol{v}'_w$ small).

→ $\boldsymbol{v}_{w_I}$ 가 $\boldsymbol{v}'_{w_O}$ 방향으로 update.

Output gradient:
- Positive: $\boldsymbol{v}'_{w_O}$ → $\boldsymbol{v}_{w_I}$ 방향
- Negative: 모든 다른 $\boldsymbol{v}'_w$ → $\boldsymbol{v}_{w_I}$ 와 멀어짐

**Empirical evolution**:
- Step 0: random init, all p ≈ 1/V
- Step 1000: 학습된 (center, context) pair 의 p 가 0.001 → 0.01
- Step 10000: 더 큰 separation, top-prediction 이 정확
- Final: peaked distribution, distinctive embeddings

**중요**: full softmax 의 sum over $V$ 가 매 step 모든 $\boldsymbol{v}'_w$ 를 update — 이것이 **모든 단어가 모든 다른 단어의 negative example** 이 되는 이유. Negative sampling (Ch3-04) 은 이를 $k$ 개만 sample 하여 효율화.

</details>

**문제 2** (심화): Skip-gram 의 정의 2.1 의 *"contexts conditionally independent given center"* 가정은 실제로 위반된다. 같은 sentence 의 *the cat sat on the mat* 에서 *(the, cat, sat)* 가 모두 *cat* 과 독립이지 않음. 이 가정의 부정확성이 학습된 embedding 에 어떤 영향을 미치는가?

<details>
<summary>해설</summary>

**가정의 부정확성**:

$p(w_{t-1}, w_{t+1} \mid w_t) \neq p(w_{t-1} \mid w_t) \cdot p(w_{t+1} \mid w_t)$

예시: *the cat sat* 에서 *the* 와 *sat* 은 *cat* 을 통해 의존적 (둘 다 *cat* 의 context).

**Skip-gram 의 처리**:

각 pair (the, cat), (cat, sat) 을 **독립적으로 학습** → 같은 center *cat* 이 두 contexts 를 별도로 update.

**효과**:

1. **이중 학습 신호**: 같은 (center, context) pair 가 다른 sentences 에서 반복 → 통계적 강도 증가
2. **잘못된 confidence**: independence 가정으로 mass 가 **double-counting** 가능
3. **그러나 distributional similarity 는 robust**: 약간의 bias 가 있지만 word similarity / analogy 결과 신뢰성 있음

**Bengio 2003 의 NPLM 와 비교**:

NPLM: $p(w_t \mid w_{t-n+1:t-1})$ — context 를 한꺼번에 modeling
- Joint context 의 정확한 distribution
- 그러나 비싸고 sparse data 영향 큼

Skip-gram: 각 pair 독립 → simpler, more samples per word
- Independence 가정의 trade-off 가 sample efficiency 우위

**Modern Bidirectional Models**:

ELMo / BERT 의 BiLSTM/Transformer:
- Joint context modeling
- Independence 가정 없음
- 더 정확하지만 더 비쌈

**Word2Vec 의 영원한 가치**:

Independence 가정이 imperfect 하지만:
- Computational efficiency
- Easy interpretation
- Strong baseline performance

→ *"적절한 가정"* 의 예 — full correctness 보다 useful approximation.

**비유**:

Naive Bayes 의 *"feature independence given class"* 가정과 유사:
- 이론적으로 부정확
- 실전에서 strong baseline
- 단순함이 robustness 의 source

</details>

**문제 3** (논문 비평): Skip-gram 의 두 embedding $\boldsymbol{v}$ (center) 와 $\boldsymbol{v}'$ (context) 의 분리는 *"인공적"* 으로 보일 수 있다. 한 단어가 *center* 인지 *context* 인지의 차이가 의미적으로 진짜 다른가? Levy & Goldberg 2014 의 implicit MF 정리 (Ch3-05) 가 이 질문에 어떤 답을 주는가?

<details>
<summary>해설</summary>

**두 embedding 의 의미적 정당화**:

**Distributional asymmetry**:
- *cat* 가 center 일 때: *"cat 다음에 어떤 단어가 자주 오는가"*
- *cat* 가 context 일 때: *"어떤 단어 다음에 cat 이 자주 오는가"*

이 둘은 다를 수 있음:
- *eat* (center) → *meat, fish, food*
- *eat* (context) → *will, can, must, want* (modal verbs 다음에)

**그러나 corpus 가 충분히 크면**:

Symmetric 한 distributional 통계가 dominant → 두 embedding 이 비슷한 정보 capture.

**Levy & Goldberg 2014 의 통찰** (Ch3-05):

SGNS 의 optimal solution:
$$
\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k
$$

PMI 는 **symmetric**: $\mathrm{PMI}(w, c) = \mathrm{PMI}(c, w)$ — joint $p(w, c)$ 가 symmetric 하므로.

→ Optimal 에서 $\boldsymbol{v}_w \boldsymbol{v}'_c = \boldsymbol{v}_c \boldsymbol{v}'_w$ (모든 $(w, c)$).

이는 $\boldsymbol{v}$ 와 $\boldsymbol{v}'$ 가 같은 information content 를 가짐을 시사 (그러나 같은 vector 는 아닐 수 있음).

**왜 분리하는가?**

1. **Optimization advantage**: 두 vector 의 분리가 SGD 의 search space 확대 → local minima 덜
2. **Asymmetric data**: 실제 corpus 의 미세한 asymmetry 모델링 가능
3. **Architectural simplicity**: input ↔ output 분리가 모든 NN 의 일반 패턴

**Final embedding 의 선택**:

Mikolov 의 default: $W_{\text{in}}$ 만 사용
GloVe: $W_{\text{in}} + W_{\text{out}}$ 합 (정의 4.6)
일부 (gensim): average

empirical 차이는 작음 — 두 embedding 이 거의 같은 정보.

**결론**:
- 두 embedding 분리는 **architectural choice** 이지 의미적 필연성 X
- Levy & Goldberg 의 정리가 **둘이 거의 같은 PMI 정보 표현** 임을 입증
- 분리가 옳은가 (single vector 면 안 되는가) 는 still open — 그러나 **practical 에서 두 embedding 이 더 robust**

**현대적 의의**:
- Transformer 의 Q, K 분리 — 비슷한 *"두 representation"* 패턴
- CLIP 의 text-image 분리 — modality 별 embedding
- → *"같은 entity 의 다른 role"* 을 별도 vector 로 모델링이 일반 패러다임

</details>

---

<div align="center">

[◀ 이전](./01-skipgram-cbow.md) | [📚 README](../README.md) | [다음 ▶](./03-hierarchical-softmax.md)

</div>
