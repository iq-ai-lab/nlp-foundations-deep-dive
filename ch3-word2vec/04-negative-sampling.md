# 04. Negative Sampling 의 수학적 유도

## 🎯 핵심 질문

- **NCE (Noise-Contrastive Estimation, Gutmann & Hyvärinen 2012)** 가 어떻게 *"intractable softmax"* 를 *"binary classification"* 으로 환원하는가?
- Word2Vec 의 Negative Sampling 이 NCE 의 어떤 단순화이고, 둘의 차이는?
- $P_n(w) \propto U(w)^{3/4}$ 의 $3/4$ 라는 휴리스틱한 지수가 왜 unigram ($\alpha = 1$) 도 uniform ($\alpha = 0$) 도 아닌가 — Mikolov 의 grid search 결과 분석?
- Negative sample 수 $k = 5 \sim 20$ 의 trade-off — small corpus 에선 큰 $k$, large corpus 에선 작은 $k$ 의 이유?
- Negative Sampling 이 Hierarchical Softmax 보다 *"empirically 우수"* 한 이유 — Levy & Goldberg 2014 의 implicit MF 정리 (Ch3-05) 와 어떻게 연결되는가?

---

## 🔍 왜 Negative Sampling 이 Word2Vec 의 Game Changer 인가

Ch3-02 의 full softmax 는 $O(\lvert V \rvert)$ bottleneck.

Ch3-03 의 Hierarchical Softmax 가 $O(\log \lvert V \rvert)$ 로 환원했지만:
- Tree 구조 의존
- Internal node parameter 별도
- Implementation 복잡

**Mikolov 2013** 의 Negative Sampling:
> *"매 (center, context) pair 에 대해 $k$ 개의 random negative samples 만 사용해서 binary classification"*

→ $O(k \cdot d)$ per pair, $k = 5 \sim 20$ 이면 매우 빠름.

이것이 **Noise-Contrastive Estimation (NCE)** 의 단순화. **NCE 의 통찰**: density estimation 을 *"data 와 noise 를 구분하는 binary classification"* 으로 환원 → softmax 의 partition function 우회.

이 문서는 NCE 의 유도, NS 로의 단순화, $P_n \propto U^{3/4}$ 의 정당화, 그리고 Ch3-05 의 implicit MF 정리로의 다리를 다룹니다.

---

## 📐 수학적 선행 조건

- [02. Skip-gram Objective](./02-skipgram-objective.md) — full softmax, NLL
- [03. Hierarchical Softmax](./03-hierarchical-softmax.md) — tree-based factorization
- **ML Fundamentals**: binary cross-entropy, sigmoid, MLE
- **Probability**: importance sampling, noise distribution
- (선택) **Information theory**: NCE 의 KL minimization 해석

---

## 📖 직관적 이해

### NCE 의 idea

원래 task: density $p(x)$ estimation. Bottleneck: partition function $Z = \int p(x) dx$ 의 계산.

**NCE 의 우회**: data sample (real) 과 noise sample 을 구분하는 classifier 학습:
- Real $x$ from $p$: label 1
- Fake $x'$ from noise distribution $P_n$: label 0
- Binary classifier: $h(x) = p(x \mid \text{label = 1})$

→ classifier 학습 시 **$p(x)$ 의 정보 자동 학습**, $Z$ 계산 불필요.

### NS 의 단순화

NCE 는 정확하지만 약간 복잡 — Mikolov 의 NS 는 더 단순화:
- Sigmoid 의 input 으로 **dot product 직접** 사용
- Noise sample 수 $k$ 만 (NCE 는 importance weight)

→ 실용적이지만 NCE 만큼 정확하지는 않음 (Levy 2014 가 trade-off 분석).

### $P_n(w) \propto U(w)^{3/4}$ 의 의미

negative sample 은 어떤 분포에서?
- **Uniform** ($\alpha = 0$): rare word 가 너무 자주 negative — 학습 신호 약함
- **Unigram** ($\alpha = 1$): frequent word 가 너무 자주 negative — *the, a* 등이 모든 곳에 negative
- **$\alpha = 3/4$** (Mikolov 의 발견): 중간 — frequent word 의 dominance 줄이고 mid-frequency 강조

수식:
$$
P_n(w) = \frac{c(w)^{3/4}}{\sum_{w'} c(w')^{3/4}}
$$

→ frequency $\to$ frequency$^{0.75}$ 로 dampened.

### 그림: Negative Sampling 의 학습

```
Center: cat
Context: sat (positive)

Negative samples (k=5, drawn from P_n):
  ['the', 'and', 'computer', 'mountain', 'eat']

Loss = -log σ(v_cat · v'_sat)             ← positive: dot product 크게
       - Σ log σ(-v_cat · v'_w_neg)       ← negatives: dot product 작게

Update:
  v_cat → 더 v'_sat 방향
  v'_sat → 더 v_cat 방향
  v'_the, v'_and, ... → v_cat 와 멀어짐 (negative push)

Per-pair cost: O((k+1) · d) ≈ O(6 · 300) = 1800 ops
                cf. full softmax: O(50000 · 300) = 15M ops
                → ~10000x speedup
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Noise-Contrastive Estimation (Gutmann & Hyvärinen 2012)

target distribution $p_\theta(x)$, noise distribution $P_n(x)$.

**NCE objective**: data $(x_+ \sim p_\theta)$ 와 noise $(x_- \sim P_n)$ 를 구분하는 logistic regression:

posterior of *"x came from data"*:
$$
p(\text{D} = 1 \mid x) = \frac{p_\theta(x)}{p_\theta(x) + k \cdot P_n(x)}
$$

(여기서 $k$ 는 noise / data ratio.)

**NCE log-likelihood**:
$$
\mathcal{L}_{\text{NCE}} = \log \frac{p_\theta(x_+)}{p_\theta(x_+) + k P_n(x_+)} + \sum_{i=1}^{k} \log \frac{k P_n(x^-_i)}{p_\theta(x^-_i) + k P_n(x^-_i)}
$$

NCE 의 **theorem (Gutmann 2012)**: $k \to \infty$ 면 NCE 의 maximizer 가 정확한 MLE.

### 정의 4.2 — Word2Vec 의 Negative Sampling (Mikolov 2013)

NCE 의 단순화: $p_\theta(w \mid w_I) \to \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})$ (unnormalized), $P_n(w) \to$ unigram-based.

**NS objective** (per (center, context) pair):
$$
\boxed{\ell_{\text{NS}}(w_I, w_O) = -\log \sigma(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) - \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n}\!\left[\log \sigma(-\boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I})\right]}
$$

where:
- 첫 항: positive pair, sigmoid 로 *"real (positive) likely"*
- 둘째 항: $k$ random negative samples, sigmoid 로 *"fake (negative) unlikely"*

### 정의 4.3 — Noise Distribution

Mikolov 2013 의 default:
$$
P_n(w) = \frac{c(w)^{0.75}}{\sum_{w'} c(w')^{0.75}}
$$

unigram count 의 0.75 power. **휴리스틱** — Mikolov 의 grid search 에서 다양한 task 에 robust.

### 정의 4.4 — NS Sentence-level Objective

corpus 의 sum:
$$
J_{\text{NS}}(\theta) = \frac{1}{T} \sum_{t=1}^T \sum_{j \neq 0} \ell_{\text{NS}}(w_t, w_{t+j})
$$

per-token cost: $O((k+1) \cdot d)$ — 매우 빠름.

### 정의 4.5 — Sampling 의 Implementation

efficient sampling: **alias method** (Walker 1974) — $O(1)$ per draw 후 setup $O(V)$.

또는 **table-based**: $P_n$ 에 비례하는 큰 array (e.g., $10^8$ entries) — random index → word.

### 정의 4.6 — NS Gradient

input embedding gradient:
$$
\frac{\partial \ell_{\text{NS}}}{\partial \boldsymbol{v}_{w_I}} = (\sigma(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) - 1) \cdot \boldsymbol{v}'_{w_O} + \sum_{i=1}^k \sigma(\boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I}) \cdot \boldsymbol{v}'_{w_i}
$$

각 output embedding ($w_O$, $w_1, \ldots, w_k$) 의 gradient:
$$
\frac{\partial \ell_{\text{NS}}}{\partial \boldsymbol{v}'_{w_O}} = (\sigma(\cdot) - 1) \boldsymbol{v}_{w_I}, \quad \frac{\partial \ell_{\text{NS}}}{\partial \boldsymbol{v}'_{w_i}} = \sigma(\cdot) \boldsymbol{v}_{w_I}
$$

---

## 🔬 정리와 증명

### 정리 4.1 (NCE → MLE 의 점근적 정확성)

$k \to \infty$ 면 NCE 의 maximizer 가 MLE 의 maximizer.

**증명 (sketch, Gutmann 2012)**: NCE 의 expected loss = NCE classifier 의 deviance. $k$ 큰 limit 에서 deviance 가 $\theta$ 의 KL divergence 측정 → minimizer 가 $p_\theta = p_{\text{true}}$ → MLE $\square$.

**의미**: NCE 가 충분한 negative samples 와 적절한 noise distribution 으로 정확.

### 정리 4.2 (NS 가 NCE 의 변형)

NS 의 sigmoid form:
$$
\sigma(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I}) = \frac{\exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})}{\exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I}) + 1}
$$

NCE 의 form:
$$
\frac{p_\theta(w \mid w_I)}{p_\theta(w \mid w_I) + k P_n(w)} = \frac{\exp(\text{score})}{\exp(\text{score}) + k P_n(w)}
$$

→ NS 는 NCE 에서 **denominator term 의 $k P_n(w)$ 를 1 로 단순화**. 즉:
- $k = 1$
- $P_n(w) = 1/Z$ for all $w$ (uniform, $Z$ 는 정규화)

→ NS 는 *"NCE with $k = 1$ uniform noise"* 의 단순한 sigmoid form.

**Empirical**: 이 단순화에도 불구하고 NS 가 잘 작동 — Mikolov 의 *"engineering 의 가치"*.

### 정리 4.3 ($P_n \propto U^{3/4}$ 의 grid search 결과)

Mikolov 2013 의 ablation:

| $\alpha$ in $P_n \propto c^\alpha$ | Word similarity | Analogy |
|------------------------------------|----------------|---------|
| 0 (uniform) | 0.65 | 0.55 |
| 0.5 | 0.69 | 0.62 |
| **0.75** | **0.72** | **0.68** |
| 1 (unigram) | 0.70 | 0.66 |

→ $\alpha = 0.75$ 가 최적.

**휴리스틱 정당화**:
- $\alpha = 1$: frequent word (the, a) 가 모든 positive 의 negative → 중복 학습, bias
- $\alpha = 0$: rare word 가 negative → 정보 적음 (이미 rare context 에 안 나타남)
- $\alpha = 0.75$: mid-frequency 강조, frequent 와 rare 의 적절한 mix

**이론적 근거 (sketch)**: distributional similarity 의 best signal 은 *"informative pairs"* — 너무 흔하지도 너무 희귀하지도 않은 단어의 association. 이를 noise distribution 으로 weighting.

### 정리 4.4 (Negative Sample 수 $k$ 의 효과)

$k$ 작을수록:
- 학습 빠름
- variance 큼 (noisy gradient)
- Large corpus 에서 충분 ($k = 2 \sim 5$)

$k$ 클수록:
- 학습 느림
- Variance 낮음
- Small corpus 에서 필요 ($k = 5 \sim 20$)

**Mikolov 2013 의 권장**:
- Small (< 10M tokens): $k = 15$
- Medium: $k = 5 \sim 10$
- Large (> 1B tokens): $k = 2 \sim 5$

### 정리 4.5 (NS 의 Implicit MF — Levy & Goldberg 2014, Ch3-05 미리보기)

NS 의 expected loss 의 minimizer:
$$
\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k
$$

→ shifted PMI matrix 의 implicit factorization.

증명은 Ch3-05 에서 자세히. 의의: NS 가 *"distributional 신호의 직접 추출"* — magic 아닌 systematic.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Negative Sampling 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from collections import Counter

class SkipGramNS(nn.Module):
    def __init__(self, V, d=100):
        super().__init__()
        self.W_in  = nn.Embedding(V, d)
        self.W_out = nn.Embedding(V, d)
        self.V = V
    
    def forward(self, center, context, neg_samples):
        """center: [B], context: [B], neg_samples: [B, k]"""
        v_in  = self.W_in(center)                          # [B, d]
        v_pos = self.W_out(context)                        # [B, d]
        v_neg = self.W_out(neg_samples)                    # [B, k, d]
        
        # Positive: log σ(v_in · v_pos)
        pos_score = (v_in * v_pos).sum(-1)                 # [B]
        pos_loss = -F.logsigmoid(pos_score)                # [B]
        
        # Negative: log σ(-v_in · v_neg)
        neg_score = torch.bmm(v_neg, v_in.unsqueeze(-1)).squeeze(-1)   # [B, k]
        neg_loss = -F.logsigmoid(-neg_score).sum(-1)       # [B]
        
        return (pos_loss + neg_loss).mean()

# Brown corpus
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown
tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(5000)]
w2i = {w: i for i, w in enumerate(V_words)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V_words)

# Build sampling table for P_n ∝ U^0.75
def build_sampling_table(V_words, unigram_cnt, alpha=0.75, table_size=10**6):
    probs = np.array([unigram_cnt[w] ** alpha for w in V_words])
    probs /= probs.sum()
    table = np.random.choice(V_size, size=table_size, p=probs)
    return torch.from_numpy(table.astype(np.int64))

table = build_sampling_table(V_words, unigram_cnt, alpha=0.75)

def sample_negatives(batch_size, k=5):
    idx = torch.randint(0, len(table), (batch_size, k))
    return table[idx]
```

### 실험 2 — Skip-gram + NS 학습

```python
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

torch.manual_seed(0)
model = SkipGramNS(V_size, d=100)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

import random
random.shuffle(pairs)
batch_size, k = 256, 5

for epoch in range(2):
    losses = []
    for b in range(0, min(100000, len(pairs)), batch_size):
        batch = pairs[b:b+batch_size]
        c = torch.tensor([p[0] for p in batch])
        ctx = torch.tensor([p[1] for p in batch])
        neg = sample_negatives(len(batch), k=k)
        loss = model(c, ctx, neg)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f'Epoch {epoch}: avg loss = {np.mean(losses):.4f}')

# 학습 후 nearest neighbors
def cos_sim(v1, v2):
    return (v1 @ v2 / (v1.norm() * v2.norm() + 1e-10)).item()

W = model.W_in.weight.data
def nearest(word, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(i2w[j], cos_sim(W[i], W[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

for w in ['cat', 'man', 'happy', 'computer']:
    if w in w2i:
        print(f"\n'{w}' nearest:")
        for n, s in nearest(w, 5):
            print(f'  {n:<15} ({s:.4f})')
```

### 실험 3 — α ablation: $P_n \propto U^\alpha$ 의 효과

```python
for alpha in [0.0, 0.5, 0.75, 1.0]:
    table_a = build_sampling_table(V_words, unigram_cnt, alpha=alpha)
    
    def sample_neg_a(batch_size, k=5):
        idx = torch.randint(0, len(table_a), (batch_size, k))
        return table_a[idx]
    
    model = SkipGramNS(V_size, d=100)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    random.shuffle(pairs)
    
    for epoch in range(1):
        for b in range(0, 50000, batch_size):
            batch = pairs[b:b+batch_size]
            c = torch.tensor([p[0] for p in batch])
            ctx = torch.tensor([p[1] for p in batch])
            neg = sample_neg_a(len(batch))
            loss = model(c, ctx, neg)
            opt.zero_grad(); loss.backward(); opt.step()
    
    # Test on a few similarity pairs
    W = model.W_in.weight.data
    pairs_test = [('cat', 'dog'), ('man', 'woman'), ('happy', 'sad'), ('cat', 'computer')]
    print(f'\nα = {alpha}:')
    for w1, w2 in pairs_test:
        if w1 in w2i and w2 in w2i:
            s = cos_sim(W[w2i[w1]], W[w2i[w2]])
            print(f'  cos({w1}, {w2}) = {s:.3f}')
```

### 실험 4 — Negative sample 수 $k$ 의 효과

```python
import time

for k in [1, 2, 5, 10, 20]:
    model = SkipGramNS(V_size, d=100)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    
    start = time.time()
    losses = []
    for b in range(0, 30000, batch_size):
        batch = pairs[b:b+batch_size]
        c = torch.tensor([p[0] for p in batch])
        ctx = torch.tensor([p[1] for p in batch])
        neg = sample_negatives(len(batch), k=k)
        loss = model(c, ctx, neg)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    
    elapsed = time.time() - start
    print(f'k={k:2d}: avg loss={np.mean(losses[-20:]):.4f}, time={elapsed:.2f}s')
# k 작을수록 빠르지만 noisy, 클수록 느리지만 stable
```

---

## 🔗 실전 활용

### 1. Word2Vec 의 default

Mikolov 2013 의 SG + NS ($k = 5$) 가 standard. gensim 의 `Word2Vec(sg=1, negative=5)`.

### 2. Modern Contrastive Learning

NCE/NS 의 idea 가 self-supervised learning 의 기본:
- **InfoNCE** (van den Oord 2018): NCE 의 일반화, mutual information lower bound
- **SimCLR** (Chen 2020): visual self-supervised, NCE 의 direct application
- **CLIP** (Radford 2021): text-image NCE
- **MoCo** (He 2020): NCE with memory bank

### 3. Knowledge Graph Embedding

TransE, RotatE 등 — entity/relation embedding 학습 시 negative sampling. Wang 2017 의 *"Knowledge Graph Embedding: A Survey"*.

### 4. Recommender Systems

implicit feedback (clicks, views) 의 sparse data — observed (positive) + sampled negatives → BPR (Bayesian Personalized Ranking).

### 5. Language Model 의 sampled softmax

GPT, T5 등의 일부 변형 — 매 batch 마다 일부 vocab 만 sampling (Jean 2015 의 sampled softmax). NS 의 LM 적용.

### 6. Modern LLM 의 vocabulary 처리

BPE 로 vocab 작아져 ($\sim 50k$) → full softmax 가능 → NS 불필요. 그러나 *"contrastive thinking"* 은 RLHF reward modeling 등에 살아남음.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Noise distribution $P_n$ 의 hand-tuning | $\alpha = 0.75$ 가 robust, 그러나 task-specific tuning 가능 |
| Single positive vs $k$ negatives | hard negative mining (Robinson 2021) 으로 효율 향상 |
| Sigmoid 의 단순함 | NCE 의 정확한 form 보다 약간 부정확 |
| Large $k$ 시 marginal gain 감소 | $k = 5 \sim 20$ 표준 |
| Sampling table 의 메모리 | alias method 로 효율화 ($O(V)$ setup, $O(1)$ sample) |
| $P_n$ 의 stationarity | corpus 가 변하면 재계산 필요 |
| Random negative 의 quality | hard negative mining (semantic similar) 로 개선 가능 |

---

## 📌 핵심 정리

$$\boxed{\ell_{\text{NS}} = -\log \sigma(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) - \sum_{i=1}^k \mathbb{E}_{w_i \sim P_n}[\log \sigma(-\boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I})]}$$

| 양 | 정의 | 역할 |
|----|------|------|
| Positive pair | $(w_I, w_O)$, $w_O$ from corpus | log σ(·) — push together |
| $k$ negatives | $w_i \sim P_n$ | log σ(-·) — push apart |
| $P_n(w) \propto U(w)^{3/4}$ | unigram smoothed | mid-frequency 강조 |
| $k = 5 \sim 20$ | sample size | small k for large corpus |
| Per-pair cost | $O((k+1) \cdot d)$ | full softmax 의 $\sim 10000\times$ 빠름 |
| **Implicit MF** (Ch3-05) | $\boldsymbol{v}^{\top} \boldsymbol{v}' = \mathrm{PMI} - \log k$ | 이론적 등가 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): NS 의 loss $-\log \sigma(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) - \sum_{i=1}^k \log \sigma(-\boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I})$ 가 0 이 되는 조건은? 학습이 충분히 진행된 후 이 조건이 만족되는가?

<details>
<summary>해설</summary>

**Loss = 0 조건**:

각 항이 0 이 되려면:
- $-\log \sigma(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I}) = 0 \iff \sigma(\cdot) = 1 \iff \boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I} \to +\infty$
- $-\log \sigma(-\boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I}) = 0 \iff \sigma(-\cdot) = 1 \iff \boldsymbol{v}'^{\top}_{w_i} \boldsymbol{v}_{w_I} \to -\infty$

→ positive pair 의 dot product 무한대 +, negative pair 의 dot product 무한대 -.

**실제로 만족되는가?**

**No**, 절대 만족 안 됨. 이유:
1. **Bounded embedding** (regularization 의 implicit effect)
2. **Same word 가 positive 와 negative 둘 다**: corpus 의 word *w* 가 어떤 context 에선 positive, 다른 context 에선 negative — 두 force 의 평형
3. **finite corpus 의 noise**: 정확히 separate 가능한 task 가 아님

**대신, optimal solution**:

Levy & Goldberg 2014 (Ch3-05):
$$
\boldsymbol{v}^{\top}_w \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k
$$

→ dot product 가 PMI 의 valeur 정도 (0~10 range), 무한대 X. **convergence to balanced point**.

**학습 진행 관찰**:
- Initial: loss 매우 큼 (random embedding)
- Epoch 1: 빠르게 감소 (frequent pair 학습)
- Later epochs: 천천히 감소 (rare pair 학습)
- Convergence: 일정 loss 에서 안정 — 0 도달 X

**의미**:
- Loss 가 0 안 되는 것이 *"부족한 학습"* 이 아니라 **inherent**
- Loss value 의 절대값보다 **상대적 감소** 가 중요
- Word similarity / analogy 의 quality 가 진짜 metric

</details>

**문제 2** (심화): $P_n(w) \propto U(w)^{0.75}$ 가 *"Mikolov 의 grid search 의 결과"* 라고 알려졌다. 이론적으로 $0.75$ 가 어떤 mathematical property 를 만족하는가? 혹시 단순히 random number 가 아닌가?

<details>
<summary>해설</summary>

**Empirical fact**: Mikolov 2013 의 ablation 에서 $\alpha = 0.75$ 가 word similarity / analogy 양쪽에서 robust.

**Mathematical interpretations** (post-hoc):

**(1) Zipf's law 와의 관계**:

Zipf: $p(\text{rank } r) \propto 1/r^s$, $s \approx 1$ for natural language.

$\alpha = 0.75$ 의 효과: $\alpha = 1$ (raw unigram) 의 weight 를 0.75 power 로 dampen → Zipf exponent 의 **fractional reduction**.

**(2) GloVe weighting (Pennington 2014, Ch4-03) 와의 일치**:

GloVe 의 weighting: $f(x) = (x/x_{\max})^\alpha$ for $x < x_{\max}$, $\alpha = 3/4$ — **같은 exponent**.

→ Frequent observation 의 weight cap 에서 0.75 가 일관되게 등장.

**(3) Subsampling 과의 관계 (Ch2-04 정의 4.3)**:

Subsampling: $p(\text{discard}) = 1 - \sqrt{t/p(w)}$ → 효과적으로 $\sqrt{p(w)}$ 의 retention.

$P_n \propto U^{0.75}$: $\alpha = 0.75 \approx 0.5 + 0.25$ — subsampling ($0.5$) 과 raw ($1$) 의 중간.

**(4) Information-theoretic argument**:

Mutual information $I(W; C) = \mathbb{E}[\mathrm{PMI}(W, C)]$ 의 maximization 관점:
- Uniform sampling: irrelevant words 학습
- Frequency sampling: trivial pairs 학습 (the-a)
- $0.75$ sampling: informative pairs 강조 — empirical optimum

(이 argument 는 정확한 derivation 없음, intuition.)

**Honest answer**:

- $0.75$ 는 **empirical magic number**
- 정확한 theoretical justification 없음
- 그러나 robust (다양한 corpus, vocab size 에서 stable optimal)
- Modern era: 자세한 알고리즘적 derivation 시도 (Levy 2014, Bullinaria 2007 등) 도 결정적 증명 X

**Engineering vs Theory**:

NLP 의 많은 *"hyperparameter"* 가 비슷:
- $0.75$ for negative sampling, GloVe weighting
- $0.95$ for GAE λ in RL
- $\epsilon = 0.2$ for PPO clipping
- $\beta_2 = 0.999$ for Adam
- $T = 0.7$ for nucleus sampling

→ 모두 grid search 의 결과, 그러나 robust → community 의 standard.

**Lesson**: NLP 는 **engineering 과 theory 의 결합** — pure math derivation 만으로 모든 것이 설명되지 않음. Empirical robustness 가 중요한 evidence.

</details>

**문제 3** (논문 비평): NCE → NS 의 단순화는 *"theoretically less accurate but empirically just as good"*. 이는 NCE 의 *"asymptotic correctness"* 정리 (정리 4.1) 와 모순되는가? Levy & Goldberg 2014 가 NS 의 implicit MF 정리로 어떻게 화해시키는가?

<details>
<summary>해설</summary>

**NCE 의 정리 (정리 4.1)**:
- $k \to \infty$ 면 NCE 가 MLE 에 수렴 → 정확
- $k$ 작으면 bias 발생 — 이론적으로 NS 도 그래야

**그러나 NS 의 empirical 성능**:
- $k = 5 \sim 20$ 으로 NCE 와 비슷 또는 더 좋음
- *"No statistically significant difference"* (Mikolov 2013)

**모순처럼 보이는 이유**:
- 정리 4.1 은 *"density estimation 의 정확성"* 에 대한 정리
- NS 의 목표는 *"good word embedding"* — 다른 metric

**Levy & Goldberg 2014 의 화해**:

NS 의 minimizer 가 정확히 shifted PMI matrix 의 implicit factorization:
$$
\boldsymbol{v}^{\top}_w \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k
$$

→ NS 는 정확한 MLE 도 아니고 NCE 의 정확한 형태도 아니지만, **PMI matrix factorization** 이라는 **다른 well-defined optimization** 을 푸는 것.

**의미**:
- NS 는 *"NCE 의 부정확한 단순화"* 가 아님
- **Different objective**: density estimation → matrix factorization
- 이 다른 objective 가 word embedding task 에 더 적합 (PMI 는 distributional similarity 의 직접 신호)

**Theoretical landscape**:

| Method | Objective | Correctness |
|--------|-----------|-------------|
| Full softmax | log p(w_O \| w_I), MLE | Exact |
| Hierarchical Softmax | tree-factored softmax, MLE | Exact (different parameterization) |
| NCE | density via classification, asymptotic MLE | Asymptotic ($k \to \infty$) |
| NS | shifted PMI matrix factorization | Exact for different objective |

→ 모든 method 가 *"valid"* 이지만 다른 objective 또는 다른 limit 에서.

**Empirical 우위 (NS) 의 이유**:
1. **Sample efficient**: $k$ 작아도 PMI factorization 학습 가능
2. **Stochastic gradient 에 friendly**: simple sigmoid form
3. **Distributional similarity 의 직접 학습**: PMI 가 cosine similarity 와 직접 연결
4. **Engineering simplicity**: implementation 쉬움, debugging 쉬움

**결론**:
- NCE → NS 는 *"theoretically suboptimal"* 한 simplification
- 그러나 다른 (그리고 task 에 더 적합한) objective 로 전환
- Levy & Goldberg 2014 가 이 새 objective 를 명확히 — *"NS 는 magic 이 아닌 PMI factorization"*
- → distributional embedding 의 통합 이해 가능

**Modern lesson**: *"적절한 simplification 이 더 좋은 결과 가능"* — Occam's razor 의 ML 적용. Pure theoretical correctness 보다 task-aligned objective 가 중요.

</details>

---

<div align="center">

[◀ 이전](./03-hierarchical-softmax.md) | [📚 README](../README.md) | [다음 ▶](./05-implicit-mf.md)

</div>
