# 05. Levy & Goldberg (2014) — Implicit Matrix Factorization

## 🎯 핵심 질문

- **Skip-gram with Negative Sampling (SGNS) 의 optimal solution 이 정말로 shifted PMI matrix $\boldsymbol{v}_w \cdot \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k$** 의 implicit factorization 인 정확한 증명은?
- 이 정리가 NLP 에 미친 영향 — *"Word2Vec 의 magic 은 사실 PMI"* 의 의미?
- 두 시각 (count-based PMI + SVD vs prediction-based NN) 이 같은 representation 을 학습한다는 통합적 의미는?
- $-\log k$ shift 의 직관적 의미 — negative sample 수가 PMI 의 어떤 *"threshold"* 를 결정하는가?
- 이 정리의 한계 — finite corpus, optimization noise, hyperparameter 의 영향?

---

## 🔍 왜 Levy & Goldberg 2014 가 Distributional Embedding 의 통합 이론인가

2013–2014 년 NLP 의 통념:
- Word2Vec (SGNS) — 신경망 기반 *"새로운"* embedding 방법
- LSA / PPMI + SVD — 전통적 *"낡은"* matrix factorization 방법
- 두 접근이 본질적으로 다르다고 인식

**Levy & Goldberg 2014** *"Neural Word Embedding as Implicit Matrix Factorization"* (NeurIPS 2014):

> SGNS 의 optimal solution 이 정확히 **shifted PMI matrix** 의 low-rank factorization 임을 증명.

$$
\boxed{\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k}
$$

→ Word2Vec = PMI matrix factorization. **두 시각의 통합**.

이 통찰의 영향:
1. **Theoretical clarity**: Word2Vec 의 magic 이 사라짐 — 이미 알려진 PMI signal 의 다른 추출
2. **Hyperparameter understanding**: $k$ 의 역할이 PMI threshold (negative sampling 수) 로 명확
3. **Algorithmic insights**: SVD 도 같은 task 에 강력 (Levy 2015 의 baseline)
4. **Modern framework**: distributional embedding 의 통합 이론

이 문서는 정리의 step-by-step 증명, 의미, 그리고 Levy 2015 (Ch2-04) 의 후속 결과를 다룹니다.

---

## 📐 수학적 선행 조건

- [04. Negative Sampling](./04-negative-sampling.md) — SGNS objective
- [02. Skip-gram Objective](./02-skipgram-objective.md) — full softmax baseline
- [Ch2-03 PMI](../ch2-distributional-semantics/03-pmi-ppmi.md) — PMI 정의, shifted PMI
- [Ch2-02 LSA · SVD](../ch2-distributional-semantics/02-lsa-svd.md) — matrix factorization
- **ML Fundamentals**: gradient, partial derivative, optimization
- **Calculus**: 미분, $\arg\min$ 의 first-order condition

---

## 📖 직관적 이해

### 두 시각의 통합

**Count-based** (전통적):
1. corpus → co-occurrence matrix $C \in \mathbb{R}^{V \times C}$
2. PMI transformation: $M_{ij} = \mathrm{PMI}(w_i, c_j)$
3. SVD: $M \approx U \Sigma V^{\top}$
4. word embedding = $U$

**Prediction-based** (Word2Vec):
1. corpus → (center, context) pairs
2. SGNS optimization: $\arg\min \ell_{\text{NS}}$
3. word embedding = $W_{\text{in}}$

**Levy & Goldberg 2014**: 두 결과가 **수학적으로 등가** — 같은 PMI matrix 의 다른 factorization 알고리즘.

### Shift $-\log k$ 의 의미

negative sample 수 $k$ 가 클수록 → shift 더 큼 → 더 큰 PMI threshold 만 학습.

- $k = 5$: $\log k \approx 1.6$ → moderate threshold
- $k = 20$: $\log k \approx 3.0$ → strict threshold
- $k = 1$: $\log k = 0$ → raw PMI

→ $k$ 가 *"informativeness threshold"* 의 역할.

### 그림: SGNS = PMI Factorization

```
SGNS optimization:
  minimize -Σ log σ(v_w · v'_c) - k Σ E[log σ(-v_w · v'_neg)]
                     │
                     ▼ (Levy & Goldberg 2014)
                     
  optimal: v_w · v'_c = PMI(w, c) - log k
  
                     ↕ equivalently
                     
  Matrix view:
    [v_w]                    [PMI(w₁, c₁) - log k    PMI(w₁, c₂) - log k    ...]
    [v_w]   [v'_c v'_c ...]  [PMI(w₂, c₁) - log k    ...                       ]
    [...] × [             ]  [...                                              ]
    
    (V × d)   (d × C)      =  (V × C) shifted PMI matrix
    
    rank-d factorization
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — SGNS Expected Loss (Per-Pair)

word $w$, context $c$. SGNS 의 single pair loss (정의 4.2):
$$
\ell_{\text{NS}}(w, c) = -\log \sigma(\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c) - k \cdot \mathbb{E}_{c_n \sim P_n}[\log \sigma(-\boldsymbol{v}_w^{\top} \boldsymbol{v}'_{c_n})]
$$

corpus 의 expected loss (모든 pair 의 frequency-weighted):
$$
\mathcal{L}(\boldsymbol{v}, \boldsymbol{v}') = \sum_w \sum_c \#(w, c) \cdot \log \sigma(\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c) + k \sum_w \#(w) \cdot \mathbb{E}_{c_n \sim P_n}[\log \sigma(-\boldsymbol{v}_w^{\top} \boldsymbol{v}'_{c_n})]
$$

(maximization form. $\#(w, c) = $ corpus 의 (w, c) pair 수.)

### 정의 5.2 — Per-Pair Objective (Decomposed)

특정 pair $(w, c)$ 에 대한 expected loss 의 contribution:
$$
\ell(w, c) = \#(w, c) \log \sigma(x) + \#(w) \cdot \frac{\#(c)}{|D|} \cdot k \cdot \log \sigma(-x)
$$

여기서 $x = \boldsymbol{v}_w^{\top} \boldsymbol{v}'_c$ 의 dot product 를 변수로 보고, $P_n(c) = \#(c) / \lvert D \rvert$ (Mikolov 의 unigram-based, $\alpha = 1$ 단순화 가정).

### 정의 5.3 — Optimal Solution (정리 5.1)

각 $(w, c)$ pair 의 optimal $x^*$:
$$
\boxed{x^* = \boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \log \frac{\#(w, c) \cdot \lvert D \rvert}{\#(w) \cdot \#(c) \cdot k} = \mathrm{PMI}(w, c) - \log k}
$$

여기서:
- $\mathrm{PMI}(w, c) = \log[\#(w, c) \lvert D \rvert / (\#(w) \#(c))]$ (Ch2-03 정의 3.1 의 count form)
- $-\log k$: shift

### 정의 5.4 — Shifted PMI Matrix

$$
M^{\text{SGNS}}_{wc} = \mathrm{PMI}(w, c) - \log k
$$

→ 이 matrix 의 low-rank factorization 이 SGNS 의 implicit goal.

### 정의 5.5 — SGNS as Matrix Factorization

SGNS 의 학습된 embedding:
- $W \in \mathbb{R}^{V \times d}$: word embedding ($\boldsymbol{v}$ 모음)
- $C \in \mathbb{R}^{V \times d}$: context embedding ($\boldsymbol{v}'$ 모음)

→ $W C^{\top} \approx M^{\text{SGNS}}$ — **rank-$d$ factorization**.

---

## 🔬 정리와 증명

### 정리 5.1 (Levy & Goldberg 2014, 정리 1)

SGNS 의 expected per-pair loss 의 minimizer:
$$
\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k
$$

가정: $P_n(c) = \#(c) / \lvert D \rvert$ (unigram, $\alpha = 1$ — 일반화 가능).

**증명** (step-by-step):

**Step 1 — Per-pair loss 의 정확한 form**:

전체 expected loss 를 $x = \boldsymbol{v}_w^{\top} \boldsymbol{v}'_c$ 의 함수로 분리.

corpus 에서 (w, c) pair 의 등장 횟수: $\#(w, c)$
negative sampling 에서 (w, c) pair 의 expected 횟수: $\#(w) \cdot k \cdot P_n(c) = \#(w) \cdot k \cdot \#(c) / \lvert D \rvert$

→ pair $(w, c)$ 의 expected loss contribution:
$$
\ell(w, c; x) = \#(w, c) \log \sigma(x) + \frac{\#(w) \#(c) k}{\lvert D \rvert} \log \sigma(-x)
$$

**Step 2 — First-order condition**:

$\sigma'(x) = \sigma(x)(1 - \sigma(x))$.

$\frac{\partial \log \sigma(x)}{\partial x} = 1 - \sigma(x) = \sigma(-x)$.

$\frac{\partial \log \sigma(-x)}{\partial x} = -\sigma(x)$.

$$
\frac{\partial \ell}{\partial x} = \#(w, c) \cdot \sigma(-x) - \frac{\#(w) \#(c) k}{\lvert D \rvert} \cdot \sigma(x)
$$

**Step 3 — $\partial \ell / \partial x = 0$ 풀기**:

$$
\#(w, c) \sigma(-x) = \frac{\#(w) \#(c) k}{\lvert D \rvert} \sigma(x)
$$

$$
\frac{\sigma(-x)}{\sigma(x)} = \frac{\#(w) \#(c) k}{\lvert D \rvert \#(w, c)}
$$

$\sigma(-x)/\sigma(x) = e^{-x}$ (sigmoid identity).

$$
e^{-x} = \frac{\#(w) \#(c) k}{\lvert D \rvert \#(w, c)}
$$

$$
x = \log \frac{\lvert D \rvert \#(w, c)}{\#(w) \#(c) k} = \log \frac{\#(w, c) \lvert D \rvert}{\#(w) \#(c)} - \log k = \mathrm{PMI}(w, c) - \log k \qquad \square
$$

**의의**: SGNS 의 optimal point 가 정확히 shifted PMI matrix 의 entry. matrix 전체로 보면 **PMI matrix 의 implicit factorization**.

### 따름 정리 5.2 (Hyperparameter $k$ 의 역할)

$k$ 가 클수록 shift $\log k$ 가 큼 → optimal $x = \mathrm{PMI} - \log k$ 가 작아짐 → low-PMI pair 의 dot product 가 negative.

→ $k$ 가 **PMI threshold** 의 역할 — $\mathrm{PMI}(w, c) > \log k$ 인 pair 만 의미 있는 representation.

### 정리 5.3 (Sufficient Embedding Dimension)

corpus 의 PMI matrix 의 rank 가 $r$. SGNS 가 정확한 PMI factorization 을 달성하려면 $d \geq r$.

$d < r$ 면 SVD 의 best rank-$d$ approximation (Eckart-Young, Ch2-02 정리 2.1) 와 동등 — Frobenius norm 최소.

**의미**: 충분한 embedding dim 에서 SGNS = exact PMI factorization. 부족하면 best low-rank approximation.

### 정리 5.4 (PPMI 와의 관계)

SGNS 의 optimal $\boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k$ 가 negative 인 경우 ($\mathrm{PMI} < \log k$) 는 *"informationless"* — 이 dot product 가 매우 negative 가 되도록 학습.

→ 효과적으로 **shifted PPMI** ($\max(\mathrm{PMI} - \log k, 0)$) 의 representation 학습.

Levy & Goldberg 의 SPPMI (shifted PPMI):
$$
\mathrm{SPPMI}_k(w, c) = \max(\mathrm{PMI}(w, c) - \log k, 0)
$$

→ SVD of SPPMI 가 SGNS 와 거의 동등 (Ch2-04 의 Levy 2015 결과).

---

## 💻 NumPy 구현 검증

### 실험 1 — 작은 corpus 에서 PMI matrix 직접 구축

```python
import numpy as np
from collections import Counter
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(2000)]
w2i = {w: i for i, w in enumerate(V_words)}
V_size = len(V_words)

# Co-occurrence with window ±2 (small)
window = 2
co = np.zeros((V_size, V_size))
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for dt in range(-window, window + 1):
        if dt == 0 or t + dt < 0 or t + dt >= len(tokens): continue
        c = tokens[t + dt]
        if c in w2i:
            co[i, w2i[c]] += 1

D = co.sum()
print(f'Total pairs |D|: {D:,.0f}')

# PMI
w_count = co.sum(axis=1)
c_count = co.sum(axis=0)
PMI = np.log((co * D + 1e-10) / (w_count[:, None] * c_count[None, :] + 1e-10))
print(f'PMI range: [{PMI.min():.2f}, {PMI.max():.2f}]')

# Shifted PMI for k = 5
k = 5
SPMI_k = PMI - np.log(k)
PPMI_k = np.maximum(SPMI_k, 0)
print(f'SPPMI(k=5) sparsity: {(PPMI_k == 0).mean():.2%}')
```

### 실험 2 — SVD of SPPMI (Levy 2014 의 baseline)

```python
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix

d = 100
U, s, Vt = svds(csr_matrix(PPMI_k), k=d)
U, s, Vt = U[:, ::-1], s[::-1], Vt[::-1]

# Word embedding via SVD
W_svd = U * np.sqrt(s)                                # symmetric weighting

def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def nearest(word, W, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(V_words[j], cos_sim(W[i], W[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

print("\nSVD of SPPMI(k=5) — 'cat' nearest:")
for n, s in nearest('cat', W_svd, 5):
    print(f'  {n:<15} ({s:.4f})')
```

### 실험 3 — SGNS 학습 후 dot product 가 PMI 인지 확인

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipGramNS(nn.Module):
    def __init__(self, V, d=100):
        super().__init__()
        self.W_in  = nn.Embedding(V, d)
        self.W_out = nn.Embedding(V, d)
    
    def loss(self, c, ctx, neg):
        v_in  = self.W_in(c)
        v_pos = self.W_out(ctx)
        v_neg = self.W_out(neg)
        pos_loss = -F.logsigmoid((v_in * v_pos).sum(-1))
        neg_loss = -F.logsigmoid(-torch.bmm(v_neg, v_in.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return (pos_loss + neg_loss).mean()

# Training
torch.manual_seed(0)
model = SkipGramNS(V_size, d=100)
opt = torch.optim.Adam(model.parameters(), lr=0.005)

window = 2
pairs = []
for t, w in enumerate(tokens):
    if w not in w2i: continue
    for dt in range(-window, window + 1):
        if dt == 0 or t + dt < 0 or t + dt >= len(tokens): continue
        c = tokens[t + dt]
        if c in w2i:
            pairs.append((w2i[w], w2i[c]))

# Negative sampling table
probs = np.array([unigram_cnt[w] for w in V_words], dtype=float)
probs /= probs.sum()
table = np.random.choice(V_size, size=10**6, p=probs)
table = torch.from_numpy(table.astype(np.int64))

import random
random.shuffle(pairs)
batch_size, k_neg = 256, 5

for epoch in range(3):
    losses = []
    for b in range(0, min(50000, len(pairs)), batch_size):
        batch = pairs[b:b+batch_size]
        c = torch.tensor([p[0] for p in batch])
        ctx = torch.tensor([p[1] for p in batch])
        neg = table[torch.randint(0, len(table), (len(batch), k_neg))]
        loss = model.loss(c, ctx, neg)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f'Epoch {epoch}: loss = {np.mean(losses):.4f}')

# Verify: SGNS dot product ≈ PMI - log(k_neg)
W = model.W_in.weight.data.numpy()
C = model.W_out.weight.data.numpy()
sgns_matrix = W @ C.T
predicted_shifted_pmi = PMI - np.log(k_neg)

# Sample 100 (w, c) pairs with high co-occurrence
pairs_idx = np.argsort(co.flatten())[-100:]
ws = pairs_idx // V_size
cs = pairs_idx % V_size

import matplotlib.pyplot as plt
plt.scatter(predicted_shifted_pmi[ws, cs], sgns_matrix[ws, cs], alpha=0.5)
plt.plot([-2, 8], [-2, 8], 'r--', label='y = x')
plt.xlabel(f'PMI - log({k_neg})')
plt.ylabel('SGNS dot product')
plt.title('Levy & Goldberg 2014: SGNS ≈ shifted PMI')
plt.legend()
plt.savefig('sgns_pmi.png', dpi=150)
```

→ scatter plot 이 대각선 근처 → 정리 5.1 의 실증.

### 실험 4 — SGNS vs SPPMI + SVD 의 word similarity 비교

```python
test_pairs = [('cat', 'dog'), ('man', 'woman'), ('king', 'queen'),
              ('happy', 'sad'), ('big', 'small'), ('cat', 'computer')]

print(f'{"pair":<25} {"SGNS":>8} {"SPPMI+SVD":>12}')
print('-' * 50)
for w1, w2 in test_pairs:
    if w1 in w2i and w2 in w2i:
        i1, i2 = w2i[w1], w2i[w2]
        sgns_sim = cos_sim(W[i1], W[i2])
        svd_sim = cos_sim(W_svd[i1], W_svd[i2])
        print(f'{w1}-{w2:<20} {sgns_sim:>8.3f} {svd_sim:>12.3f}')

# 두 방법이 비슷한 ranking — Levy 2015 의 결과 재현
```

---

## 🔗 실전 활용

### 1. Distributional Embedding 의 통합 이해

이 정리 이후 NLP 가 *"count vs prediction"* 의 false dichotomy 에서 벗어남:
- 모든 distributional embedding = PMI matrix 의 다른 factorization
- Hyperparameter 가 결정적 (Levy 2015)

### 2. Modern Embedding 의 lessons

- **GloVe** (Ch4): 명시적 co-occurrence factorization — Levy 정리의 직접 응용
- **FastText** (Ch6): subword PMI factorization
- **BERT/GPT** (Ch7): contextual *"PMI"* — context-aware version of distributional

### 3. Knowledge Graph Embedding 의 연결

TransE, RotatE 의 implicit MF formulation 도 비슷한 framework — entity-relation matrix factorization.

### 4. Recommender Systems

implicit feedback (clicks) → log-odds matrix → factorization. NCE/NS 의 idea 가 user-item interaction 에 directly 적용.

### 5. Self-supervised Learning 의 InfoNCE

van den Oord 2018 의 *"Representation Learning with Contrastive Predictive Coding"*:
$$
\mathcal{L}_{\text{InfoNCE}} = -\mathbb{E}\left[\log \frac{f(x_i, c_i)}{\sum_j f(x_j, c_i)}\right]
$$

→ NCE/NS 의 일반화. mutual information $I(X; C)$ 의 lower bound — *"PMI 의 일반화"*.

### 6. Modern Pretrained LM 의 implicit MF

BERT, GPT 의 attention matrix 도 **soft PMI matrix** 의 contextual version 으로 해석 가능. Anthropic 의 *"Mathematical Framework for Transformer Circuits"* 가 attention 의 정확한 의미 분석.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| $P_n(c) = \#(c) / \lvert D \rvert$ (unigram, $\alpha = 1$) | $\alpha = 0.75$ 시 PMI 변형 (Ch2-04 정리 4.3) |
| 모든 pair 가 independent | 실제로 corpus 의 sentence 구조 영향 |
| Sufficient embedding dim ($d \geq r$) | 부족하면 best rank-$d$ approximation |
| Convergence 가 global optimum | SGD 의 local minima 가능 — 그러나 empirical 우수 |
| Finite corpus 의 PMI estimation | sparse data — Ch2-03 의 PPMI clipping |
| SGNS optimization 의 정확성 | regularization 없음, weight decay 영향 |
| Static embedding | polysemy — contextual embedding (Ch7) |

---

## 📌 핵심 정리

$$\boxed{\text{SGNS optimum: } \boldsymbol{v}_w^{\top} \boldsymbol{v}'_c = \mathrm{PMI}(w, c) - \log k}$$

| 양 | 의미 |
|----|------|
| $\mathrm{PMI}(w, c)$ | distributional association |
| $-\log k$ | negative sampling shift, *"PMI threshold"* |
| $k$ small | low threshold, more pairs informative |
| $k$ large | high threshold, only strong association |
| Matrix view | $W C^{\top} \approx M^{\text{SGNS}}$ — rank-$d$ factorization |
| 통합 의의 | Word2Vec = PMI matrix factorization |
| 후속 (Levy 2015) | SVD of SPPMI ≈ SGNS 성능 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 정리 5.1 의 증명에서 $\sigma(-x)/\sigma(x) = e^{-x}$ 를 어떻게 도출하는가? sigmoid 의 어떤 property 인가?

<details>
<summary>해설</summary>

**Sigmoid identity**:
$$
\sigma(x) = \frac{1}{1 + e^{-x}}, \quad \sigma(-x) = \frac{1}{1 + e^x} = \frac{e^{-x}}{e^{-x} + 1} = \frac{e^{-x}}{1 + e^{-x}}
$$

**비율**:
$$
\frac{\sigma(-x)}{\sigma(x)} = \frac{e^{-x}/(1 + e^{-x})}{1/(1 + e^{-x})} = e^{-x}
$$

→ sigmoid 의 **logistic property**: $\sigma(-x) = \sigma(x) \cdot e^{-x}$.

**Equivalent form**:
$$
\sigma(x) + \sigma(-x) = 1, \quad \log \frac{\sigma(x)}{\sigma(-x)} = x
$$

(logit ↔ probability inverse).

**증명에서의 활용**:

정리 5.1 의 first-order condition:
$$
\#(w, c) \sigma(-x) = \frac{\#(w) \#(c) k}{\lvert D \rvert} \sigma(x)
$$

양변을 $\sigma(x)$ 로 나누면:
$$
\#(w, c) \cdot \frac{\sigma(-x)}{\sigma(x)} = \frac{\#(w) \#(c) k}{\lvert D \rvert}
$$

$\sigma(-x)/\sigma(x) = e^{-x}$ 대입:
$$
\#(w, c) e^{-x} = \frac{\#(w) \#(c) k}{\lvert D \rvert}
$$

$e^{-x}$ 풀기:
$$
e^{-x} = \frac{\#(w) \#(c) k}{\lvert D \rvert \#(w, c)}
$$

log 양변:
$$
x = -\log \left(\frac{\#(w) \#(c) k}{\lvert D \rvert \#(w, c)}\right) = \log \frac{\lvert D \rvert \#(w, c)}{\#(w) \#(c) k}
$$

PMI 정의 (count form, Ch2-03 정의 3.4):
$$
\mathrm{PMI}(w, c) = \log \frac{\#(w, c) \cdot \lvert D \rvert}{\#(w) \#(c)}
$$

→ $x = \mathrm{PMI}(w, c) - \log k$ $\square$.

**Geometric intuition**:
- sigmoid 의 odds (logit) 가 PMI - log k
- Negative sampling 이 PMI threshold $\log k$ 를 implicit 하게 implement
- $k$ ↑ → threshold ↑ → 더 strict 한 association 만 학습

</details>

**문제 2** (심화): 정리 5.1 의 가정 *"$P_n(c) = \#(c) / \lvert D \rvert$ (unigram)"* 은 Mikolov 의 default $P_n(c) \propto \#(c)^{0.75}$ 와 다르다. $\alpha = 0.75$ 일 때 SGNS 의 optimal solution 은?

<details>
<summary>해설</summary>

**일반화된 정리**:

$P_n(c) = \#(c)^\alpha / Z_\alpha$, $Z_\alpha = \sum_{c'} \#(c')^\alpha$.

같은 derivation 반복:

Per-pair loss:
$$
\ell(w, c; x) = \#(w, c) \log \sigma(x) + \#(w) \cdot k \cdot \frac{\#(c)^\alpha}{Z_\alpha} \log \sigma(-x)
$$

First-order:
$$
\#(w, c) \sigma(-x) = \#(w) \cdot k \cdot \frac{\#(c)^\alpha}{Z_\alpha} \cdot \sigma(x)
$$

$\sigma(-x)/\sigma(x) = e^{-x}$:
$$
e^{-x} = \frac{\#(w) k \#(c)^\alpha}{Z_\alpha \#(w, c)}
$$

$$
x = \log \frac{Z_\alpha \#(w, c)}{\#(w) k \#(c)^\alpha}
$$

이를 PMI 와 비교:
$$
x = \log \frac{\#(w, c) \cdot \lvert D \rvert}{\#(w) \#(c)} - \log \left(\frac{\lvert D \rvert k \#(c)^{\alpha - 1}}{Z_\alpha}\right)
$$
$$
= \mathrm{PMI}(w, c) - \log k - \log \frac{\lvert D \rvert \#(c)^{\alpha - 1}}{Z_\alpha}
$$

또는:
$$
x = \log \frac{\#(w, c) Z_\alpha}{\#(w) \#(c)^\alpha k}
$$

이는 **smoothed PMI** ($\alpha < 1$ 일 때 frequent context downweighted):
$$
\mathrm{PMI}_\alpha(w, c) = \log \frac{p(w, c)}{p(w) p_\alpha(c)}
$$

(with $p_\alpha(c) = \#(c)^\alpha / Z_\alpha$, Ch2-04 정의 4.4).

**결론**: $P_n \propto \#(c)^\alpha$ 면 SGNS 는 **smoothed PMI** $\mathrm{PMI}_\alpha$ matrix factorization 학습.

**의미**:
- $\alpha = 0.75$ (Mikolov default): smoothed PMI factorization
- frequent context 의 영향 감소 → distributional similarity 향상
- Levy & Goldberg 의 단순화 ($\alpha = 1$) 는 정리의 base case

**Levy 2015 의 hyperparameter ablation**:
- SVD of SPPMI 도 같은 $\alpha = 0.75$ 적용 시 SGNS 와 동등
- 알고리즘 (SGNS vs SVD) 의 차이가 아닌, **PMI 의 어떤 변형을 factorize 하느냐** 가 quality 결정

</details>

**문제 3** (논문 비평): Levy & Goldberg 2014 의 정리는 *"SGNS 의 magic 이 사라진다"* 고 해석되기도 하지만, 다른 한편으로 *"SGNS 가 PMI 를 efficiently extract"* 하는 것을 입증한 것이다. 어느 해석이 맞는가? Modern era 의 LLM (BERT, GPT) 도 같은 *"implicit MF"* 의 일반화로 해석 가능한가?

<details>
<summary>해설</summary>

**두 해석**:

**(1) "Magic 사라짐" view**:
- SGNS 가 새 algorithm 이 아닌 PMI 의 변형
- 신경망이 마법이 아니라 **이미 알려진 통계적 신호의 다른 추출**
- → 심리적 deflation: *"우리가 진짜로 새 발견 한 게 없네"*

**(2) "Efficient extraction" view**:
- SGNS 가 PMI matrix 를 SGD 로 factorize — explicit SVD 보다 scalable
- 같은 정보를 다른 way 로 추출 가능함을 발견
- → **algorithm engineering 의 가치** 입증

**Author intent (Levy & Goldberg)**: 후자에 더 가까움. paper 의 의도는 *"통합 framework 제시"*, "deflation" 이 아님.

**Empirical implications**:
- 작은 corpus: SVD 가 더 정확 (closed-form solution)
- 큰 corpus: SGNS 가 더 효율 (stochastic, no $V \times V$ matrix)
- Levy 2015 의 결론: 둘 다 **competitive**, 알고리즘 선택은 engineering trade-off

**Modern LLM (BERT, GPT) 와의 연결**:

**Implicit MF view 의 일반화**:

- BERT 의 self-attention: $\text{softmax}(QK^{\top}/\sqrt{d}) V$ — soft *"context-aware"* PMI
- GPT 의 causal attention: 같은 form, masked
- Pretraining objective (MLM/CLM): contextual word distribution 학습 → implicit *"context PMI matrix"* factorization

**최근 연구**:
- Ethayarajh 2019 *"How Contextual are Contextualized Word Representations"* — BERT embedding 의 anisotropy 분석
- Anthropic 의 *"Transformer Circuits"* — attention 의 정확한 의미 분해 (induction head, etc.)
- Reif 2019 *"Visualizing and Measuring the Geometry of BERT"* — embedding space 의 geometric structure

**Future implications**:

만약 BERT/GPT 도 implicit MF 라면:
- Modern LLM 의 *"emergent abilities"* 도 distributional 신호의 정교한 추출
- *"AGI"* 와 *"good language model"* 의 boundary 가 distributional limit 에서 분리

**Bender & Koller 2020 의 비판** (Ch2-01 문제 3 참조):
- LLM 이 *"form 만 학습하고 meaning 못 학습"*
- → distributional view 의 한계 인정

**Levy 정리의 영원한 통찰**:
- *"Algorithm 의 novelty"* 보다 *"objective 의 잘 이해"* 가 중요
- Hidden mathematical structure 를 발견하는 것이 progress
- → ML 의 *"interpretability research"* 의 prototype

**결론**:
- Magic 사라짐 vs Efficient extraction: 둘 다 부분적으로 맞음
- 더 정확하게: *"Mystification 의 해소 + 통합 framework 의 제공"*
- Modern LLM: same lesson 의 contextual / scaled version
- 이론적 통찰이 community 의 mature understanding 의 단계

</details>

---

<div align="center">

[◀ 이전](./04-negative-sampling.md) | [📚 README](../README.md) | [다음 ▶](../ch4-glove/01-glove-motivation.md)

</div>
