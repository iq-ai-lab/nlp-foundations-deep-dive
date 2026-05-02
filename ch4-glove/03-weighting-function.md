# 03. Weighting Function $f(x)$ 의 설계

## 🎯 핵심 질문

- GloVe 의 weighting function $f(x) = (x/x_{\max})^\alpha$ for $x < x_{\max}$, else $1$ 의 **3 design 조건** (i) $f(0) = 0$, (ii) non-decreasing, (iii) cap at $x_{\max}$ 의 motivation 은?
- 왜 $\alpha = 3/4$, $x_{\max} = 100$ 인가 — Mikolov 의 negative sampling $P_n \propto U^{0.75}$ 와 같은 exponent 의 의미?
- Weighting 없이 raw least squares 면 무엇이 잘못되는가 — frequent vs rare co-occurrence 의 noise 분포?
- Pennington 2014 의 ablation — $\alpha = 1/2, 3/4, 1$ 비교, $x_{\max} = 50, 100, 200$ 비교의 sensitivity?
- Weighting 의 일반적 lessons — modern era 의 RLHF reward weighting, contrastive learning 의 negative weighting 으로 이어지는 흐름?

---

## 🔍 왜 Weighting Function 이 GloVe 의 결정적 요소인가

GloVe 의 raw objective (Ch4-02 의 derivation 결과):
$$
J_{\text{raw}} = \sum_{i, j : X_{ij} > 0} (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

→ **모든 nonzero co-occurrence pair 가 같은 weight**.

문제:
1. **Frequent pair 의 dominance**: *(the, of)* 의 $X = 10^6$ 의 squared error 가 *(cat, purr)* 의 $X = 10$ 의 squared error 100x 더 큼 → frequent pair 가 학습 dominated
2. **Rare pair 의 noise**: $X_{ij} = 1$ 의 single observation 이 unreliable — fitting 에 weight 주면 overfitting
3. **Zero pair 의 handling**: $\log 0 = -\infty$ → fit 불가능, 제외해야

**Weighted objective**:
$$
J = \sum_{i, j} f(X_{ij}) \cdot (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

$f(X_{ij})$ 가:
- $f(0) = 0$ → unseen pair 자동 제외
- non-decreasing → frequent 가 rare 보다 많이 contribute
- cap → super-frequent 의 dominance 방지

이 문서는 $f$ 의 design rationale, $\alpha = 3/4, x_{\max} = 100$ 의 정당화, 그리고 modern weighting schemes 로의 연결을 다룹니다.

---

## 📐 수학적 선행 조건

- [02. GloVe Objective 한 줄 유도](./02-glove-derivation.md) — final objective 의 도출
- [Ch3-04 Negative Sampling](../ch3-word2vec/04-negative-sampling.md) — $P_n \propto U^{0.75}$
- [Ch2-04 Word-Context Embedding](../ch2-distributional-semantics/04-word-context-embedding.md) — Levy 2015 의 hyperparameter 분석
- **Optimization**: weighted least squares
- **Statistics**: variance of estimator, frequency 와 noise 의 관계

---

## 📖 직관적 이해

### Weighting 의 두 효과

**(1) Frequent pair 의 cap**:

corpus 에서 *(the, of)* 같은 frequent pair 는 매우 reliable observation. 그러나 이미 충분한 정보 — additional gradient 의 marginal value 작음.

cap (= $x_{\max}$ 이상 weight = 1) 으로 더 이상 weight 안 늘어남.

**(2) Rare pair 의 dampening**:

$X_{ij} = 1$ 이면 single observation — noise/signal 비율 높음. 작은 weight 로 fit 영향 줄임.

→ **mid-frequency pair 가 가장 informative** — 학습 signal 의 핵심.

### $f(x)$ 의 모양

```
f(x)  ▲
  1   │       ┌────────────────  ← cap at x_max
      │      ╱
      │    ╱
      │  ╱  ← rising as power
   0  │╱_______________________ x
      0    x_max=100
      
      f(x) = (x/x_max)^α   for x < x_max
           = 1              for x ≥ x_max
      
      α = 3/4: 부드러운 rising
      α = 1:   linear
      α = 1/2: 더 빠른 saturation
```

### Mikolov 의 $0.75$ 와의 연결

Word2Vec 의 $P_n(w) \propto U(w)^{0.75}$ 와 GloVe 의 $\alpha = 0.75$ 는 **같은 exponent**:
- 둘 다 *"frequency 의 fractional power 로 weight"*
- frequent 의 over-emphasis 방지
- rare 의 보존
- → distributional embedding 의 **공통 lesson**

### 그림: Weighted vs Unweighted

```
co-occurrence frequencies 분포 (Brown corpus):

X = 1    ████████████████ (대다수, noisy)
X = 10   ████ (mid-freq, informative)
X = 100  ██ (frequent)
X > 100  █ (super-frequent, the/of/and)

Unweighted least squares:
  - X=1 의 noise 가 frequent X 의 reliable 한 영향 압도
  - X > 100 의 squared error 가 dominant → other 무시
  
Weighted f(X):
  X=1: f = 0.04 (작은 영향)
  X=10: f = 0.46 (mid 충분히 contribute)
  X=100: f = 1.0 (full weight)
  X>100: f = 1.0 (cap, no over-weighting)
  
  → mid-frequency 의 informative pair 가 dominant signal
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — GloVe Weighting Function

$$
\boxed{f(x) = \begin{cases} (x / x_{\max})^\alpha & \text{if } x < x_{\max} \\ 1 & \text{if } x \geq x_{\max} \end{cases}}
$$

with $x_{\max} = 100$, $\alpha = 3/4$ (Pennington 2014 의 default).

### 정의 3.2 — 3 Design 조건

(Pennington 2014 Section 3.1):

**(i) $f(0) = 0$**: unseen pair 의 자동 제외.
- 만약 $f(0) > 0$, $\log 0 = -\infty$ → $J$ 가 $-\infty$ × 0 의 indeterminate form
- $f(0) = 0$ 으로 해결: $0 \cdot (-\infty)^2 = 0$ (limit interpretation)

**(ii) Non-decreasing $f$**: frequent pair 가 rare 보다 많은 contribution.
- Power function $x^\alpha$ ($\alpha > 0$) 가 자연스럽게 만족
- 직관: 더 자주 본 association 일수록 학습 가치 높음

**(iii) $f(x) \leq 1$, cap at $x_{\max}$**: super-frequent pair 의 dominance 방지.
- *(the, of)* 같은 functional pair 가 학습 압도하는 것 방지
- 정확한 cap value 는 hyperparameter

### 정의 3.3 — Weighted Objective

$$
J = \sum_{i, j} f(X_{ij}) \cdot (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

(Ch4-02 정의 4.5 의 final form.)

### 정의 3.4 — 다른 Weighting 변형

비교를 위한 alternatives:

**Heaviside (binary)**:
$$
f_{\text{binary}}(x) = \begin{cases} 0 & x = 0 \\ 1 & x > 0 \end{cases}
$$

**Logarithmic**:
$$
f_{\log}(x) = \log(1 + x)
$$

**Linear with cap**:
$$
f_{\text{lin}}(x) = \min(x / x_{\max}, 1)
$$

→ Pennington 의 power function 이 empirical best.

---

## 🔬 정리와 증명

### 정리 3.1 (Weighting 의 정당성 — Statistical Argument)

co-occurrence count $X_{ij}$ 의 estimator variance 는 $X_{ij}$ 의 함수 (Poisson approximation):
$$
\text{Var}(\hat{X}_{ij}) \approx X_{ij}
$$

(corpus 의 sampling noise.)

**Weighted least squares optimal**: weight $\propto 1/\text{Var}$ → $\propto 1/X$.

그러나 GloVe 의 $f(x) \propto x^{0.75}$ 는 반대로 $X$ 가 클수록 weight 큼.

**해석**: GloVe 의 weighting 은 **statistical optimality** 가 아닌 **representation learning optimality**:
- frequent pair 가 더 stable signal 제공
- rare pair 의 single observation 은 noise dominant
- → learning 의 target 은 단순 fit 이 아닌 **generalization**

### 정리 3.2 (Power Exponent $\alpha = 3/4$ 의 Empirical Justification)

Pennington 2014 의 ablation:

| $\alpha$ | Word similarity | Analogy (Google) |
|----------|----------------|------------------|
| 1/4 | 67.2 | 73.4 |
| 1/2 | 70.1 | 76.8 |
| **3/4** | **70.5** | **77.2** |
| 1 | 69.8 | 76.4 |

→ $\alpha = 3/4$ 가 marginal 한 best.

**Mikolov 의 $P_n \propto U^{0.75}$ 와의 일치**: 둘 다 frequency 의 0.75 power 를 sweet spot 으로 발견 — distributional 학습의 universal heuristic.

### 정리 3.3 ($x_{\max} = 100$ 의 정당화)

corpus 의 co-occurrence 분포 (Zipf-like):
- 대부분 pair 가 small $X$ ($X = 1, 2, \ldots, 10$)
- 소수가 large $X$ ($X > 100$)

$x_{\max} = 100$:
- mid-frequency (5–50) 가 power function 의 main range
- super-frequent (> 100) 가 모두 cap → over-emphasis 방지

**Sensitivity ablation** (Pennington 2014):
- $x_{\max} = 50$: 비슷한 성능
- $x_{\max} = 100$: best
- $x_{\max} = 200$: 약간 저하

→ 100 근처 plateau, robust.

### 정리 3.4 (Weighting 없을 때의 Failure Mode)

unweighted objective:
$$
J_{\text{raw}} = \sum_{i, j : X_{ij} > 0} (\text{pred} - \log X_{ij})^2
$$

failure modes:
1. **Frequent dominance**: *(the, of)* 의 large $X$ 의 squared error 가 dominant
2. **Outlier sensitivity**: rare pair 의 noisy $\log X$ 가 fit 에 큰 영향
3. **Numerical instability**: $\log X_{ij}$ 가 $X_{ij} = 1$ 에서 0, $X_{ij} = 10^6$ 에서 14 — wide range

**Weighted 의 해결**:
- $f(X)$ 의 cap → frequent dominance 방지
- $f(X)$ 의 power → rare 의 weight 감소
- $f(0) = 0$ → undefined $\log 0$ 자동 제외

→ weighted objective 의 stability 와 quality 가 unweighted 보다 결정적으로 우수.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Weighting Function 의 plot

```python
import numpy as np
import matplotlib.pyplot as plt

def f_weight(x, x_max=100, alpha=0.75):
    return np.where(x < x_max, (x / x_max) ** alpha, 1.0)

x = np.linspace(0, 200, 500)
plt.figure(figsize=(8, 5))
for alpha in [0.25, 0.5, 0.75, 1.0]:
    plt.plot(x, f_weight(x, alpha=alpha), label=f'α={alpha}')
plt.axvline(100, ls='--', c='gray', alpha=0.5, label='x_max=100')
plt.xlabel('co-occurrence count X_ij')
plt.ylabel('weight f(X_ij)')
plt.title('GloVe weighting function f(x)')
plt.legend()
plt.savefig('glove_weighting.png', dpi=150)

# Pennington 의 default 강조
print(f'f(1)   = {f_weight(1):.4f}   (very rare)')
print(f'f(10)  = {f_weight(10):.4f}  (mid)')
print(f'f(50)  = {f_weight(50):.4f}  (frequent)')
print(f'f(100) = {f_weight(100):.4f} (at cap)')
print(f'f(1000) = {f_weight(1000):.4f} (super-freq, capped)')
```

### 실험 2 — Brown corpus 의 X distribution

```python
import nltk
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(3000)]
w2i = {w: i for i, w in enumerate(V_words)}
V_size = len(V_words)

# Co-occurrence
window = 5
X = np.zeros((V_size, V_size))
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for d in range(1, window + 1):
        for sign in [-1, 1]:
            if 0 <= t + sign * d < len(tokens):
                c = tokens[t + sign * d]
                if c in w2i:
                    X[i, w2i[c]] += 1.0 / d

# X 분포
nnz_vals = X[X > 0]
print(f'NNZ pairs: {len(nnz_vals):,}')
print(f'X range: {nnz_vals.min():.2f} ~ {nnz_vals.max():.0f}')
print(f'\n분포:')
for thresh in [1, 5, 10, 50, 100, 500]:
    pct = (nnz_vals < thresh).mean() * 100
    print(f'  X < {thresh:>5}: {pct:5.1f}%')

# Weighted vs unweighted contribution
log_X = np.log(nnz_vals)
fx = f_weight(nnz_vals)
print(f'\n평균 weighted contribution per pair:')
print(f'  Unweighted sum of log²: {(log_X**2).sum():.0f}')
print(f'  Weighted sum f·log²:    {(fx * log_X**2).sum():.0f}')
print(f'  Weighted reduction:     {(1 - (fx*log_X**2).sum()/(log_X**2).sum())*100:.1f}%')
```

### 실험 3 — α ablation 학습 비교

```python
import torch
import torch.nn as nn

class GloVe(nn.Module):
    def __init__(self, V, d=100):
        super().__init__()
        self.W      = nn.Embedding(V, d)
        self.W_t    = nn.Embedding(V, d)
        self.b      = nn.Embedding(V, 1)
        self.b_t    = nn.Embedding(V, 1)
    def forward(self, i, j):
        return ((self.W(i) * self.W_t(j)).sum(-1)
                + self.b(i).squeeze(-1) + self.b_t(j).squeeze(-1))

def f_weight_torch(x, x_max=100, alpha=0.75):
    return torch.where(x < x_max, (x / x_max) ** alpha, torch.ones_like(x))

# Triple list
nnz_idx = np.argwhere(X > 0)
nnz_vals = X[nnz_idx[:, 0], nnz_idx[:, 1]]

import random
nnz_list = list(zip(nnz_idx[:, 0], nnz_idx[:, 1], nnz_vals))

def train_glove(alpha, n_epochs=2):
    torch.manual_seed(0)
    model = GloVe(V_size, d=100)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.05)
    random.shuffle(nnz_list)
    batch_size = 1024
    for epoch in range(n_epochs):
        for b in range(0, min(50000, len(nnz_list)), batch_size):
            batch = nnz_list[b:b+batch_size]
            i_idx = torch.tensor([t[0] for t in batch])
            j_idx = torch.tensor([t[1] for t in batch])
            x_ij = torch.tensor([t[2] for t in batch], dtype=torch.float)
            pred = model(i_idx, j_idx)
            loss = (f_weight_torch(x_ij, alpha=alpha) * (pred - torch.log(x_ij)).pow(2)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return model

# Test similarity
test_pairs = [('cat', 'dog'), ('king', 'queen'), ('happy', 'sad')]

for alpha in [0.25, 0.5, 0.75, 1.0]:
    model = train_glove(alpha=alpha)
    W_emb = (model.W.weight + model.W_t.weight).detach()
    
    print(f'\nα = {alpha}:')
    for w1, w2 in test_pairs:
        if w1 in w2i and w2 in w2i:
            sim = (W_emb[w2i[w1]] @ W_emb[w2i[w2]] /
                   (W_emb[w2i[w1]].norm() * W_emb[w2i[w2]].norm() + 1e-10))
            print(f'  cos({w1}, {w2}) = {sim:.3f}')
# α = 0.75 가 보통 best 또는 close to best
```

### 실험 4 — Unweighted vs Weighted 의 학습 안정성

```python
def train_with_weight(use_weight, n_epochs=2):
    torch.manual_seed(0)
    model = GloVe(V_size, d=100)
    opt = torch.optim.Adagrad(model.parameters(), lr=0.05)
    losses_per_epoch = []
    for epoch in range(n_epochs):
        random.shuffle(nnz_list)
        ep_losses = []
        for b in range(0, min(20000, len(nnz_list)), 1024):
            batch = nnz_list[b:b+1024]
            i_idx = torch.tensor([t[0] for t in batch])
            j_idx = torch.tensor([t[1] for t in batch])
            x_ij = torch.tensor([t[2] for t in batch], dtype=torch.float)
            pred = model(i_idx, j_idx)
            sq_err = (pred - torch.log(x_ij)).pow(2)
            if use_weight:
                loss = (f_weight_torch(x_ij) * sq_err).mean()
            else:
                loss = sq_err.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            ep_losses.append(loss.item())
        losses_per_epoch.append(np.mean(ep_losses))
    return model, losses_per_epoch

_, losses_w = train_with_weight(use_weight=True)
_, losses_u = train_with_weight(use_weight=False)

print(f'Weighted losses: {losses_w}')
print(f'Unweighted losses: {losses_u}')
# Unweighted: variance 큼, 작은 X 의 pair 의 noise 가 전체 loss dominate
```

---

## 🔗 실전 활용

### 1. GloVe 의 default

Pennington 2014 의 official implementation 이 $\alpha = 3/4, x_{\max} = 100$ 사용. Stanford GloVe pretrained vectors 도 같은 hyperparameter.

### 2. Modern weighting variants

**Word2Vec subsampling** (Ch2-04 정의 4.3):
$$
p(\text{discard} \mid w) = 1 - \sqrt{t/p(w)}
$$
→ $\sqrt{}$ 는 0.5 power, GloVe 의 0.75 와 비슷한 motivation.

**RLHF reward weighting**: high-confidence preference data 에 더 큰 weight — sparse data 의 reliability 반영.

**CLIP 의 contrastive weighting**: hard negative 에 큰 weight (Robinson 2021) — weighting 의 contrastive learning 응용.

### 3. Inverse-frequency weighting (IDF 와 비교)

TF-IDF 의 IDF $\log(D / df)$: rare context 에 큰 weight.

GloVe $f(X) \propto X^{0.75}$: frequent pair 에 큰 weight.

→ **반대 방향**! 이는 두 task 의 차이:
- IDF: term 의 *"distinguishing power"*
- GloVe weighting: pair 의 *"signal reliability"*

### 4. Domain-specific weighting

medical / legal corpus 에서 specialized terms 의 frequency 분포가 다름 → $x_{\max}$ tuning 필요.

### 5. Multilingual GloVe

다른 언어의 corpus 크기·morphology 에 따라 weighting 재조정.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Power function $x^\alpha$ | 다른 family 가능 (exponential, logarithmic) — 그러나 power 가 robust |
| $\alpha, x_{\max}$ 가 hyperparameter | grid search 필요, corpus 별 tuning |
| $f(0) = 0$ — unseen 무시 | implicit Add-α 같은 regularization 필요 가능 |
| Same weight for all pairs | dependency-aware weighting (syntactic) 가능 |
| Stationary corpus | 시간·domain 변동 시 재계산 |
| Sparse matrix factorization | dense alternatives (Adagrad 의 sparse update 활용) |

---

## 📌 핵심 정리

$$\boxed{f(X_{ij}) = \begin{cases} (X_{ij} / x_{\max})^\alpha & X_{ij} < x_{\max} \\ 1 & X_{ij} \geq x_{\max} \end{cases}, \qquad \alpha = 3/4, \quad x_{\max} = 100}$$

| 조건 | Motivation | 효과 |
|------|-----------|------|
| $f(0) = 0$ | unseen pair 자동 제외 | $\log 0$ 처리 |
| Non-decreasing | frequent 우선 | reliable signal |
| Cap at $x_{\max}$ | super-frequent 의 dominance 방지 | mid-freq 강조 |
| $\alpha = 3/4$ | Mikolov 의 NS $P_n$ 과 같은 exponent | distributional learning 의 공통 heuristic |
| $x_{\max} = 100$ | corpus 의 mid-frequency cutoff | empirical sweet spot |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $f(0) = 0$ 이 정의 안 되면 ($f(0) > 0$) 무엇이 잘못되는가? $\log 0 = -\infty$ 의 처리는?

<details>
<summary>해설</summary>

**문제**: $X_{ij} = 0$ 인 unseen pair 에서:
$$
\text{loss term} = f(0) \cdot (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log 0)^2 = f(0) \cdot \infty^2
$$

$f(0) > 0$ 이면 → loss = $\infty$ → optimization 불가능.

**$f(0) = 0$ 의 해결**:
$$
0 \cdot \infty^2 = 0 \quad (\text{by convention or limit})
$$

→ unseen pair 가 loss 에 contribute 안 함 → 자동 제외.

**Implementation**:
- Sparse matrix 만 처리 (NNZ entries) → unseen pair 는 아예 iterate 안 함
- 결과적으로 $f(0)$ 의 정의 무관 — code 에서 $X = 0$ 은 skip

**왜 명시적으로 $f(0) = 0$ 을 design 조건으로?**:

1. **Mathematical clarity**: objective 의 well-defined-ness
2. **Continuous extension**: $x \to 0^+$ 의 $f(x) = (x/x_{\max})^\alpha \to 0$ 가 자연스러움
3. **Theoretical analysis**: limit/derivative 가 잘 정의됨

**Pennington 의 design**:
- $f$ 가 $[0, \infty)$ 에서 well-defined, continuous
- $f(0) = 0$, $f(x_{\max}) = 1$ 으로 자연스러운 *"saturation"* curve
- → mathematical aesthetic + practical 효율

**비교 — Naive 처리**:
- *"X = 0 인 곳 무시"* 의 implicit handling (code level)
- *"$f(0) = 0$ design"* 의 explicit handling (math level)
- 결과 동일하지만, 후자가 더 elegant

</details>

**문제 2** (심화): $\alpha = 3/4$ 가 Mikolov 의 negative sampling distribution $P_n \propto U^{0.75}$ 와 같은 exponent. 이 *"우연의 일치"* 인가, 아니면 distributional learning 의 fundamental constant 인가?

<details>
<summary>해설</summary>

**Empirical fact**: 두 paper 모두 grid search 로 $0.75$ 발견.
- Mikolov 2013: NS 의 $P_n$
- Pennington 2014: GloVe 의 $f$

**우연일까?** 가능성:

**(1) 우연 (different reasons)**:
- Mikolov: noise distribution 의 frequency dampening
- Pennington: weighting function 의 mid-frequency 강조
- 다른 motivation, 같은 empirical 답

**(2) 같은 underlying principle**:

두 경우 모두 *"frequency $f$ 를 $f^{0.75}$ 로 dampening"* —
- Mikolov: training pair 의 sampling 확률
- Pennington: training pair 의 weight

→ 두 case 의 **effect 는 비슷**: mid-frequency 강조, frequent 의 over-emphasis 방지.

**(3) Theoretical justification (post-hoc)**:

- Zipf's law: $p(\text{rank } r) \propto 1/r$, exponent ~ 1
- $0.75 = 3/4$ 가 Zipf exponent 의 *"fractional reduction"*
- 이는 effective rank distribution 을 더 uniform 으로 만드는 효과

**Heaps' law 와의 연결**:
- Vocabulary 성장: unique words ~ corpus_size$^{0.5 \sim 0.7}$
- $0.75$ 가 이 range 와 비슷

**Information theory 관점**:

- Mutual information $I(W; C) = \mathbb{E}[\mathrm{PMI}]$ 의 maximization
- Entropy-weighted vs frequency-weighted contribution
- $0.75$ 가 두 사이의 좋은 balance (?) — 정확한 derivation 부족

**Evidence for "fundamental constant"**:

- 다양한 corpus, language 에서 robust optimum
- 다른 algorithm (Mikolov, Pennington, Levy 의 PPMI weighting) 모두 0.75 근처
- → coincidence 보다는 **distributional learning 의 universal property**

**그러나**:
- Pure theoretical derivation 없음
- 다른 base 가 가능 (some papers use 0.5 or 0.85)
- *"sweet spot"* 의 정확한 mathematical derivation 은 open problem

**비유 — ML 의 universal hyperparameters**:
- $0.95$ for GAE λ in RL
- $\epsilon = 0.2$ for PPO
- $\beta_2 = 0.999$ for Adam
- $T = 0.7$ for nucleus sampling

→ 모두 grid search 의 결과, 그러나 **robust universal default**.

**결론**:
- $0.75$ 는 *"empirically grounded universal"* — 정확한 theory 없지만 robust
- Word2Vec 과 GloVe 의 일치는 **distributional learning 의 fundamental** 시사
- Modern ML 의 *"design pattern"* 으로 자리잡음

**Open research**: 이 exponent 의 정확한 mathematical foundation 은 여전히 활발한 연구 — distributional learning theory 의 미해결 문제.

</details>

**문제 3** (논문 비평): GloVe 의 weighting function 이 *"frequent pair 가 informative"* 가정. 그러나 IDF 의 lesson 은 *"rare term 이 distinguishing power"* — 두 가정이 모순되는가?

<details>
<summary>해설</summary>

**두 가정의 비교**:

**GloVe weighting**: $f(X) \propto X^{0.75}$ → **frequent pair 에 큰 weight**

**IDF (Ch2-02 정의 2.2)**: $idf(w) = \log(D/df(w))$ → **rare term 에 큰 weight**

**모순처럼 보이는 이유**:
- GloVe: pair-level weighting (co-occurrence frequency)
- IDF: term-level weighting (document frequency)

→ 다른 level 의 weighting, 다른 task.

**Reconciliation**:

**(1) Different objects**:

- IDF: *"term 의 distinguishing power"* — 어떤 term 이 document 를 잘 구분하는가
  - frequent term (the, of) → 모든 doc 에 → distinguishing 안 함
  - rare term → 특정 doc 만 → distinguishing 강함

- GloVe weighting: *"pair 의 signal reliability"* — 어떤 co-occurrence 가 reliable signal 인가
  - frequent pair → 자주 관찰 → reliable
  - rare pair → 한두 번만 → noise 가능

→ **둘 다 옳음**: 다른 angle 에서 같은 *"information content"* 를 측정.

**(2) Combined effect**:

GloVe 의 학습된 embedding 도 결과적으로 **rare term 이 distinguishing**:
- frequent pair (the, of) → cap, large weight 그러나 PMI 작음 → embedding 차이 작음
- rare-but-informative pair (cat, purr) → smaller weight 그러나 PMI 큼 → embedding 차이 큼

→ **PMI 의 통합 작용** — weighting 은 *"학습 신뢰성"*, PMI 는 *"의미 강도"*.

**(3) IDF as PMI variant**:

Ch2-02 문제 2: TF-IDF 가 PMI 의 한 형태:
$$
\text{PMI}(w, d) \approx \log c(w, d) + \log(D/df(w)) - \log \lvert d \rvert
$$

IDF = PMI 의 marginal correction term.

**Modern lesson**:

- **Weighting 은 학습 efficiency 를 개선**: 어떤 example 을 더 학습할지
- **Embedding 의 quality 는 PMI signal 에서**: 학습 후 representation 의 의미

→ 두 가정이 모순 아닌 보완:
- GloVe weighting: *"학습할 때 어디에 더 집중"*
- IDF / PMI: *"학습된 representation 의 distinguishing power"*

**현대 ML 의 일반 패턴**:

- **Curriculum learning**: easy → hard sample
- **Hard negative mining**: 어려운 example 에 더 weight
- **Importance sampling**: variance reduction 위한 weighting

→ 모두 *"학습 weighting"* 과 *"feature importance"* 의 분리. GloVe + IDF 의 reconciliation 도 같은 패턴.

**결론**:

- 두 가정은 **다른 task 에 다른 weighting** — 모순 아닌 complementary
- *"Frequent 가 informative"* (학습 신뢰성) + *"Rare 가 distinguishing"* (의미적 power) = full picture
- Modern self-supervised learning 의 weighting 도 비슷한 다층 구조

</details>

---

<div align="center">

[◀ 이전](./02-glove-derivation.md) | [📚 README](../README.md) | [다음 ▶](./04-vector-arithmetic.md)

</div>
