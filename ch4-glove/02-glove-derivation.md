# 02. GloVe Objective 의 한 줄 유도

## 🎯 핵심 질문

- **Pennington 2014 의 한 줄 유도** — ratio formulation $F(\boldsymbol{w}_i, \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k) = P_{ik}/P_{jk}$ 에서 시작해 어떻게 final objective $J = \sum_{i,j} f(X_{ij}) (\boldsymbol{w}_i^{\top}\tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2$ 까지 한 줄씩 도출되는가?
- **Homomorphism 요구** $F(a - b) = F(a)/F(b)$ 가 왜 $F(x) = \exp(x)$ 를 강제하는가?
- 왜 *"vector difference $\boldsymbol{w}_i - \boldsymbol{w}_j$"* 와 *"probe $\tilde{\boldsymbol{w}}_k$"* 의 dot product 형태로 함수 인자를 단순화하는가?
- Bias term $b_i, \tilde{b}_j$ 가 어떻게 marginal $\log X_i$ 를 흡수하는가?
- Weighted least squares $f(X_{ij}) (\cdot)^2$ 의 weighting 의 동기?

---

## 🔍 왜 한 줄 유도가 GloVe 의 핵심 contribution 인가

Word2Vec (Ch3-04) 의 NS objective 는 *"NCE 의 단순화"* 라는 motivation 만 있고, 왜 final form 이 그런지의 **first-principles derivation** 이 없습니다.

**Pennington et al. 2014** 의 차별점:
> *"Co-occurrence ratio 의 의미적 importance 에서 출발해, 4 가지 자연스러운 가정으로 final objective 를 한 줄씩 도출"*

이 유도는:
1. **자연스러운 starting point** (ratio formulation)
2. **각 step 의 수학적 정당화** (homomorphism, symmetry)
3. **Final form 이 closed-form** ($\boldsymbol{w}^{\top}\tilde{\boldsymbol{w}} = \log P$)
4. **Vector arithmetic 의 자동 정당화**

이 derivation 의 명료함이 GloVe 의 진정한 contribution — *"이론적 transparency"*.

이 문서는 Pennington 의 Section 3 의 **모든 step 을 한 줄씩** 풀어냅니다. 이후 Ch4-03 (weighting), Ch4-04 (vector arithmetic) 에서 implementation detail.

---

## 📐 수학적 선행 조건

- [01. GloVe 의 동기](./01-glove-motivation.md) — co-occurrence matrix, ratio formulation
- [Ch2-03 PMI](../ch2-distributional-semantics/03-pmi-ppmi.md) — PMI 정의
- **수학**: functional equation, homomorphism (group $\to$ multiplicative group)
- **선형대수**: linear function, dot product, vector difference
- (선택) **Probability**: marginal, conditional, joint distribution

---

## 📖 직관적 이해

### 한 줄 유도의 4 step

**Pennington 의 Section 3** 의 logical flow:

```
Step 1. Ratio 가 의미를 인코딩:
   F(w_i, w_j, w_tilde_k) = P_{ik} / P_{jk}    (motivation)

Step 2. Vector 의 linear structure 활용:
   F(w_i - w_j, w_tilde_k) = P_{ik} / P_{jk}    (vector difference 만)

Step 3. Vector ↔ scalar 변환 (dot product):
   F((w_i - w_j)^T · w_tilde_k) = P_{ik} / P_{jk}    (scalar 입력)

Step 4. Group homomorphism (additive → multiplicative):
   F(a) · F(b)^{-1} = F(a - b)
   → F(x) = exp(x)
   → (w_i - w_j)^T w_tilde_k = log P_{ik} - log P_{jk}
   → w_i^T w_tilde_k = log P_{ik}
   → w_i^T w_tilde_k = log X_{ik} - log X_i

Step 5. Bias 로 log X_i 흡수, symmetric:
   w_i^T w_tilde_k + b_i + b_tilde_k = log X_{ik}

Step 6. Weighted least squares:
   J = Σ f(X_{ij}) (w_i^T w_tilde_j + b_i + b_tilde_j - log X_{ij})^2
```

각 step 이 자연스러운 가정 → final closed-form objective.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Setup

word $i, j$ (target words), word $k$ (probe).
- $\boldsymbol{w}_i, \boldsymbol{w}_j \in \mathbb{R}^d$: target embedding
- $\tilde{\boldsymbol{w}}_k \in \mathbb{R}^d$: context (probe) embedding

co-occurrence matrix $X_{ij}$, marginal $X_i = \sum_k X_{ik}$, conditional $P_{ij} = X_{ij}/X_i$.

### 정의 2.2 — Step 1: Ratio Formulation

함수 $F: \mathbb{R}^d \times \mathbb{R}^d \times \mathbb{R}^d \to \mathbb{R}$ 가:
$$
F(\boldsymbol{w}_i, \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k) = \frac{P_{ik}}{P_{jk}}
$$

→ ratio 가 두 단어 의미 차이의 자연스러운 척도 (Ch4-01 의 ice/steam 예시).

### 정의 2.3 — Step 2: Vector Difference

vector space 의 **linear structure** 활용. $\boldsymbol{w}_i$ 와 $\boldsymbol{w}_j$ 가 individually 가 아닌 **차이** $\boldsymbol{w}_i - \boldsymbol{w}_j$ 만:
$$
F(\boldsymbol{w}_i - \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k) = \frac{P_{ik}}{P_{jk}}
$$

→ 함수 인자 수 감소.

### 정의 2.4 — Step 3: Dot Product Argument

$F$ 의 input (vector pair) 을 scalar 로 환원:
$$
F((\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k) = \frac{P_{ik}}{P_{jk}}
$$

→ $F: \mathbb{R} \to \mathbb{R}$ 의 단순한 함수.

### 정의 2.5 — Step 4: Homomorphism Requirement

좌변을 expand:
$$
F((\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k) = F(\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k - \boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_k)
$$

우변:
$$
\frac{P_{ik}}{P_{jk}} = \frac{F'(\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k)}{F'(\boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_k)}
$$

(여기서 $F'$ 는 새 함수 가정.)

**Homomorphism**:
$$
F(a - b) = \frac{F'(a)}{F'(b)} \quad \forall a, b
$$

만약 $F = F'$ (자연스러운 단순화):
$$
F(a - b) = \frac{F(a)}{F(b)}
$$

→ 이는 **additive group $(\mathbb{R}, +)$ → multiplicative group $(\mathbb{R}_{>0}, \times)$** 의 homomorphism.

**유일한 continuous solution**: $F(x) = \exp(x)$.

### 정의 2.6 — Step 5: $\boldsymbol{w}^{\top}\tilde{\boldsymbol{w}} = \log P$

$F = \exp$ 대입:
$$
\exp(\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k - \boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_k) = \frac{P_{ik}}{P_{jk}}
$$

이 식이 모든 $j$ 에 대해 성립하려면:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k = \log P_{ik} + \text{const}(k)
$$

const 는 $i$ 에 무관, $k$ 에 의존 (additive ambiguity).

### 정의 2.7 — Step 5b: Bias 로 const 흡수

$\log P_{ik} = \log X_{ik} - \log X_i$. → const 를 $-\log X_i$ 로 두면:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k = \log X_{ik} - \log X_i
$$

**Symmetry breaking**: $X_{ij} \neq X_i \cdot X_j$ — symmetric formulation 을 위해 bias term 도입:
$$
\boxed{\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k + b_i + \tilde{b}_k = \log X_{ik}}
$$

여기서:
- $b_i$: word $i$ 의 marginal log-frequency 흡수 ($b_i \approx -\log X_i$ 정도)
- $\tilde{b}_k$: context $k$ 의 marginal 흡수
- → symmetric in $i, k$ swap

### 정의 2.8 — Step 6: Weighted Least Squares

위 식을 모든 $(i, j)$ pair 에 대한 **regression** 로 만들기:
$$
J = \sum_{i, j} (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

문제:
1. $X_{ij} = 0$ 인 pair → $\log 0$ 발산
2. 모든 pair 의 weight 동일 — frequent (informative) 와 rare (noisy) 의 동등 처리

**해결**: weighting function $f(X_{ij})$ 추가 (Ch4-03 에서 자세히):
$$
\boxed{J = \sum_{i, j : X_{ij} > 0} f(X_{ij}) \left(\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij}\right)^2}
$$

- $f(0) = 0$: unseen pair 자동 제외
- $f$ non-decreasing: frequent 가 더 큰 weight
- $f$ bounded: very frequent (the-a) 의 cap

---

## 🔬 정리와 증명

### 정리 2.1 (Homomorphism 의 unique solution)

continuous $F: \mathbb{R} \to \mathbb{R}_{>0}$ 가 $F(a - b) = F(a)/F(b)$ 를 모든 $a, b$ 에 대해 만족 → $F(x) = \exp(\alpha x)$ for some $\alpha$.

**증명**:

$g(x) = \log F(x)$ 정의. then:
$$
g(a - b) = g(a) - g(b)
$$

이는 **Cauchy's functional equation** 의 변형. continuous solution 은 $g(x) = \alpha x$ for some constant $\alpha$.

→ $F(x) = \exp(\alpha x)$ $\square$.

GloVe 에서 $\alpha = 1$ (rescaling 으로 흡수 가능, 추가 freedom 없음).

### 정리 2.2 (Symmetric Form 의 정당화)

GloVe 의 final objective 는 $X$ 가 symmetric (즉 $X_{ij} = X_{ji}$) 일 때 word 와 context 의 swap $w \leftrightarrow \tilde{w}$ 에 invariant:
$$
J(W, \tilde{W}) = J(\tilde{W}, W)
$$

**증명**:
$$
J = \sum f(X_{ij}) (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

$i \leftrightarrow j$ swap, $w \leftrightarrow \tilde{w}$, $b \leftrightarrow \tilde{b}$ swap:
$$
\to \sum f(X_{ji}) (\tilde{\boldsymbol{w}}_i^{\top} \boldsymbol{w}_j + \tilde{b}_i + b_j - \log X_{ji})^2
$$

$X_{ij} = X_{ji}$ 가정, dot product 의 commutative:
$$
= \sum f(X_{ij}) (\boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_i + b_j + \tilde{b}_i - \log X_{ij})^2 = J(W, \tilde{W}) \square
$$

**의미**: 두 embedding 의 분리는 인공적 — 학습 후 합 또는 평균이 자연스러움.

### 정리 2.3 (GloVe 의 PMI 와의 관계)

GloVe 학습 후:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j \approx \log X_{ij}
$$

만약 $b_i = -\log X_i + c$, $\tilde{b}_j = -\log X_j + c'$, 그리고 $c + c' = \log \lvert D \rvert$ 면:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j \approx \log X_{ij} - \log X_i - \log X_j + \log \lvert D \rvert = \mathrm{PMI}(i, j)
$$

→ GloVe 는 (특정 bias 선택 하에서) **PMI matrix factorization**.

**증명**: 위 substitution 과 PMI 의 count form (Ch2-03 정의 3.4).

**의미**: Levy & Goldberg 2014 의 SGNS = shifted PMI 정리 (Ch3-05) 와 직접 연결. GloVe, Word2Vec 모두 본질적으로 PMI factorization.

### 정리 2.4 (Vector Arithmetic 의 정당화)

GloVe 학습 후, vector difference 의 dot product:
$$
(\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k = \log P_{ik} - \log P_{jk} = \log \frac{P_{ik}}{P_{jk}}
$$

(bias term 은 $i, j$ 차이에서 cancel out.)

→ analogy task 의 수학적 토대 (Ch4-04 자세히).

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — GloVe Objective 의 직접 구현 (Brown corpus)

```python
import torch
import torch.nn as nn
import numpy as np
from collections import Counter
import nltk
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(2000)]
w2i = {w: i for i, w in enumerate(V_words)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V_words)

# Build word-word co-occurrence with distance weighting
window = 5
X = np.zeros((V_size, V_size))
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for dt in range(1, window + 1):
        for sign in [-1, 1]:
            if 0 <= t + sign * dt < len(tokens):
                c = tokens[t + sign * dt]
                if c in w2i:
                    X[i, w2i[c]] += 1.0 / dt

print(f'X nonzero: {(X > 0).sum():,}, sparsity: {(X == 0).mean():.2%}')

# Convert to (i, j, X_{ij}) triplets
triplets = []
for i in range(V_size):
    for j in range(V_size):
        if X[i, j] > 0:
            triplets.append((i, j, X[i, j]))
print(f'Total triplets: {len(triplets):,}')
```

### 실험 2 — GloVe model 학습

```python
class GloVe(nn.Module):
    def __init__(self, V, d=100, x_max=100, alpha=0.75):
        super().__init__()
        self.W       = nn.Embedding(V, d)
        self.W_tilde = nn.Embedding(V, d)
        self.b       = nn.Embedding(V, 1)
        self.b_tilde = nn.Embedding(V, 1)
        self.x_max = x_max
        self.alpha = alpha
        # Init
        for emb in [self.W, self.W_tilde]:
            nn.init.uniform_(emb.weight, -0.5/d, 0.5/d)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b_tilde.weight)
    
    def f(self, x):
        """Weighting function (Ch4-03 자세히)."""
        return torch.where(x < self.x_max, (x / self.x_max) ** self.alpha, torch.ones_like(x))
    
    def forward(self, i, j, X_ij):
        w_i  = self.W(i)
        w_j  = self.W_tilde(j)
        b_i  = self.b(i).squeeze(-1)
        b_j  = self.b_tilde(j).squeeze(-1)
        pred = (w_i * w_j).sum(-1) + b_i + b_j
        target = torch.log(X_ij)
        weight = self.f(X_ij)
        loss = weight * (pred - target) ** 2
        return loss.mean()

torch.manual_seed(0)
model = GloVe(V_size, d=100)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

# Training
import random
random.shuffle(triplets)
batch_size = 1024
for epoch in range(20):
    losses = []
    for b in range(0, len(triplets), batch_size):
        batch = triplets[b:b+batch_size]
        i = torch.tensor([t[0] for t in batch])
        j = torch.tensor([t[1] for t in batch])
        x = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        loss = model(i, j, x)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    if epoch % 5 == 0:
        print(f'Epoch {epoch:2d}: loss = {np.mean(losses):.4f}')
```

### 실험 3 — 학습된 embedding 의 nearest neighbors

```python
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

# Final embedding: W + W_tilde (Pennington 의 권장)
W_final = (model.W.weight.data + model.W_tilde.weight.data).numpy() / 2

def nearest(word, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(i2w[j], cos_sim(W_final[i], W_final[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

for w in ['cat', 'man', 'happy', 'computer', 'big']:
    if w in w2i:
        print(f"\n'{w}' nearest:")
        for n, s in nearest(w, 5):
            print(f'  {n:<15} ({s:.4f})')
```

### 실험 4 — Symmetric form 의 검증

```python
# 학습 후 W 와 W_tilde 가 비슷한지 확인 (정리 2.2)
W_d  = model.W.weight.data
W_t  = model.W_tilde.weight.data

cos_sims = []
for i in range(V_size):
    cos_sims.append(cos_sim(W_d[i], W_t[i]))
print(f'Mean cos(w_i, w_tilde_i) = {np.mean(cos_sims):.4f}')
print(f'Should be close to 1 if symmetric formulation 가깝다')
# 보통 ~0.7-0.8 — partially symmetric, but not identical due to optimization
```

---

## 🔗 실전 활용

### 1. GloVe 의 implementation

Stanford GloVe (C 구현):
- https://github.com/stanfordnlp/GloVe
- `cooccur` (matrix building) + `glove` (training)
- 빠른 학습, scalable

PyTorch / TensorFlow implementations:
- `pytorch-glove`, `tensorflow-glove`
- Educational, 그러나 production 은 Stanford 권장

### 2. Levy 2015 의 fair comparison

같은 hyperparameter (window, smoothing, eigenvalue weighting) 하에서:
- GloVe ≈ Word2Vec ≈ PPMI+SVD
- 알고리즘 차이 < hyperparameter 차이

### 3. Pretrained GloVe 의 사용

```python
# gensim 으로 GloVe 로딩
from gensim.scripts.glove2word2vec import glove2word2vec
glove2word2vec('glove.6B.300d.txt', 'glove.6B.300d.w2v.txt')
from gensim.models import KeyedVectors
glove = KeyedVectors.load_word2vec_format('glove.6B.300d.w2v.txt')
glove.most_similar('cat')
```

### 4. Modern era 의 위치

- BERT/GPT 에 의해 production 에서 거의 대체
- 그러나 작은 corpus, embedding analysis, baseline 에서 여전히 유용

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Continuous $F$ 의 solution | discrete or non-smooth function 가능성 무시 |
| Single $F$ for all (i, j, k) | task-specific F 가능성 |
| Symmetric $X$ | asymmetric 변형 가능 |
| $\log X_{ij}$ 의 valid 함 | $X_{ij} = 0$ 처리는 weighting 으로 |
| Bias term 의 충분성 | higher-order interaction 모델링 X |
| Static embedding | polysemy — contextual (BERT) |

---

## 📌 핵심 정리

**Pennington 2014 의 한 줄 유도**:
$$
\frac{P_{ik}}{P_{jk}} \xrightarrow{\text{Step 1-3}} F((\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k) \xrightarrow{\text{Step 4 (homomorphism)}} \exp((\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k)
$$
$$
\xrightarrow{\text{Step 5}} \boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k = \log X_{ik} - \log X_i \xrightarrow{\text{Step 5b (bias)}} \boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k + b_i + \tilde{b}_k = \log X_{ik}
$$
$$
\xrightarrow{\text{Step 6 (weighting)}} J = \sum_{i,j} f(X_{ij}) (\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j - \log X_{ij})^2
$$

| Step | 가정 | 결과 |
|------|------|------|
| 1 | Ratio 가 의미 인코딩 | $F(\boldsymbol{w}_i, \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k) = P_{ik}/P_{jk}$ |
| 2 | Vector 의 linear structure | $F(\boldsymbol{w}_i - \boldsymbol{w}_j, \tilde{\boldsymbol{w}}_k)$ |
| 3 | Dot product | $F((\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k)$ |
| 4 | Group homomorphism | $F = \exp$ |
| 5 | Bias 로 marginal 흡수 | $\boldsymbol{w}^{\top}\tilde{\boldsymbol{w}} + b + \tilde{b} = \log X$ |
| 6 | Weighted regression | Final $J$ |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 정리 2.1 의 *"$F = \exp$ 가 unique"* 증명에서 $g = \log F$ 가 Cauchy 의 functional equation $g(a - b) = g(a) - g(b)$ 를 만족하면 왜 $g(x) = \alpha x$ 인가?

<details>
<summary>해설</summary>

**Cauchy's functional equation**: $g(a + b) = g(a) + g(b)$ 의 continuous solution 은 $g(x) = c x$ for some $c$.

**증명** (sketch):
1. $g(0) = 0$ (set $a = b = 0$)
2. $g(2x) = 2 g(x)$ — induction → $g(nx) = n g(x)$ for integer $n$
3. $g(x/n) = g(x)/n$ (set $y = x/n$, $g(x) = g(ny) = n g(y)$)
4. $g(\frac{m}{n} x) = \frac{m}{n} g(x)$ — rational scaling
5. **Continuity** + density of rationals → $g(rx) = r g(x)$ for all real $r$
6. $g(x) = g(x \cdot 1) = x \cdot g(1) = c x$, $c = g(1)$

**GloVe 에서**:
- $g(a - b) = g(a) - g(b)$ → $g(a + b) = g(a) + g(b)$ (set $b' = -b$)
- → $g$ linear → $F = \exp(g) = \exp(c x)$
- Rescaling 으로 $c = 1$, → $F(x) = \exp(x)$

**의미**: continuous + 자연스러운 functional 가정 → $\exp$ 가 유일.

**Counterexample (without continuity)**:
- Hamel basis 활용한 *"pathological"* additive function 존재
- Continuity 또는 measurability 같은 약한 가정으로 충분히 unique

**GloVe 에 미치는 영향**:
- $F = \exp$ 의 unique 함이 *"왜 log linear"* 의 정당화
- 다른 함수족 (e.g., $F = \text{softplus}$) 가능하지만 functional equation 위반
- → log linearity 가 자연스러운 (forced 가 아닌) 선택

</details>

**문제 2** (심화): GloVe objective 의 **bias term** $b_i, \tilde{b}_j$ 가 marginal $\log X_i, \log X_j$ 를 흡수하면, GloVe = PMI factorization 임을 명시화하라. Word2Vec (Levy 2014, Ch3-05) 의 SGNS = shifted PMI factorization 과 비교.

<details>
<summary>해설</summary>

**GloVe 의 final equation** (정의 2.7):
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j + b_i + \tilde{b}_j = \log X_{ij}
$$

**Bias 의 학습**:

학습 후 $b_i$ 는 *"word $i$ 의 marginal frequency 의 log"* 와 비슷:
$$
b_i \approx -\log X_i + \text{const}_1
$$
$$
\tilde{b}_j \approx -\log X_j + \text{const}_2
$$

(Empirical observation, GloVe paper Section 5.)

**대입**:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j = \log X_{ij} - b_i - \tilde{b}_j \approx \log X_{ij} + \log X_i + \log X_j + \text{const}
$$

PMI 정의 (Ch2-03, count form):
$$
\mathrm{PMI}(i, j) = \log \frac{X_{ij} \cdot \lvert D \rvert}{X_i \cdot X_j} = \log X_{ij} - \log X_i - \log X_j + \log \lvert D \rvert
$$

→ rearrange:
$$
\log X_{ij} = \mathrm{PMI}(i, j) + \log X_i + \log X_j - \log \lvert D \rvert
$$

substitute:
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j = \mathrm{PMI}(i, j) + \log X_i + \log X_j - \log \lvert D \rvert - b_i - \tilde{b}_j
$$

만약 $b_i = -\log X_i + c$, $\tilde{b}_j = -\log X_j + c'$ 면 ($c + c' = -\log \lvert D \rvert$ 가 const):
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_j \approx \mathrm{PMI}(i, j) + \log X_i + \log X_j - \log \lvert D \rvert + \log X_i + \log X_j + \text{const}
$$

(symmetry 깨짐 — bias 의 정확한 학습이 필요).

**더 정확한 statement**:
- GloVe 의 학습된 bias 가 정확히 $-\log X_i$ 가 아닌 그 근처
- → $\boldsymbol{w}^{\top} \tilde{\boldsymbol{w}}$ 가 정확히 PMI 가 아닌 *"PMI-like"* statistics
- Levy 2015 의 systematic comparison: GloVe 의 representation 이 PPMI-SVD 와 거의 등가

**Word2Vec (SGNS) 와의 비교**:

| | GloVe | SGNS (Levy 2014) |
|--|-------|------------------|
| Target | $\log X_{ij}$ + bias terms | $\mathrm{PMI}(w, c) - \log k$ |
| Form | weighted least squares | logistic regression |
| Implicit factorization | PMI-like (with bias) | shifted PMI ($-\log k$) |
| Optimization | matrix entries SGD | NS pairs SGD |
| Symmetry | explicit (정리 2.2) | asymmetric (input/output) |

**통합 관점**:
- 둘 다 PMI-like matrix factorization
- GloVe 가 explicit (bias 가 marginal 흡수), SGNS 가 implicit ($-\log k$ shift)
- Empirically 비슷한 성능 — algorithm choice 가 minor

**의미**:
- *"distributional embedding"* 의 통합 framework
- 다양한 알고리즘이 같은 information (PMI) 의 다른 추출
- 알고리즘 novelty vs hyperparameter (Levy 2015) 의 lesson

</details>

**문제 3** (논문 비평): Pennington 2014 의 *"한 줄 유도"* 가 **post-hoc rationalization** (이미 알려진 form 을 정당화하는 거꾸로 derivation) 인지, **first-principles derivation** (가정에서 자연스럽게 도출) 인지? 어떤 step 에 *"choice"* 가 있는가?

<details>
<summary>해설</summary>

**유도의 단계별 *"freedom"***:

**Step 1** (Ratio formulation):
- *"왜 ratio 인가?"* — Ch4-01 의 ice/steam 예시는 **post-hoc justification**
- Ratio 가 informative 한 것은 사실이지만, 다른 statistics (PMI, conditional, mutual info) 도 가능

**Step 2** (Vector difference):
- *"왜 $\boldsymbol{w}_i - \boldsymbol{w}_j$ 만?"* — vector arithmetic 의 결과를 미리 알고 있음
- $\boldsymbol{w}_i + \boldsymbol{w}_j$, $\boldsymbol{w}_i \odot \boldsymbol{w}_j$ 등 다른 operation 도 vector space 의 자연스러운 element

**Step 3** (Dot product):
- *"왜 $(\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k$?"* — Word2Vec 의 dot product 와 일치
- Bilinear, multilinear, kernel 등 다른 form 가능

**Step 4** (Homomorphism):
- *"왜 $F(a - b) = F(a)/F(b)$?"* — 가장 strong assumption
- 이 가정이 $\exp$ 강제, 그러나 가정 자체가 derivation 결과를 미리 알고 선택

**Step 5** (Bias):
- $\log X_i$ 의 흡수는 자연스러운 — symmetry restoration
- 그러나 또 다른 choice (e.g., $\log X_i$ 자체를 fixed offset 으로)

**Step 6** (Weighted least squares):
- weighting function $f$ 의 선택은 hand-crafted (Ch4-03)
- $L^2$ loss 도 다른 (KL, $L^1$) 가능

**판단**:

**Post-hoc rationalization**:
- 각 step 의 *"choice"* 가 결과를 미리 알고 선택
- final form 이 Word2Vec 의 implicit MF 와 같음 — 이미 알려진 것의 다른 motivation

**First-principles derivation**:
- 각 가정이 자연스러움 (post-hoc 이지만 합리적)
- Final form 의 mathematical clarity (closed-form, vector arithmetic)
- Levy 2014 의 SGNS = PMI factorization 보다 transparent

**비교**:

**Word2Vec (Mikolov 2013)**:
- Negative sampling 이 *"engineering trick"* 으로 motivation
- 후에 Levy 2014 가 implicit MF 임을 발견 — derivation 후행

**GloVe (Pennington 2014)**:
- 처음부터 ratio formulation 으로 motivation
- Mathematical derivation 이 algorithm 의 일부
- Post-hoc 이지만 transparent

**진정한 contribution**:

- *"Same destination, different path"* — 같은 PMI factorization 에 도달
- GloVe 의 **transparent derivation** 이 후속 연구에 영향:
  - Vector arithmetic 의 mathematical understanding
  - Distributional embedding 의 통합 framework
  - Post-2014 의 word embedding paper 가 GloVe 의 derivation style 참조

**Modern lesson**:

- *"Algorithm + clear derivation"* 이 *"algorithm only"* 보다 long-term impact
- Mathematical motivation 이 community 의 understanding 에 결정적
- Engineering 과 theory 의 협력 (Mikolov 의 engineering + Pennington 의 theory)

**Honest assessment**:

GloVe 의 derivation 은 **partial first-principles**:
- 자연스러운 가정 (homomorphism, vector arithmetic)
- 그러나 결과를 미리 알고 선택
- Mathematical rigor 와 motivational story 의 균형

**결론**:
- Pure first-principles 은 ML 에서 거의 불가능 (no free lunch)
- GloVe 의 derivation 은 *"good post-hoc story"* 의 모범
- 이론적 transparency 가 algorithmic novelty 만큼 중요

</details>

---

<div align="center">

[◀ 이전](./01-glove-motivation.md) | [📚 README](../README.md) | [다음 ▶](./03-weighting-function.md)

</div>
