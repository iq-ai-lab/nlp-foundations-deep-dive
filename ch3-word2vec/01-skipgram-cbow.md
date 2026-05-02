# 01. Skip-gram 과 CBOW 모델 (Mikolov 2013)

## 🎯 핵심 질문

- Word2Vec 의 두 architecture — **Skip-gram** (center → context) 와 **CBOW** (context → center) — 의 차이는 무엇이고 어떤 task 에 어느 것이 우수한가?
- 둘 다 *"shallow NN + softmax"* 인데도 deep NN 보다 효율적인 이유는?
- Input embedding $v$ 와 output embedding $v'$ 의 분리 — 왜 비대칭 표현이 필요한가?
- Skip-gram 이 **rare word** 에 강하고 CBOW 가 **frequent word** 에 강한 이유 — gradient 분포의 분석?
- Word2Vec 이 단순한 architecture 임에도 NLP 의 turning point 가 된 이유 — Mikolov 2013 의 *"Efficient Estimation"* 의 의미?

---

## 🔍 왜 Word2Vec 이 NLP 의 Turning Point 인가

2013 년 이전 distributional embedding 의 한계:
- **LSA / PPMI + SVD** (Ch2): 큰 corpus 에서 SVD 가 너무 비쌈, scalable X
- **Bengio 2003 Neural LM**: scalable 하지만 hidden layer 가 무거움
- **Collobert SENNA** (Ch2-05): pre-training 에 며칠 걸림

**Mikolov 2013** *"Efficient Estimation of Word Representations in Vector Space"*:
- 매우 단순한 architecture (no hidden layer, just lookup + softmax)
- Negative sampling / Hierarchical softmax 로 학습 효율
- **Google News 1B+ tokens 에서 단 하루 만에 학습**
- 학습된 embedding 의 *"vector arithmetic"* (king - man + woman ≈ queen) 이 큰 화제

이후 NLP 가 *"distributed representation"* 패러다임으로 본격 전환. BERT/GPT 의 직접적 선조.

이 문서는 Skip-gram 과 CBOW 의 architecture, 두 model 의 trade-off, 그리고 Word2Vec 의 효율성 비밀을 다룹니다. 이후 문서 (Ch3-02 ~ Ch3-05) 는 objective, hierarchical softmax, negative sampling, implicit MF 로 자세히 들어갑니다.

---

## 📐 수학적 선행 조건

- [Ch2: Distributional Semantics 전체](../ch2-distributional-semantics/01-distributional-hypothesis.md) — distributional hypothesis, PMI
- **ML Fundamentals**: softmax, MLE, NN basics (forward, backward, embedding lookup)
- (선택) **Information Theory** — cross-entropy, KL divergence

---

## 📖 직관적 이해

### 두 architecture 의 차이

**Skip-gram**: center word → context words 예측

```
input:  cat
target: the, sat (양옆 단어들)

p(the | cat), p(sat | cat) 학습
```

**CBOW (Continuous Bag-of-Words)**: context words → center word 예측

```
input:  the, ___, sat (양옆)
target: cat (가운데)

p(cat | the, sat) 학습
```

### Shallow NN 의 idea

Bengio 2003 의 NPLM: word embedding lookup → hidden layer (tanh) → softmax. **Hidden layer 가 비쌈** (matrix multiplication).

**Word2Vec 의 단순화**:
- Hidden layer 제거
- Embedding lookup → projection (sum or average) → softmax
- Hidden activation 없음 — input embedding 자체가 representation

→ training 속도 ~10x, embedding quality 비슷 (또는 우위).

### 그림: Skip-gram vs CBOW

```
Skip-gram:                    CBOW:
                              
input: cat (center)           input: the, ___, sat (avg)
       │                              │  │  │
       ▼                              └──┴──┘
   embedding                          ┌────┐
   v_cat                              │avg │
       │                              └────┘
   ┌───┴───┬────┐                         │
   ▼   ▼   ▼   ▼                          ▼
softmax over V                        softmax over V
       │                                  │
predict: the, sat              predict: cat (center)


Skip-gram: 1 input → multiple targets
CBOW:      multiple inputs → 1 target

Computational cost (per token):
  Skip-gram: O(window) softmax computations
  CBOW: O(1) softmax computation (faster)

Quality:
  Skip-gram: better for rare words (each pair = independent training signal)
  CBOW: better for frequent words (averaging smooths noise)
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Skip-gram Architecture

corpus $w_{1:T}$, vocabulary $V$, embedding dim $d$.

**두 embedding matrix**:
- Input: $W_{\text{in}} \in \mathbb{R}^{V \times d}$ — center word 의 representation
- Output: $W_{\text{out}} \in \mathbb{R}^{V \times d}$ — context word 의 representation

위치 $t$ 의 center word $w_t$, window size $m$.

**Forward**:
$$
\boldsymbol{v}_{w_t} = W_{\text{in}}[w_t, :] \quad \text{(input embedding)}
$$
$$
p(w_O \mid w_t) = \frac{\exp(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_t})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_t})}
$$

(여기서 $\boldsymbol{v}'_{w_O} = W_{\text{out}}[w_O, :]$.)

**Objective**: 모든 (center, context) pair 의 likelihood 최대화 (Ch3-02 에서 자세히).

### 정의 1.2 — CBOW Architecture

같은 두 embedding matrix.

**Forward**:
$$
\boldsymbol{v}_{\text{ctx}} = \frac{1}{2m} \sum_{j = -m, j \neq 0}^{m} W_{\text{in}}[w_{t+j}, :] \quad \text{(context의 평균)}
$$
$$
p(w_t \mid \text{ctx}) = \frac{\exp(\boldsymbol{v}'^{\top}_{w_t} \boldsymbol{v}_{\text{ctx}})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{\text{ctx}})}
$$

(input embedding 평균을 query, output embedding 으로 prediction.)

### 정의 1.3 — Word Embedding 의 Final Form

학습 후 보통 **input embedding $W_{\text{in}}$** 만 사용:
$$
\text{embed}(w) = W_{\text{in}}[w, :] \in \mathbb{R}^d
$$

또는 $W_{\text{in}} + W_{\text{out}}$ 의 합 / concatenation 도 사용 (e.g., GloVe 의 정의 4.6 형태).

### 정의 1.4 — Window Size 와 Pair 수

corpus 길이 $T$, window $m$ → Skip-gram pair 수 $\approx 2 m T$ (각 center 마다 양옆 2m).

CBOW: 각 center 당 1 prediction → $T$ predictions, 그러나 input 이 $2m$ 단어 평균.

### 정의 1.5 — Dynamic Window (Word2Vec implementation)

매 token 마다 window size 무작위:
$$
m_t \sim \text{Uniform}\{1, 2, \ldots, m_{\max}\}
$$

→ 가까운 단어가 더 자주 sample (Ch2-04 정리 4.1). Mikolov 2013 의 default.

---

## 🔬 정리와 증명

### 정리 1.1 (Skip-gram 의 Pair-wise Decomposition)

Skip-gram 의 sentence-level objective:
$$
J_{\text{SG}} = -\frac{1}{T} \sum_{t=1}^T \sum_{-m \leq j \leq m, j \neq 0} \log p(w_{t+j} \mid w_t)
$$

은 **independent (center, context) pair** 의 log-likelihood 의 합. 

**증명**: 정의 1.1 의 conditional 이 각 pair 별로 정의되며, joint $\prod p$ 의 log → sum $\square$.

**의미**: 각 pair 가 independent training signal — rare word 도 own context 로 update 됨.

### 정리 1.2 (CBOW 의 Single-Target Update)

CBOW 의 sentence-level objective:
$$
J_{\text{CBOW}} = -\frac{1}{T} \sum_{t=1}^T \log p(w_t \mid w_{t-m:t+m, j \neq 0})
$$

각 token 당 1 prediction (target = center word). 

**Gradient 의 averaging 효과**:
$$
\frac{\partial J_{\text{CBOW}}}{\partial W_{\text{in}}[w_{t+j}, :]} \propto \frac{1}{2m} (\text{error of single target})
$$

→ 각 input word 가 받는 gradient 가 $1/(2m)$ scaled — frequent word 에 안정적, rare word 는 약함.

### 정리 1.3 (Skip-gram vs CBOW 의 Trade-off)

같은 corpus, hyperparameter, embedding dim 하에서:

| 측면 | Skip-gram | CBOW |
|------|-----------|------|
| Per-token computation | $O(2m \cdot \lvert V \rvert)$ | $O(\lvert V \rvert)$ |
| Update count per token | $2m$ | $1$ |
| Rare word quality | 높음 (per-pair update) | 낮음 (averaging dilution) |
| Frequent word quality | 비슷 | 약간 우수 (averaging stabilizes) |
| Total training time | 느림 | 빠름 |

**Empirical** (Mikolov 2013): Skip-gram 이 word similarity 와 analogy 에서 CBOW 보다 우수. CBOW 는 syntactic task 에서 약간 우수.

### 정리 1.4 (Embedding 의 Distributional Property)

학습된 Skip-gram embedding:
$$
\cos(W_{\text{in}}[w_1, :], W_{\text{in}}[w_2, :]) \text{ 가 } w_1, w_2 \text{ 의 distributional similarity reflect}
$$

**증명 sketch**: Ch3-05 의 Levy & Goldberg 2014 정리 — SGNS 의 optimal $W_{\text{in}} \cdot W_{\text{out}}^{\top}$ 가 PMI matrix. PMI 는 distributional similarity 의 표준 신호 (Ch2-03).

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Skip-gram 과 CBOW 의 forward pass

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SkipGram(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.W_in  = nn.Embedding(V, d)
        self.W_out = nn.Embedding(V, d)
    
    def forward(self, center):
        """Predict softmax over V for each center."""
        v_in = self.W_in(center)                       # [B, d]
        # Full softmax: O(V) — 작은 V 에서만 가능
        logits = v_in @ self.W_out.weight.T            # [B, V]
        return F.log_softmax(logits, dim=-1)

class CBOW(nn.Module):
    def __init__(self, V, d):
        super().__init__()
        self.W_in  = nn.Embedding(V, d)
        self.W_out = nn.Embedding(V, d)
    
    def forward(self, context):
        """context: [B, 2m]"""
        v_ctx = self.W_in(context).mean(dim=1)         # [B, d]
        logits = v_ctx @ self.W_out.weight.T           # [B, V]
        return F.log_softmax(logits, dim=-1)

# Test
V, d = 100, 50
sg, cb = SkipGram(V, d), CBOW(V, d)
center = torch.tensor([5, 10, 20])
context = torch.tensor([[1, 2, 4, 6], [9, 11, 12, 13], [18, 19, 21, 22]])

print(f'Skip-gram output: {sg(center).shape}')        # [3, V]
print(f'CBOW output:      {cb(context).shape}')       # [3, V]
```

### 실험 2 — Brown corpus 에서 Skip-gram 학습 (작은 vocab)

```python
import nltk, numpy as np
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V = [w for w, _ in unigram_cnt.most_common(2000)]   # small vocab for full softmax
w2i = {w: i for i, w in enumerate(V)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V)
print(f'Vocab: {V_size}, tokens: {len(tokens):,}')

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
print(f'Skip-gram pairs: {len(pairs):,}')

# Training (full softmax — 작은 vocab 에서만)
torch.manual_seed(0)
model = SkipGram(V_size, d=100)
opt = torch.optim.Adam(model.parameters(), lr=0.01)

import random
random.shuffle(pairs)
batch_size = 256
for epoch in range(3):
    total_loss = 0
    for b in range(0, min(50000, len(pairs)), batch_size):
        batch = pairs[b:b+batch_size]
        centers = torch.tensor([p[0] for p in batch])
        contexts = torch.tensor([p[1] for p in batch])
        log_probs = model(centers)
        loss = F.nll_loss(log_probs, contexts)
        opt.zero_grad(); loss.backward(); opt.step()
        total_loss += loss.item() * len(batch)
    print(f'Epoch {epoch}: loss = {total_loss / 50000:.4f}')
```

### 실험 3 — 학습된 embedding 의 nearest neighbors

```python
def cos_sim(v1, v2):
    return (v1 @ v2 / (v1.norm() * v2.norm() + 1e-10)).item()

W = model.W_in.weight.data

def nearest(word, top=5):
    if word not in w2i: return []
    i = w2i[word]
    sims = [(i2w[j], cos_sim(W[i], W[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

for w in ['cat', 'man', 'happy', 'fast']:
    if w in w2i:
        print(f"\n'{w}' nearest:")
        for n, s in nearest(w, 5):
            print(f'  {n:<15} ({s:.4f})')
# Skip-gram 학습 후 distributional cluster 형성
```

### 실험 4 — Skip-gram vs CBOW 의 학습 속도 비교

```python
import time

def train_model(model_class, pairs_or_ctx, n_iter=5000):
    model = model_class(V_size, d=100)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    start = time.time()
    losses = []
    for it in range(n_iter):
        # SG: pair, CBOW: context tuple
        # (구현 단순화 생략)
        pass
    return time.time() - start

# Skip-gram: 매 step 1 pair 만 — fast iteration
# CBOW: 매 step 2m input → 평균 → 1 prediction — single softmax
# Mikolov 2013: CBOW 가 ~3x 빠름 학습 (대신 quality 약간 낮음)
```

---

## 🔗 실전 활용

### 1. Pretrained Embedding 으로의 활용

학습된 $W_{\text{in}}$ 을 downstream task (NER, sentiment, QA) 의 입력 layer 로:
- 작은 task data 에선 frozen
- 큰 task data 에선 fine-tune

GoogleNews-vectors-negative300.bin (Mikolov 2013) 이 표준 — Wikipedia + news 1B+ tokens 학습.

### 2. Gensim 사용

```python
from gensim.models import Word2Vec
model = Word2Vec(sentences, vector_size=300, window=5, min_count=5,
                 sg=1, negative=5, workers=4)         # sg=1: Skip-gram, sg=0: CBOW
model.wv.most_similar('cat')
model.wv.most_similar(positive=['king', 'woman'], negative=['man'])  # vector arithmetic
```

### 3. Sentence Embedding 의 baseline

document/sentence 의 단어 embedding 평균 → sentence vector → sentence-level task 의 strong baseline.

### 4. Code embedding (code2vec)

코드의 token (variable, function name, AST node) 을 단어처럼 → Word2Vec 으로 embedding.

### 5. Recommendation (item2vec)

user 의 click sequence → item 의 *"context"* → Word2Vec 같은 학습 → item embedding for collaborative filtering.

### 6. Modern: Pretrained LM 으로의 진화

Word2Vec → FastText (Ch6) → ELMo → BERT 의 직선적 진화. 모두 distributional embedding 의 정점.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Window-based context | 장거리 의존성 X — RNN/Transformer |
| Static embedding | polysemy — contextual (BERT) |
| Word-level vocabulary | OOV → `<UNK>`, FastText 의 subword (Ch6) |
| Symmetric (input ↔ output 비슷) | dependency-based context (Levy 2014) |
| Bag-of-context (순서 무시) | syntactic 정보 손실 |
| Local stochastic optimization | global optimum 보장 X — 그러나 empirical 우수 |
| Hyperparameter (window, dim, iter) | grid search 필요 |
| English/general corpus | domain-specific embedding 도 학습 가능 |

---

## 📌 핵심 정리

| 측면 | Skip-gram | CBOW |
|------|-----------|------|
| Direction | center → context | context → center |
| Per-token compute | $O(2m)$ predictions | $O(1)$ prediction |
| Speed | 느림 | 빠름 (~3x) |
| Rare word | 우수 (per-pair update) | 약함 (averaging) |
| Frequent word | 비슷 | 약간 우수 |
| Empirical | 표준 (보통 더 우수) | 빠른 prototyping |
| Mikolov default | Skip-gram + Negative Sampling | CBOW + Hierarchical Softmax |

**핵심 architecture**:
$$
p(w_O \mid w_I) = \frac{\exp(\boldsymbol{v}'^{\top}_{w_O} \boldsymbol{v}_{w_I})}{\sum_{w \in V} \exp(\boldsymbol{v}'^{\top}_w \boldsymbol{v}_{w_I})}
$$

**Bottleneck**: $O(\lvert V \rvert)$ softmax — Ch3-03 (Hierarchical) 또는 Ch3-04 (Negative Sampling) 으로 우회.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Skip-gram 의 두 embedding $W_{\text{in}}$ 과 $W_{\text{out}}$ 이 같은 single matrix $W$ 로 통합되면 (즉 $\boldsymbol{v}_w = \boldsymbol{v}'_w$) 학습이 어떻게 변하는가? 이 단순화의 trade-off 는?

<details>
<summary>해설</summary>

**Symmetric variant** ($W_{\text{in}} = W_{\text{out}} = W$):
$$
p(w_O \mid w_I) = \frac{\exp(\boldsymbol{v}_{w_O}^{\top} \boldsymbol{v}_{w_I})}{\sum_w \exp(\boldsymbol{v}_w^{\top} \boldsymbol{v}_{w_I})}
$$

**장점**:
- 메모리 절반 ($V \cdot d$ 대신 $2 V \cdot d$)
- 학습할 파라미터 절반
- "한 단어 = 한 vector" 의 직관

**단점**:
- **자기 자신과의 dot product** $\boldsymbol{v}_w^{\top} \boldsymbol{v}_w = \lVert \boldsymbol{v}_w \rVert^2$ 가 항상 큰 값 → frequent word 가 self-prediction 우세
- *"word as center"* 와 *"word as context"* 의 비대칭성 무시 → 학습 신호 약화
- Mikolov 2013 의 ablation: split embedding 이 quality 우위

**Empirical evidence**:
- 동일 hyperparameter, embedding dim 에서 split version 이 word similarity 5–10% 우위
- GloVe (Ch4) 도 split (단어 vector $w$ + context vector $\tilde{w}$) 사용

**예외**:
- Some implementations (e.g., gensim 의 default) 가 final embedding 으로 $W_{\text{in}} + W_{\text{out}}$ 또는 average 사용 — split 학습하지만 사용 시 통합

**이론적 통찰**:
- Skip-gram 의 dual representation 이 PMI matrix factorization (Ch3-05) 과 정확히 대응:
  - $W_{\text{in}}$: word matrix
  - $W_{\text{out}}^{\top}$: context matrix
  - $W_{\text{in}} W_{\text{out}}^{\top} \approx \mathrm{PMI}$ (shifted)
- Single matrix 로 합치면 *"$\mathrm{PMI}$ 가 symmetric 하다"* 가정 — 일반적으로 부정확

</details>

**문제 2** (심화): CBOW 에서 context window 의 단어들이 평균 (mean pooling) 되는 이유는? 다른 aggregation (sum, weighted sum, attention) 의 trade-off 는?

<details>
<summary>해설</summary>

**Mean (Word2Vec default)**:
- Position-invariant — 단어 순서 무시
- Variance-reduced (averaging stabilizes)
- Frequent context 와 rare context 가 동등한 weight → 의미적 cluster 명확

**Sum** (variant):
- Magnitude 가 window size 에 의존 → unstable
- Embedding dim 별 variance 폭증 → softmax 의 saturation

**Weighted Sum (distance-based)**:
- 가까운 단어 더 큰 weight (e.g., $w_d \propto 1/d$)
- Word2Vec 의 dynamic window 가 implicit 으로 같은 효과
- Empirical: marginal improvement

**Attention (soft, learned)**:
- 각 context 단어의 weight 를 NN 으로 학습
- Modern Transformer 의 self-attention 의 prototype
- 학습 비용 증가, 작은 corpus 에선 overfit

**FastText (Ch6-01)** 의 변형:
- char n-gram 의 합 → mean 과 비슷
- subword 단위에서 averaging

**현대 (BERT, GPT)** 의 attention:
- Multi-head self-attention 으로 context 의 dynamic weighting
- Position encoding 으로 순서 정보 추가
- Mean pooling 의 한계 극복

**Trade-off summary**:

| Aggregation | Speed | Quality | Position info |
|-------------|-------|---------|---------------|
| Mean | 빠름 | 표준 | 없음 |
| Sum | 빠름 | 불안정 | 없음 |
| Weighted | 빠름 | 약간 우위 | 약 |
| Attention | 느림 | 우수 | 가능 |

**결론**: CBOW 의 mean 은 *"computational cheapest yet effective"* 의 default. 더 강력한 aggregation 은 modern Transformer-based pretrained LM 이 inheritance.

</details>

**문제 3** (논문 비평): **Mikolov 2013** *"Efficient Estimation"* 의 가장 큰 contribution 은 (a) 새 algorithm, (b) 새 architecture, (c) 새 learning recipe, 또는 (d) 새 evaluation 중 어느 것인가? Bengio 2003, Collobert 2008 과의 차별점은?

<details>
<summary>해설</summary>

**역사적 contributions**:

1. **Bengio 2003** *"Neural Probabilistic LM"*: 
   - Neural LM 의 첫 실용 구현
   - Distributed representation
   - Hidden layer + softmax → 비싸지만 강력
   - **Limit**: scalability (1 day for ~10M tokens)

2. **Collobert 2008** *"NLP from Scratch"*:
   - Multi-task learning
   - CNN + ranking loss
   - Embedding pretraining (Wikipedia)
   - **Limit**: 5 days for SENNA pretraining

3. **Mikolov 2013** *"Word2Vec"*:
   - Hidden layer 제거 (shallow)
   - Negative sampling (Ch3-04) / Hierarchical softmax (Ch3-03) 로 $O(V)$ softmax 우회
   - Dynamic window, subsampling, $P_n \propto U^{0.75}$ — engineering tricks
   - **Result**: 1.6B tokens in 1 day on single machine

**진정한 contribution**:

**Algorithm vs Architecture vs Recipe**:

(a) Algorithm: Negative sampling (NCE 의 단순화) — incremental improvement
(b) Architecture: Skip-gram/CBOW — Bengio + Collobert 의 단순화
(c) **Recipe**: dynamic window + subsampling + α=0.75 + appropriate $k$ + ... — **systematic engineering**
(d) Evaluation: vector arithmetic (king - man + woman = queen) 이 viral

**Levy 2015 의 평가**: (c) 가 main contribution. *"Word2Vec is not magic, it's good engineering"*.

**그러나**:
- Speed (1 day vs 1 week) 가 가능하게 한 large-scale embedding
- Public release (code, pretrained vectors) 가 NLP community adoption 가속
- *"king - man + woman"* 의 viral evidence 가 NLP 의 mainstream awareness 폭발

**Bengio, Collobert 와의 차별점**:

- **Scope**: Mikolov 은 LM 학습이 아니라 **embedding 자체** 가 목표 (transfer 용)
- **Simplicity**: 가장 단순한 architecture — 이해하기 쉽고 reproduce 쉬움
- **Tooling**: word2vec.c (C 구현), gensim (Python) — production-ready
- **Marketing**: vector arithmetic 의 명확한 demo

**이후 영향**:

- 2014–2018: Word2Vec 의 변형이 폭발 (GloVe, FastText, ConceptNet, ...)
- 2018+: Contextual embedding (ELMo, BERT) 으로 대체
- 2020+: Word2Vec 은 baseline, 그러나 pedagogical value 유지
- 2024: Word2Vec 의 distributional 통찰이 LLM embedding (e.g., text-embedding-3) 의 implicit foundation

**결론**: 
- Mikolov 2013 의 contribution 은 *"systematic engineering + open-source + viral demo"* 의 결합
- 이론적 novelty 는 작지만 **paradigm shift 의 catalyst**
- *"Right paper at right time"* — large corpus + computational power + open culture 의 적시

**현대 lessons**:
- Engineering details 가 algorithm novelty 만큼 중요
- Open-source release 가 academic impact 의 multiplier
- Demonstrable "wow factor" (analogy, generation, etc.) 가 mass adoption 의 key

</details>

---

<div align="center">

[◀ 이전](../ch2-distributional-semantics/05-collobert-senna.md) | [📚 README](../README.md) | [다음 ▶](./02-skipgram-objective.md)

</div>
