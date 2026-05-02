# 04. Vector Arithmetic 의 이해

## 🎯 핵심 질문

- $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$ 가 어떻게 GloVe 의 ratio formulation 으로 정당화되는가?
- Vector difference 가 *"gender axis"*, *"plural axis"*, *"verb tense axis"* 등 의미 관계를 인코딩하는 메커니즘은?
- Mikolov 2013 의 *"3CosAdd"* vs *"3CosMul"* analogy method — 두 method 의 trade-off 는?
- Analogy task (Google, BATS) 의 한계 — 어떤 종류의 analogy 가 잘 풀리고 어떤 게 안 되는가?
- Arora 2016 의 *"RAND-WALK"* 모델이 vector arithmetic 을 어떻게 일반화 정당화하는가?

---

## 🔍 왜 Vector Arithmetic 이 NLP 의 *"Wow Moment"* 인가

2013 년 Mikolov 의 발견:
> $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}$

이 단순한 algebra 가 NLP 의 mainstream awareness 폭발의 catalyst:
- **Demonstrable**: 직관적, 검증 가능
- **Surprising**: 단어를 vector 로 표현했더니 의미 관계가 linear arithmetic 으로!
- **Generalizable**: gender, tense, country-capital, comparative-superlative 등 다양한 관계

**그러나 *"왜 작동하는가"* 의 정확한 답** 은 한참 후에 (Arora 2016, Ethayarajh 2019). GloVe 의 ratio formulation 이 가장 명확한 mathematical justification 제공.

이 문서는:
1. Vector arithmetic 의 GloVe 기반 정당화 (Ch4-02 의 정리 1.3 의 응용)
2. Analogy task 의 정확한 method (3CosAdd, 3CosMul)
3. Arora 의 RAND-WALK 일반화
4. Modern era 에서의 의의

---

## 📐 수학적 선행 조건

- [Ch4-02 GloVe Derivation](./02-glove-derivation.md) — ratio formulation, vector difference
- [Ch4-01 GloVe Motivation](./01-glove-motivation.md) — co-occurrence ratio (정리 1.3)
- [Ch3-05 Implicit MF](../ch3-word2vec/05-implicit-mf.md) — Word2Vec 의 PMI factorization
- **Linear Algebra**: vector subtraction, dot product, cosine similarity
- (선택) **Probability** — Arora 의 generative model

---

## 📖 직관적 이해

### 단순한 예: gender axis

가정: word embedding 이 있고, *gender* 가 한 dimension (또는 direction) 으로 인코딩됨.

$$
\vec{\text{man}} = (\ldots, 0, +1, 0, \ldots) \quad \text{(gender = male)}
$$
$$
\vec{\text{woman}} = (\ldots, 0, -1, 0, \ldots) \quad \text{(gender = female)}
$$
$$
\vec{\text{woman}} - \vec{\text{man}} = (\ldots, 0, -2, 0, \ldots) \quad \text{(female direction)}
$$

비슷하게:
$$
\vec{\text{queen}} = (\ldots, +1, -1, 0, \ldots) \quad \text{(royal=+1, gender=-1)}
$$
$$
\vec{\text{king}} = (\ldots, +1, +1, 0, \ldots)
$$

→ $\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} = (+1, +1 - 1 + (-1), 0) = (+1, -1, 0) = \vec{\text{queen}}$.

### 그러나 실제 embedding 은 *"gender axis"* 가 명시적이지 않음

학습된 GloVe/Word2Vec embedding:
- 300-dim, dense
- Single dimension 이 *"gender"* 를 표현 X — distributed across many dimensions
- 그러나 **vector difference** $\vec{\text{woman}} - \vec{\text{man}}$ 가 일관되게 *"male → female"* direction encode

→ **emergent linear structure** — design 안 했지만 학습 결과로 나타남.

### GloVe 의 정당화 (정리 1.3)

$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k - \boldsymbol{w}_j^{\top} \tilde{\boldsymbol{w}}_k = \log \frac{P_{ik}}{P_{jk}}
$$

→ **vector difference 가 PMI ratio 의 log 를 인코딩**.

*king - man* 은 모든 context $k$ 에 대해 $\log [P(k|\text{king})/P(k|\text{man})]$ 의 patterns 를 표현.

이 pattern 이 *queen - woman* 과 비슷 → **vector arithmetic 가능**.

### 그림: Embedding Space 의 직선적 관계

```
            ▲ "royalty" axis
            │
            │  ●king           ●queen
            │  │               │
            │  ↓               ↓
            │  ●man            ●woman
            │
            └─────────────────────────────────► "gender" axis
            
            king - man = queen - woman
            (royalty 차원의 거의 같은 vector)
            
또는:       king + woman - man = queen
            (parallelogram 구조)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Analogy Task

three-word query: $a : b :: c : ?$

예: *"man : king :: woman : ?"*

목표: vocabulary 에서 best $d$ 를 찾음 ($d \neq a, b, c$).

### 정의 4.2 — 3CosAdd (Mikolov 2013)

$$
d^* = \arg\max_{d \in V \setminus \{a, b, c\}} \cos(\boldsymbol{w}_d, \boldsymbol{w}_b - \boldsymbol{w}_a + \boldsymbol{w}_c)
$$

**해석**: target vector 는 $b - a + c$ — *"$a$ 에서 $b$ 로 가는 변화 + $c$"*. Cosine similarity 로 vocabulary 검색.

### 정의 4.3 — 3CosMul (Levy & Goldberg 2014b)

$$
d^* = \arg\max_{d \in V \setminus \{a, b, c\}} \frac{\cos(\boldsymbol{w}_d, \boldsymbol{w}_b) \cdot \cos(\boldsymbol{w}_d, \boldsymbol{w}_c)}{\cos(\boldsymbol{w}_d, \boldsymbol{w}_a) + \epsilon}
$$

**해석**: 분리된 cosine 의 곱·나눔 — single vector 의 dominant 한 영향 방지.

**Empirical**: 3CosMul 이 3CosAdd 보다 약간 우수 (Levy & Goldberg 2014b).

### 정의 4.4 — Analogy 의 Categories (Google Test Set)

Mikolov 2013b 의 19,544 questions, 5 semantic + 9 syntactic categories:

**Semantic** (8,869):
- capital-common: athens-greece :: paris-france
- capital-world: havana-cuba :: madrid-spain
- currency: usa-dollar :: japan-yen
- city-in-state: chicago-illinois :: dallas-texas
- family: husband-wife :: brother-sister

**Syntactic** (10,675):
- adjective-to-adverb: serious-seriously
- opposite: aware-unaware
- comparative: bad-worse :: good-better
- superlative: bad-worst :: good-best
- present-participle: walk-walking
- nationality-adjective: china-chinese
- past-tense: dance-danced
- plural: banana-bananas
- plural-verbs: think-thinks

### 정의 4.5 — Arora 2016 RAND-WALK Model

word generation 의 latent variable model:
- 매 time step 의 *"discourse vector"* $\boldsymbol{c}_t \in \mathbb{R}^d$ (random walk on sphere)
- word $w$ 의 emission probability:
$$
p(w \mid \boldsymbol{c}_t) \propto \exp(\boldsymbol{w}^{\top} \boldsymbol{c}_t)
$$

이 모델 하에서 **PMI 와 vector arithmetic 의 emergence 정당화**.

---

## 🔬 정리와 증명

### 정리 4.1 (Vector Arithmetic 의 GloVe 정당화)

GloVe 의 정리 1.3 (Ch4-01):
$$
\boldsymbol{w}_i^{\top} \tilde{\boldsymbol{w}}_k = \log P_{ik} + \text{const}
$$

vector difference:
$$
(\boldsymbol{w}_i - \boldsymbol{w}_j)^{\top} \tilde{\boldsymbol{w}}_k = \log \frac{P_{ik}}{P_{jk}}
$$

**Analogy 가정**:
*"king - man : queen - woman"* 가 같은 의미적 변화 (gender) 면, 모든 context $k$ 에 대해:
$$
\frac{P_{k \mid \text{king}}}{P_{k \mid \text{man}}} \approx \frac{P_{k \mid \text{queen}}}{P_{k \mid \text{woman}}}
$$

→ vector difference 도 비슷:
$$
\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}} \approx \boldsymbol{w}_{\text{queen}} - \boldsymbol{w}_{\text{woman}}
$$

**재배열**:
$$
\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}} + \boldsymbol{w}_{\text{woman}} \approx \boldsymbol{w}_{\text{queen}} \qquad \square
$$

### 정리 4.2 (3CosAdd 의 Optimization)

$$
d^* = \arg\max_d \cos(\boldsymbol{w}_d, \boldsymbol{w}_b - \boldsymbol{w}_a + \boldsymbol{w}_c)
$$

$\boldsymbol{w}_d$ 의 norm 이 비슷하다면 ($\lVert \boldsymbol{w}_d \rVert$ 거의 일정):
$$
\arg\max_d \boldsymbol{w}_d^{\top} (\boldsymbol{w}_b - \boldsymbol{w}_a + \boldsymbol{w}_c)
$$

$$
= \arg\max_d (\boldsymbol{w}_d^{\top} \boldsymbol{w}_b - \boldsymbol{w}_d^{\top} \boldsymbol{w}_a + \boldsymbol{w}_d^{\top} \boldsymbol{w}_c)
$$

→ *"$d$ 가 $b$, $c$ 와 비슷하고 $a$ 와 다른"* 단어 선택.

### 정리 4.3 (Arora 2016 의 RAND-WALK 정당화)

generative model 하에서, sufficient corpus 에서 학습된 embedding 이 PMI matrix factorization 을 만족 (Levy & Goldberg 2014 의 generalization).

**Theorem (Arora 2016)**: discourse vector $\boldsymbol{c}_t$ 가 isotropic random walk → PMI 가 $\boldsymbol{w}_i^{\top} \boldsymbol{w}_j / d$ 의 form 으로 expressed.

**Corollary**: analogy *"king - man + woman ≈ queen"* 가 *"discourse vector 의 systematic shift"* 로 정당화.

### 정리 4.4 (Vector Arithmetic 의 한계)

**Failure modes**:

1. **Polysemy**: *bank* (river vs money) 가 single vector → 두 의미 의 superposition
2. **Frequency bias**: rare word 의 embedding 이 noisy → analogy 부정확
3. **Antonymy ≠ Inversion**: *good - bad ≠ -1 * something* — antonym 이 단순 vector flip 아님
4. **Cultural bias**: gender bias (Bolukbasi 2016) — *"man : programmer :: woman : homemaker"* 같은 stereotype encoded

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Pretrained GloVe 로 vector arithmetic

```python
import numpy as np

# Pretrained GloVe 6B 100d vectors 가정 (실전엔 download 필요)
# Stanford NLP: https://nlp.stanford.edu/projects/glove/
def load_glove(path, top_n=50000):
    embeddings = {}
    with open(path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= top_n: break
            parts = line.split()
            word = parts[0]
            vec = np.array(parts[1:], dtype=float)
            embeddings[word] = vec
    return embeddings

# (실험: 작은 자체 학습 GloVe 로 대체)
# embeddings = load_glove('glove.6B.100d.txt')

def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def analogy_3cosadd(a, b, c, embeddings, top_k=5):
    if a not in embeddings or b not in embeddings or c not in embeddings:
        return []
    target = embeddings[b] - embeddings[a] + embeddings[c]
    sims = []
    for w, v in embeddings.items():
        if w in {a, b, c}: continue
        sims.append((w, cos_sim(target, v)))
    return sorted(sims, key=lambda x: -x[1])[:top_k]

# 가상 실행:
# results = analogy_3cosadd('man', 'king', 'woman', embeddings)
# Expected: queen, princess, monarch, ... 가 top
```

### 실험 2 — Brown-trained GloVe 로 검증 (작은 corpus)

```python
import nltk, torch
import torch.nn as nn
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words() if w.isalpha()]
unigram_cnt = Counter(tokens)
V_words = [w for w, _ in unigram_cnt.most_common(5000)]
w2i = {w: i for i, w in enumerate(V_words)}
i2w = {i: w for w, i in w2i.items()}
V_size = len(V_words)

# Co-occurrence matrix (window ±5, distance-weighted)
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

# GloVe 학습
class GloVe(nn.Module):
    def __init__(self, V, d=100):
        super().__init__()
        self.W   = nn.Embedding(V, d)
        self.W_t = nn.Embedding(V, d)
        self.b   = nn.Embedding(V, 1)
        self.b_t = nn.Embedding(V, 1)
    def forward(self, i, j):
        return ((self.W(i) * self.W_t(j)).sum(-1)
                + self.b(i).squeeze(-1) + self.b_t(j).squeeze(-1))

def f_w(x, x_max=100, alpha=0.75):
    return torch.where(x < x_max, (x / x_max) ** alpha, torch.ones_like(x))

torch.manual_seed(0)
model = GloVe(V_size, d=100)
opt = torch.optim.Adagrad(model.parameters(), lr=0.05)

nnz_idx = np.argwhere(X > 0)
nnz_vals = X[nnz_idx[:, 0], nnz_idx[:, 1]]
nnz_list = list(zip(nnz_idx[:, 0], nnz_idx[:, 1], nnz_vals))

import random
batch_size = 1024
for epoch in range(5):
    random.shuffle(nnz_list)
    losses = []
    for b in range(0, min(100000, len(nnz_list)), batch_size):
        batch = nnz_list[b:b+batch_size]
        i = torch.tensor([t[0] for t in batch])
        j = torch.tensor([t[1] for t in batch])
        x_ij = torch.tensor([t[2] for t in batch], dtype=torch.float)
        pred = model(i, j)
        loss = (f_w(x_ij) * (pred - torch.log(x_ij)).pow(2)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    print(f'Epoch {epoch}: loss = {np.mean(losses):.4f}')

W_emb = (model.W.weight + model.W_t.weight).detach().numpy()
```

### 실험 3 — Analogy task 검증

```python
def cos(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def analogy(a, b, c, top_k=5):
    if a not in w2i or b not in w2i or c not in w2i: return []
    target = W_emb[w2i[b]] - W_emb[w2i[a]] + W_emb[w2i[c]]
    sims = []
    for w, idx in w2i.items():
        if w in {a, b, c}: continue
        sims.append((w, cos(target, W_emb[idx])))
    return sorted(sims, key=lambda x: -x[1])[:top_k]

# Brown 은 작은 corpus — analogy 정확도 낮음
# 그러나 시도:
for query in [('man', 'king', 'woman'), ('big', 'bigger', 'small'),
              ('walk', 'walked', 'run'), ('paris', 'france', 'rome')]:
    a, b, c = query
    print(f'\n{a} : {b} :: {c} : ?')
    results = analogy(a, b, c, top_k=5)
    for w, s in results:
        print(f'  {w:<15} ({s:.4f})')
```

### 실험 4 — 3CosAdd vs 3CosMul 비교

```python
def analogy_3cosmul(a, b, c, top_k=5, epsilon=0.001):
    if a not in w2i or b not in w2i or c not in w2i: return []
    v_a, v_b, v_c = W_emb[w2i[a]], W_emb[w2i[b]], W_emb[w2i[c]]
    
    sims = []
    for w, idx in w2i.items():
        if w in {a, b, c}: continue
        v_w = W_emb[idx]
        score = (cos(v_w, v_b) * cos(v_w, v_c)) / (cos(v_w, v_a) + epsilon)
        sims.append((w, score))
    return sorted(sims, key=lambda x: -x[1])[:top_k]

print('3CosAdd vs 3CosMul on "man : king :: woman : ?"')
print('Add:', analogy('man', 'king', 'woman', 5))
print('Mul:', analogy_3cosmul('man', 'king', 'woman', 5))
# 보통 3CosMul 이 약간 더 정확 (Levy & Goldberg 2014b)
```

---

## 🔗 실전 활용

### 1. Word Analogy Benchmark

NLP 의 표준 evaluation:
- **Google analogy** (Mikolov 2013b): 19,544 questions, semantic + syntactic
- **BATS** (Gladkova 2016): 더 다양한 관계 (40 categories)
- **MSR analogy** (Mikolov 2013): syntactic 위주

### 2. Bias Detection (Bolukbasi 2016)

GloVe/Word2Vec 의 학습된 embedding 에서:
- *"man : programmer :: woman : homemaker"* — gender bias
- *"man : doctor :: woman : nurse"* — occupational bias
- → embedding debiasing 의 동기

### 3. Cross-lingual Analogy

같은 analogy 가 다른 언어에서 작동:
- 영어: *"man - king + woman = queen"*
- 한국어: *"남자 - 왕 + 여자 = 여왕"*
- → cross-lingual embedding 의 alignment 검증

### 4. Word Sense Disambiguation

같은 단어의 다른 sense 가 vector arithmetic 으로 부분 분리:
- *bank - finance + nature = riverside* (rough idea)
- → polysemy 의 partial 처리

### 5. Modern Era 의 Analogy

GPT, Claude 등 LLM:
- Analogy 가 in-context learning 으로 직접 가능
- *"man is to king as woman is to ?"* prompt → "queen" 답
- → vector arithmetic 의 generalization, no explicit embedding manipulation

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Embedding 의 linear structure | 비선형 관계 표현 어려움 — NN 변환 필요 |
| Single-word analogy | phrase analogy (*"New York - apple = Big Apple"*) 어려움 |
| Static embedding | polysemy — contextual embedding (BERT) |
| Cosine similarity 의 가정 | 다른 metric (Euclidean, Manhattan) 가능 |
| Train corpus 의 bias | gender, racial, cultural bias — debiasing 필요 |
| Vocabulary 제한 | OOV — FastText 의 subword |
| Analogy task 의 narrow scope | NLU 의 일부만 — extrinsic eval 필요 |

---

## 📌 핵심 정리

$$\boxed{\vec{\text{king}} - \vec{\text{man}} + \vec{\text{woman}} \approx \vec{\text{queen}}}$$

| 개념 | 정의 | 역할 |
|------|------|------|
| Vector difference | $\boldsymbol{w}_{\text{king}} - \boldsymbol{w}_{\text{man}}$ | *"royalty + male → royalty"* axis |
| 3CosAdd | $\arg\max_d \cos(d, b - a + c)$ | analogy 표준 method |
| 3CosMul | $\arg\max_d \cos(d, b) \cos(d, c) / \cos(d, a)$ | 약간 더 정확 |
| GloVe 정당화 | vector difference = log PMI ratio | 정리 4.1 |
| Arora RAND-WALK | discourse vector model | 일반 framework |
| 한계 | polysemy, bias, narrow scope | contextual embedding 으로 진화 |

---

## 🤔 생각해볼 문제

**문제 1** (기초): *"king - man + woman = queen"* 의 vector arithmetic 이 작동하는데, *"happy - sad + angry = ?"* 는 잘 안 되는 경우가 많다. 왜인가?

<details>
<summary>해설</summary>

**잘 작동하는 analogy 의 특징**:
- **Concrete relation**: gender (man/woman), tense (walk/walked), plural (cat/cats)
- **Symmetric structure**: *a:b :: c:d* 의 두 pair 가 정확히 같은 변화
- **Frequent training data**: 모든 단어가 corpus 에 자주 등장

**Antonymy 의 특수성**:
- *happy - sad* 는 *"emotional polarity"* 의 reversal — gender 같은 axis 가 아님
- *angry* 는 *sad* 와 같은 negative emotion 이지만 다른 측면 (분노 vs 슬픔)
- → *happy - sad + angry* 의 결과가 명확한 답 없음

**Antonym 의 distributional 문제**:
- *happy* 와 *sad* 가 같은 contexts ("I am ___, He feels ___") 에 자주 등장
- → distributional 으로 비슷 → 같은 cluster
- → vector difference 가 small, noisy

**구체적 검증** (Brown 또는 GloVe 6B):
- *cos(happy, sad) ≈ 0.5* — 비슷한 cluster
- *happy - sad ≈ small noisy vector*
- *angry + small noise = ? — unpredictable*

**예외 — frequent antonyms**:
- *good - bad + big = small* — frequent 한 antonym pair 는 일부 작동
- *hot - cold + day = night* — concrete antonym

**왜 LLM 은 잘 작동?**:
- Contextual embedding 이 *happy* 의 다양한 의미 (joy, satisfied, content) 분리 가능
- In-context learning 이 task 정의 (analogy) 명시 → 더 정확한 답
- *"happy - sad + angry = ?"* prompt → "frustrated" 또는 "irritated" 같은 답

**Analogy task 의 한계**:
- Bolukbasi 2016: gender bias 가 *"man:programmer :: woman:homemaker"* 같은 stereotype 도 함께 학습
- Linzen 2016: BATS benchmark 에서 *only ~50%* analogy 만 정확 — narrow benchmark
- → analogy 가 NLU 의 narrow slice

**Modern lesson**:
- Vector arithmetic 은 linear emergent structure 의 evidence
- 그러나 **모든 의미 관계가 linear 가 아님** — 일부만 이 형태
- Contextual embedding (BERT, GPT) 이 더 풍부한 representation

</details>

**문제 2** (심화): Arora 2016 의 RAND-WALK model 이 *"vector arithmetic 의 mathematical foundation"* 을 제공한다. 이 model 의 어떤 가정이 결정적이고, 가정이 위반되면 vector arithmetic 이 어떻게 실패하는가?

<details>
<summary>해설</summary>

**RAND-WALK model 의 핵심 가정**:

1. **Latent discourse vector** $\boldsymbol{c}_t \in \mathbb{R}^d$:
   - 매 step 의 hidden topic / context
   - Random walk on unit sphere

2. **Word emission**:
$$
p(w \mid \boldsymbol{c}_t) \propto \exp(\boldsymbol{w}^{\top} \boldsymbol{c}_t)
$$

3. **Isotropy**: discourse vector 가 sphere 위 uniform — 모든 direction 이 동등

4. **Stationary**: $\boldsymbol{c}_t$ 의 stationary distribution 이 isotropic uniform

**Theorems (Arora 2016)**:

- **PMI computation**: $\mathrm{PMI}(w, c) \approx \boldsymbol{w}^{\top} \boldsymbol{c} / d$ (후 normalization)
- **Linear relation**: 단어들의 의미 관계가 vector arithmetic 으로 표현
- **Subspace alignment**: 다른 의미 axis 들이 subspace 분해 가능

**가정 위반 시 실패**:

**(1) Anisotropy** (Ethayarajh 2019):
- 학습된 embedding 이 sphere 위 한 cone 에 집중
- → 모든 cosine similarity 가 0.7+ (의미 무관)
- → vector arithmetic 의 *"direction"* 이 의미 X
- 해결: post-processing (BERT-flow, sentence-BERT 의 normalization)

**(2) Polysemy**:
- *bank* 의 두 의미가 single vector → discourse vector 의 분리 불가
- → *bank - finance + nature ≠ river* (단순 arithmetic 실패)
- 해결: contextual embedding (sense 별 vector)

**(3) Frequency bias**:
- frequent word (the, of) 의 embedding 이 dominant direction 으로 — *"frequency axis"* 가 다른 axes 압도
- 해결: subsampling, IDF weighting, post-normalization

**(4) Cultural / training bias**:
- *"man : programmer :: woman : homemaker"* — corpus 의 bias 가 vector arithmetic 으로 노출
- 해결: explicit debiasing (Bolukbasi 2016), fairness-aware training

**Empirical evidence**:

- **Mu & Viswanath 2018**: *"All-but-the-Top"* — top principal components 제거 후 isotropy 회복
- **Reif 2019**: BERT embedding 의 syntactic structure 가 subspace 로 표현
- **Hewitt & Manning 2019**: structural probe — syntactic tree 가 linear projection 으로 추출

**Modern era**:

- Static embedding 의 linear structure 가 부분적
- Contextual embedding 도 비슷한 linear structure (Hewitt 2019)
- 그러나 더 풍부한 nonlinear structure (attention pattern)

**결론**:

- RAND-WALK 의 isotropy 가정이 **vector arithmetic 의 enabler**
- 학습된 embedding 의 anisotropy 가 가장 큰 obstacle
- Modern embedding 도 similar limitation — distributional 신호의 본질적 한계

</details>

**문제 3** (논문 비평): **Bolukbasi 2016** *"Man is to Computer Programmer as Woman is to Homemaker?"* 가 vector arithmetic 의 dark side — *"learned embedding 이 social bias 인코딩"* — 를 폭로. 이는 distributional learning 의 본질적 한계인가, 아니면 corpus 의 문제인가?

<details>
<summary>해설</summary>

**Bolukbasi 2016 의 발견**:

GoogleNews-vectors-negative300 (Word2Vec):
- *"man : computer programmer :: woman : homemaker"*
- *"man : doctor :: woman : nurse"*
- *"man : architect :: woman : interior designer"*

→ professional / domestic 의 gender stereotype 인코딩.

**원인 분석**:

**(1) Corpus bias (immediate)**:
- Google News 1B+ tokens — 1990s–2000s 영어 미디어
- 그 시대의 gender bias (occupational, social) 반영
- *"women homemaker"* 같은 phrase 가 corpus 에 많음

**(2) Training bias (subtle)**:
- distributional learning 은 corpus 의 statistical regularity 추출
- bias 가 statistical regularity 의 일부 → embedding 에 인코딩
- → *"good distributional model"* 이 *"bias-free"* 가 아님

**(3) Linear structure 의 trap**:
- Vector arithmetic 이 의미 관계 표현
- *"gender"* 가 한 axis → *"profession"* 도 같은 axis 에 confounded
- → *"gender + profession"* 의 cross-encoded bias

**Bolukbasi 의 해결책**:

**Hard debiasing**:
1. Gender direction 식별: $\boldsymbol{g} = \frac{1}{n} \sum_i (\boldsymbol{w}_{\text{he}_i} - \boldsymbol{w}_{\text{she}_i})$
2. Gender-neutral words 의 gender component 제거: $\boldsymbol{w}' = \boldsymbol{w} - (\boldsymbol{w}^{\top} \boldsymbol{g}) \boldsymbol{g}$
3. Gender-specific words (king, queen) 의 gender preserve

**그러나 한계** (Gonen & Goldberg 2019):
- Hard debiasing 이 *"surface bias"* 만 제거
- Cluster structure 는 유지 (debiased embedding 도 gender cluster 있음)
- → 깊은 bias 는 architecture 변경 필요

**본질적 한계 vs corpus 문제**:

**본질적 한계 (distributional learning)**:
- corpus 의 모든 statistical pattern 학습 → bias 도 학습
- *"value-free"* learning 불가능
- Solution: bias-aware objective, fairness constraints

**Corpus 문제**:
- 다양한 corpus, balanced data → bias 감소
- 그러나 *"truly unbiased corpus"* 는 존재 X (인간 생성 텍스트는 모두 bias 포함)

**Modern era 의 처리**:

**RLHF (Ch7-04)**:
- Human feedback 으로 bias 직접 mitigation
- *"Don't generate biased content"* preferences
- 그러나 여전히 imperfect

**Constitutional AI (Bai 2022, Anthropic)**:
- AI 가 자체 output 을 critique → bias 감소
- Self-improvement loop

**System prompts (Claude, GPT)**:
- *"Be inclusive, avoid stereotypes"* instructions
- Inference-time bias mitigation

**결론**:

- Bias 는 **distributional learning 의 inherent property** — corpus statistic 의 정직한 reflection
- *"Bias-free model"* 은 active intervention 없이 불가능
- Vector arithmetic 의 우아함이 bias 의 명확한 visibility 제공 → debugging 의 silver lining
- Modern era: bias detection + mitigation 이 active research area
- ML ethics 와 fairness 가 NLP 의 1st-class citizen

**Lesson**:
- *"Useful representation"* 과 *"value-aligned representation"* 은 다른 problem
- Distributional learning 이 첫 번째 해결, 두 번째는 추가 framework 필요

</details>

---

<div align="center">

[◀ 이전](./03-weighting-function.md) | [📚 README](../README.md) | [다음 ▶](../ch5-subword-tokenization/01-oov-and-tokenization.md)

</div>
