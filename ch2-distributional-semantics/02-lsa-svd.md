# 02. Term-Document Matrix 와 LSA (Deerwester 1990)

## 🎯 핵심 질문

- Term-document matrix $X \in \mathbb{R}^{\lvert V \rvert \times D}$ 가 어떻게 distributional hypothesis 의 첫 implementation 인가?
- TF-IDF 가 raw count 보다 우수한 이유 — Zipf 분포에서 frequent word 의 noise 제거 메커니즘?
- SVD $X = U \Sigma V^{\top}$ 의 rank-$k$ 근사 $X \approx U_k \Sigma_k V_k^{\top}$ 가 왜 *"latent semantic"* 을 추출하는가 — Eckart-Young 정리의 의미?
- LSA 가 어떻게 synonymy (동의어) 와 polysemy (다의어) 를 부분적으로 다루는가?
- 왜 LSA 가 Word2Vec/GloVe (Ch3, Ch4) 의 직접적 선조이고, 어떤 측면에서 한계인가?

---

## 🔍 왜 LSA 가 Distributional Embedding 의 시작인가

Ch2-01 의 distributional hypothesis 를 어떻게 구체적 알고리즘으로 만들 것인가? **Deerwester et al. 1990** *"Indexing by Latent Semantic Analysis"* 가 첫 실용적 답:

1. **Term-document matrix**: 단어 × 문서의 sparse matrix
2. **TF-IDF weighting**: frequency 의 normalization
3. **SVD 로 rank-$k$ 근사**: noise 제거 + latent dimension 추출

이 단순한 pipeline 이 1990s–2000s 정보검색 (information retrieval) 의 표준이었고, **Word2Vec/GloVe 의 직접적 선조** — Levy 2014 (Ch3-05) 가 SGNS = shifted PMI matrix factorization 임을 증명함으로써 *"신경망 embedding 도 결국 matrix factorization"* 이라는 통합적 시각이 등장.

이 문서는 LSA 의 수학적 기반 (SVD, Eckart-Young), TF-IDF 의 정당화, 그리고 Word2Vec 으로의 다리를 다룹니다.

---

## 📐 수학적 선행 조건

- [01. Distributional Hypothesis](./01-distributional-hypothesis.md) — context 정의, word-context matrix
- **Linear Algebra Deep Dive**: SVD, eigendecomposition, Frobenius norm, low-rank approximation
- **Linear Algebra**: Eckart-Young theorem (best rank-$k$ approximation)
- (선택) **Probability** — TF-IDF 의 정보이론적 해석 (PMI 와 연결)

---

## 📖 직관적 이해

### Term-Document Matrix 의 idea

corpus 가 $D$ 개의 document, vocabulary 가 $V$ 개 단어로 구성되었다고 하자. **term-document matrix**:
$$
X_{ij} = \text{단어 } w_i \text{ 가 문서 } d_j \text{ 에 등장한 횟수}
$$

각 열 = 문서의 *"bag-of-words"* representation. 각 행 = 단어의 *"document distribution"* — 어느 문서에 자주 등장하는가.

비슷한 의미의 단어 (*car, automobile*) 는 비슷한 문서에 등장 → row 가 비슷 → cosine similarity 높음. 비슷한 주제의 문서는 비슷한 단어 분포 → column 이 비슷.

### TF-IDF 의 동기

raw count 는 두 문제:
1. **자주 쓰이는 단어 (the, of, and)** 가 모든 문서에 많이 → noise
2. **document 길이** 의 차이 → 긴 문서가 모든 단어 count 더 큼

**TF-IDF**:
- **TF (term frequency)**: $tf(w, d) = \log(1 + c(w, d))$ — log 로 dampen
- **IDF (inverse document frequency)**: $idf(w) = \log(D / df(w))$, $df(w) =$ # of docs containing $w$
- 곱: $X_{ij} = tf \cdot idf$ → frequent word 의 weight 감소, rare informative word 의 weight 증가

### SVD 의 magic

$X$ 가 $V \times D$ matrix 이면:
$$
X = U \Sigma V^{\top}
$$
- $U \in \mathbb{R}^{V \times r}$: orthonormal column (left singular vectors), 각 column = *"latent topic"* direction 의 word coordinates
- $\Sigma$: diagonal singular values $\sigma_1 \geq \sigma_2 \geq \ldots \geq 0$
- $V \in \mathbb{R}^{D \times r}$: orthonormal column, 각 column = *"latent topic"* direction 의 document coordinates
- $r = \text{rank}(X)$

**Rank-$k$ 근사**: $X \approx U_k \Sigma_k V_k^{\top}$, top-$k$ singular vectors 만 유지. Noise 제거 + 중요 dimension 추출.

### 그림: LSA 의 latent space

```
        Original term-doc matrix X (V × D)
        
         Doc1 Doc2 Doc3 Doc4 ...
   car   [3   0    1    0  ...]
   auto  [2   0    0    0  ...]
   road  [1   2    0    0  ...]
   ride  [0   1    1    0  ...]
   
        ↓ SVD, keep top k=2 dimensions
        
        Latent semantic space (V × k)
        
         Topic1 Topic2
   car   [0.8  -0.1]    ← "vehicle" topic 강함
   auto  [0.7  -0.2]    ← 비슷
   road  [0.5   0.3]    ← "vehicle" + "transport" 둘 다
   ride  [0.4   0.4]
   
   cos(car, auto) ≈ 0.99 → 동의어 발견
   cos(car, road) ≈ 0.85 → 관련 단어
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Term-Document Matrix

$V$ 개 단어, $D$ 개 문서:
$$
X \in \mathbb{R}^{V \times D}, \quad X_{ij} = c(w_i, d_j)
$$

(또는 normalized 버전 — 다음 정의들.)

### 정의 2.2 — TF-IDF Weighting

**TF (term frequency)** — 여러 변형:
- raw: $tf(w, d) = c(w, d)$
- log-normalized: $tf(w, d) = \log(1 + c(w, d))$
- frequency: $tf(w, d) = c(w, d) / \sum_v c(v, d)$

**IDF (inverse document frequency)**:
$$
idf(w) = \log \frac{D}{df(w)}, \quad df(w) = \lvert \{d : c(w, d) > 0\} \rvert
$$

**TF-IDF**:
$$
X^{\text{tfidf}}_{ij} = tf(w_i, d_j) \cdot idf(w_i)
$$

### 정의 2.3 — Singular Value Decomposition (SVD)

$X \in \mathbb{R}^{V \times D}$, $r = \text{rank}(X)$. SVD:
$$
X = U \Sigma V^{\top}
$$
- $U \in \mathbb{R}^{V \times r}$: orthonormal columns ($U^{\top} U = I_r$)
- $\Sigma = \text{diag}(\sigma_1, \ldots, \sigma_r)$, $\sigma_1 \geq \cdots \geq \sigma_r > 0$
- $V \in \mathbb{R}^{D \times r}$: orthonormal columns

(존재성·유일성 — 부호 모호성 제외.)

### 정의 2.4 — Rank-$k$ Approximation

$k \leq r$ 의 truncated SVD:
$$
X_k = U_k \Sigma_k V_k^{\top}
$$
- $U_k \in \mathbb{R}^{V \times k}$, $\Sigma_k = \text{diag}(\sigma_1, \ldots, \sigma_k)$, $V_k \in \mathbb{R}^{D \times k}$

### 정의 2.5 — LSA Embedding

word $w_i$ 의 LSA embedding:
$$
\boldsymbol{\phi}(w_i) = U_k[i, :] \cdot \Sigma_k = U_k[i, :] \cdot \text{diag}(\sigma_1, \ldots, \sigma_k) \in \mathbb{R}^k
$$

(또는 $\sqrt{\Sigma_k}$ 등 다양한 변형.)

document embedding:
$$
\boldsymbol{\psi}(d_j) = V_k[j, :] \cdot \Sigma_k \in \mathbb{R}^k
$$

### 정의 2.6 — Cosine Similarity in Latent Space

$$
\text{sim}_{\text{LSA}}(w_i, w_j) = \frac{\boldsymbol{\phi}(w_i)^{\top} \boldsymbol{\phi}(w_j)}{\lVert \boldsymbol{\phi}(w_i) \rVert \lVert \boldsymbol{\phi}(w_j) \rVert}
$$

---

## 🔬 정리와 증명

### 정리 2.1 (Eckart-Young — Best Rank-$k$ Approximation)

$X \in \mathbb{R}^{V \times D}$, SVD $X = U \Sigma V^{\top}$. 모든 rank-$k$ matrix 중 Frobenius norm 으로 best approximation:
$$
\boxed{X_k = U_k \Sigma_k V_k^{\top} = \arg\min_{\substack{Y \in \mathbb{R}^{V \times D} \\ \text{rank}(Y) \leq k}} \lVert X - Y \rVert_F}
$$

또한:
$$
\lVert X - X_k \rVert_F^2 = \sigma_{k+1}^2 + \sigma_{k+2}^2 + \ldots + \sigma_r^2
$$

**증명** (sketch):
$$
\lVert X - Y \rVert_F^2 = \sum_{i, j} (X - Y)_{ij}^2 = \text{tr}((X - Y)^{\top}(X - Y))
$$

orthogonal invariance 활용. SVD 의 orthonormal basis $U, V$ 에서 표현하면 $X$ 는 diagonal $\Sigma$. rank-$k$ Y 는 $k$ 개 singular value 만 유지 가능. 큰 것 ($\sigma_1, \ldots, \sigma_k$) 유지가 best $\square$.

(Operator norm 에서도 같은 결과: $\lVert X - X_k \rVert_2 = \sigma_{k+1}$.)

### 정리 2.2 (LSA 의 Latent Semantic 해석)

$X = U \Sigma V^{\top}$. row $i$ 의 표현 $U_k[i, :]$ 은 *"단어 $w_i$ 가 $k$ 개 latent topic 에 얼마나 속하는가"*. column $j$ 의 표현 $V_k[j, :]$ 은 *"문서 $d_j$ 가 $k$ 개 topic 에 얼마나 속하는가"*.

**증명 sketch**: $X = \sum_{l=1}^{r} \sigma_l \boldsymbol{u}_l \boldsymbol{v}_l^{\top}$. 각 항 $\sigma_l \boldsymbol{u}_l \boldsymbol{v}_l^{\top}$ 는 *"$l$-th topic"* 의 outer product:
- $\boldsymbol{u}_l$ 의 entries: 각 단어의 topic-$l$ 강도
- $\boldsymbol{v}_l$ 의 entries: 각 문서의 topic-$l$ 강도
- $\sigma_l$: topic 의 importance weight

$k$ 개 topic 만 유지 → 가장 중요한 *"latent semantic dimension"* $\square$.

### 정리 2.3 (LSA 의 Synonymy 해결)

두 동의어 $w_i, w_j$ (e.g., *car, auto*) 가 비슷한 문서 분포를 가지면, raw $X$ 의 row 도 비슷 → SVD 후 latent space 에서도 비슷 → cosine similarity 높음.

**핵심**: rank-$k$ truncation 이 raw count 의 noise (어떤 문서에서 *car* 만 쓰고 *auto* 안 쓴 우연한 차이) 를 제거 → 두 단어의 latent representation 이 더 가까워짐.

### 정리 2.4 (LSA 의 Polysemy 의 부분 처리)

polysemy 단어 (e.g., *bank* river vs money) 는 다양한 문서에 등장. raw row 는 두 의미의 **superposition**. SVD 후 latent space 에선 두 의미가 **다른 latent dimension** 에 분산:
- Topic 1 (financial): $u_1[\text{bank}]$ 큼
- Topic 5 (river/nature): $u_5[\text{bank}]$ 큼

→ vector $\boldsymbol{\phi}(\text{bank})$ 가 두 의미 모두에 *"부분적으로"* 가까움. 완벽한 해결은 contextual embedding 필요 (Ch7).

---

## 💻 NumPy 구현 검증

### 실험 1 — Brown corpus 에서 Term-Document Matrix

```python
import nltk, numpy as np
from collections import Counter
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
nltk.download('brown', quiet=True)
from nltk.corpus import brown

# Brown corpus 의 categories 를 documents 로 사용
categories = brown.categories()                       # 15개 (news, romance, science, ...)
print(f'# of "documents" (categories): {len(categories)}')

# 각 category 의 단어 빈도
docs = []
for cat in categories:
    words = [w.lower() for w in brown.words(categories=cat)]
    docs.append(Counter(words))

# Vocabulary: top 5000
all_words = Counter()
for d in docs: all_words.update(d)
V = [w for w, _ in all_words.most_common(5000)]
w2i = {w: i for i, w in enumerate(V)}
V_size, D = len(V), len(docs)

# Build sparse term-doc matrix
X = np.zeros((V_size, D))
for j, doc in enumerate(docs):
    for w, c in doc.items():
        if w in w2i:
            X[w2i[w], j] = c

print(f'Term-doc matrix: {X.shape}, sparsity: {(X == 0).mean():.2%}')
```

### 실험 2 — TF-IDF weighting

```python
def tfidf(X):
    # log(1 + count) for TF
    tf = np.log1p(X)
    # IDF
    df = (X > 0).sum(axis=1)                          # # of docs each word in
    idf = np.log(X.shape[1] / (df + 1e-10))
    return tf * idf[:, None]

X_tfidf = tfidf(X)
print(f'TF-IDF matrix range: [{X_tfidf.min():.2f}, {X_tfidf.max():.2f}]')
```

### 실험 3 — SVD 로 LSA embedding

```python
# Truncated SVD with k = 50
k = 50
U, s, Vt = svds(csr_matrix(X_tfidf), k=k)
# scipy svds returns ascending order — reverse
U, s, Vt = U[:, ::-1], s[::-1], Vt[::-1]

print(f'Singular values (top 10): {s[:10]}')
print(f'Variance captured: {(s**2).sum() / (X_tfidf**2).sum():.2%}')

# Word embedding
phi = U * s                                            # [V, k]

def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def most_similar_lsa(word, top=10):
    if word not in w2i: return None
    i = w2i[word]
    sims = [(V[j], cos_sim(phi[i], phi[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top]

# Test
for w in ['car', 'cat', 'happy', 'computer']:
    print(f"\nLSA neighbors of '{w}':")
    for nbr, sim in most_similar_lsa(w, 5):
        print(f'  {nbr:<15} ({sim:.4f})')
```

### 실험 4 — Eckart-Young 검증

```python
# Full SVD (small subset)
sub_X = X_tfidf[:200, :]
U_full, s_full, Vt_full = np.linalg.svd(sub_X, full_matrices=False)

for k in [5, 10, 20, 50]:
    X_k = U_full[:, :k] @ np.diag(s_full[:k]) @ Vt_full[:k, :]
    err_actual = np.linalg.norm(sub_X - X_k, 'fro')**2
    err_theory = (s_full[k:]**2).sum()
    print(f'k={k:3d}: ||X - X_k||²_F = {err_actual:.4f},  '
          f'theory = Σσ²_{{i>k}} = {err_theory:.4f}, diff = {abs(err_actual - err_theory):.2e}')
# Eckart-Young 정확히 성립 ✓
```

---

## 🔗 실전 활용

### 1. Information Retrieval (1990s–2000s)

LSA 는 query → document matching 의 표준:
- query Q 를 단어 vector 로 → LSA latent space 로 project
- document 들도 latent space 에 → cosine similarity 로 ranking
- raw keyword matching 보다 우수: synonym 과 paraphrase 처리

### 2. Topic Modeling 의 선조

LSA 의 latent dimension 이 *"topic"* 으로 해석. 후속:
- **pLSA** (Hofmann 1999): probabilistic version
- **LDA** (Blei 2003): Bayesian topic model, Dirichlet prior

### 3. Word Similarity Baseline

modern embedding (Word2Vec, GloVe) 등장 전 표준. 현재도 corpus 작은 경우 효과적.

### 4. Recommender Systems

user-item matrix 의 SVD → collaborative filtering. LSA 의 idea 가 Netflix Prize (2009) 등의 핵심.

### 5. Modern: PPMI + SVD = Word2Vec (Levy 2014, Ch3-05)

raw count → PPMI → SVD 가 SGNS 와 동등 성능 — *"신경망 embedding 의 magic 이 사실은 SVD"*. LSA 의 부활.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Bag-of-words (단어 순서 무시) | syntactic 정보 손실 — Word2Vec 의 sliding window 일부 보완 |
| 선형 분해 (SVD) | 비선형 의미 X — NN-based embedding |
| Document-level context | 좁은 sliding window 정보 X — Word2Vec 의 동기 |
| 같은 단어 type 단일 vector | polysemy — contextual embedding (BERT) |
| Computational cost: full SVD $O(\min(V D^2, V^2 D))$ | sparse 또는 randomized SVD, Truncated SVD ($O(VDk)$) |
| TF-IDF 의 hand-crafted | learned weighting (Word2Vec 의 embedding 자체가 weighting) |
| Rank $k$ 의 hyperparameter | held-out CV, scree plot |

---

## 📌 핵심 정리

$$\boxed{X \approx U_k \Sigma_k V_k^{\top}, \quad \boldsymbol{\phi}(w_i) = U_k[i, :] \cdot \Sigma_k}$$

| 요소 | 의미 | 차원 |
|------|------|------|
| $X$ | term-document matrix (TF-IDF) | $V \times D$ |
| $U_k$ | word embedding basis (latent topic 의 word coordinates) | $V \times k$ |
| $\Sigma_k$ | singular value (topic importance) | $k \times k$ |
| $V_k$ | document embedding basis | $D \times k$ |
| $\boldsymbol{\phi}(w)$ | word 의 LSA embedding | $\mathbb{R}^k$ |
| Eckart-Young | rank-$k$ best Frobenius approximation | $\sum_{i>k} \sigma_i^2$ error |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $V = 5{,}000$, $D = 1{,}000$ 의 term-document matrix 에서 full SVD 의 계산 복잡도와 메모리는? rank-$k = 50$ 의 truncated SVD 는? 왜 large-scale (Wikipedia, $V = 10^6$, $D = 10^7$) 에서 truncated 가 필수인가?

<details>
<summary>해설</summary>

**Full SVD**:
- 시간 복잡도: $O(\min(V D^2, V^2 D)) = O(5{,}000 \cdot 1{,}000^2) = 5 \cdot 10^9$ → 수십 분 (CPU)
- 메모리: $U \in \mathbb{R}^{V \times r}$, $V \in \mathbb{R}^{D \times r}$, where $r = \min(V, D) = 1{,}000$
  - $U$: $5{,}000 \times 1{,}000 \times 8$ bytes = 40 MB
  - $V$: $1{,}000 \times 1{,}000 \times 8$ bytes = 8 MB
  - 총 ~50 MB

**Truncated SVD (k = 50)**:
- 시간: $O(V D k) = 5{,}000 \cdot 1{,}000 \cdot 50 = 2.5 \cdot 10^8$ → 수 초
- 메모리: $U_k$: $5{,}000 \times 50 = 2$ MB, $V_k$: $1{,}000 \times 50 = 0.4$ MB
- 총 ~2.5 MB

**Wikipedia scale ($V = 10^6$, $D = 10^7$)**:
- Full SVD 시간: $O(V D^2) = 10^{20}$ — **불가능**
- Full SVD 메모리: $U: 10^{12}$ bytes = 1 TB — **불가능**
- Truncated ($k = 300$): 시간 $\sim 3 \cdot 10^{15}$, 메모리 $U_k: 2.4 \text{ GB}, V_k: 24 \text{ GB}$ — 어려움

**해결책**:
1. **Randomized SVD** (Halko 2011): $O(V D \log k + k^2 (V + D))$
2. **Sparse SVD** (PROPACK, ARPACK): sparsity 활용 → $O(\text{nnz} \cdot k)$
3. **Stochastic methods**: Word2Vec 의 mini-batch SGD — 효율적 alternative
4. **Distributed SVD** (Spark MLlib, Dask): cluster computing

→ **Word2Vec 의 등장 동기 중 하나**: large corpus 에서 LSA 가 비효율적이므로 stochastic NN 학습으로 대체.

</details>

**문제 2** (심화): TF-IDF 의 IDF 항 $\log(D/df(w))$ 가 PMI 와 정보이론적으로 어떤 관계인가? 두 weighting 이 같은 distributional similarity 결과를 주는가, 다른가?

<details>
<summary>해설</summary>

**TF-IDF**:
$$
tfidf(w, d) = c(w, d) \cdot \log(D/df(w))
$$

**PMI**:
$$
\text{PMI}(w, c) = \log \frac{p(w, c)}{p(w) p(c)} = \log p(w \mid c) - \log p(w)
$$

**관계 유도**:

term-document context: *"context"* = document. 
- $p(w \mid d) = c(w, d) / \lvert d \rvert$ (단어 $w$ 가 문서 $d$ 에서 차지하는 비율)
- $p(w) = \sum_d p(d) p(w \mid d) \approx df(w) / D$ (단어 $w$ 가 등장하는 문서 비율, 단순 가정)
- $p(d) = 1/D$ (uniform prior)

PMI:
$$
\text{PMI}(w, d) = \log \frac{p(w, d)}{p(w) p(d)} = \log \frac{p(w \mid d)}{p(w)} = \log \frac{c(w, d) / \lvert d \rvert}{df(w)/D}
$$

분해:
$$
= \log \frac{D \cdot c(w, d)}{\lvert d \rvert \cdot df(w)} = \underbrace{\log c(w, d)}_{\sim TF} + \underbrace{\log(D/df(w))}_{=IDF} - \log \lvert d \rvert
$$

**결론**: TF-IDF ≈ PMI + (length normalization). IDF 가 PMI 의 **document-level marginal correction** 항.

**차이**:
- TF-IDF 는 **multiplication** ($tf \cdot idf$), PMI 는 **addition** ($\log tf + idf$ — log-space)
- TF-IDF 는 raw count 사용, PMI 는 probability ratio
- 정성적으로 비슷한 ranking, 정량적으론 다름

**Levy 2015** (Ch2-04): PPMI + SVD 가 LSA (TF-IDF + SVD) 보다 word similarity 에서 우수 — sliding window context + PMI 가 document context + TF-IDF 보다 더 풍부한 신호.

</details>

**문제 3** (논문 비평): **Deerwester 1990** 은 LSA 가 *"polysemy"* 와 *"synonymy"* 모두 다룬다고 주장. 후속 연구 (Dumais 1995, Landauer 1998) 는 LSA 의 강점·한계를 어떻게 정제했는가? Word2Vec/GloVe 등장 후 LSA 의 위치는?

<details>
<summary>해설</summary>

**Deerwester 1990 의 주장**:
- Synonymy: 동의어 (*car, auto*) 가 latent space 에서 가까움 → 검증됨
- Polysemy: 다의어 (*bank*) 가 *"latent dimension 의 superposition"* → 부분적으로만 해결

**Dumais 1995, Landauer 1998 의 정제**:
- LSA 가 **TOEFL synonym test** 의 인간 평균 (~64.5%) 와 비슷한 정확도 (64.4%) — *"인간 수준의 synonymy 인식"*
- 그러나 **polysemy 분리** 은 못함 — *bank* 의 vector 가 두 의미의 평균
- **WordSim-353** (Finkelstein 2002) 등 평가 셋 등장 → LSA 의 정량 측정

**Landauer & Dumais 1997** *"A Solution to Plato's Problem"*:
- LSA 가 어린이의 어휘 학습 속도 설명 가능 (300 dimension 으로 충분)
- *"빈약한 input 에서 풍부한 의미 학습"* 을 distributional model 로 정당화

**한계 (1990s–2000s 인식)**:
- Bag-of-words → syntactic info 무시
- Document context 만 → narrow 의미적 유사도 X
- Computational cost (full SVD)

**Word2Vec/GloVe 시대 (2013–2015)**:
- Sliding window context 가 document 보다 fine-grained
- SGD-based learning 이 SVD 보다 scalable
- Word arithmetic (king - man + woman = queen) 가 LSA 에선 미약

**Levy 2014, 2015 의 부활**:
- PPMI + SVD 가 SGNS 와 동등 — *"LSA-style 도 잘 됨"*
- Word2Vec 의 magic 이 사실은 implicit matrix factorization
- → LSA 가 "재발견" — distributional embedding 의 기초

**현대 LSA 의 위치**:
- Production: 거의 대체됨 (Word2Vec, BERT)
- Education: distributional embedding 의 first lesson
- Research: matrix factorization 관점의 통합적 이해 — Ch3-05 의 Levy 정리가 그 정점
- Specialized: small corpus, low-resource languages 에서 여전히 효과적

**결론**: LSA 는 distributional hypothesis 의 **첫 실용 구현** — 1990s 의 정점, 2010s 에 Word2Vec 으로 대체된 듯 했으나 Levy 정리로 *"본질적으로 같은 것의 다른 형태"* 임이 밝혀짐. 이후 LSA 의 통찰 (matrix factorization, low-rank approximation) 이 modern embedding 의 통합적 이해에 기여.

</details>

---

<div align="center">

[◀ 이전](./01-distributional-hypothesis.md) | [📚 README](../README.md) | [다음 ▶](./03-pmi-ppmi.md)

</div>
