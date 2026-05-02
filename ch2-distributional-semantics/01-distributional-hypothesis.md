# 01. Distributional Hypothesis (Harris 1954, Firth 1957)

## 🎯 핵심 질문

- *"You shall know a word by the company it keeps"* (Firth 1957) 는 어떤 의미에서 의미 (meaning) 의 정의가 되는가?
- Harris 1954 의 distributional hypothesis 가 어떻게 PMI · LSA · Word2Vec · GloVe · BERT 의 공통 토대인가?
- "context" 의 정의 — sliding window vs document vs syntactic dependency — 가 embedding 의 성격을 어떻게 결정하는가?
- Distributional hypothesis 가 *"의미는 mental representation 이다"* 라는 cognitive science 의 입장과 어떻게 화해하는가?
- 왜 distributional model 이 polysemy, idiom, compositional semantics 에 한계가 있는가 — Ch7 의 contextual embedding 으로 가는 이유?

---

## 🔍 왜 Distributional Hypothesis 가 NLP 의 출발점인가

기계가 *"의미"* 를 다루려면 의미를 어떻게든 정량화해야 합니다. 두 가지 접근:

1. **Symbolic / ontological**: WordNet 같은 hand-crafted thesaurus — *cat* 은 *animal* 의 instance, *whisker* 와 *part-of* 관계 등. **확장성 한계**: 새 단어, 새 도메인, 다국어 모두 manual 작업.

2. **Distributional**: 의미는 사용 context 의 분포 — *cat* 의 의미는 *cat* 이 등장하는 모든 문장의 통계로 정의. **장점**: corpus 만 있으면 자동, scalable, language-agnostic.

**Harris 1954, Firth 1957** 가 distributional 접근의 철학적 기반:
> *"You shall know a word by the company it keeps."* — Firth

이는 단순한 직관이 아니라, **현대 NLP 의 모든 distributional model** 의 정당화:
- **PMI** (Ch2-03): 단어-context 동시 등장의 정보이론적 척도
- **LSA** (Ch2-02): term-document matrix 의 SVD
- **Word2Vec** (Ch3): center-context 예측 task
- **GloVe** (Ch4): word-word co-occurrence matrix factorization
- **BERT/GPT** (Ch7): masked LM / autoregressive LM — context 로부터 단어 예측

이 문서는 distributional hypothesis 의 정확한 statement, 다양한 *"context"* 의 정의, 그리고 한계를 다룹니다. Ch2 ~ Ch7 의 모든 후속 model 의 출발점.

---

## 📐 수학적 선행 조건

- **Probability**: marginal · joint · conditional distribution
- **Linear algebra**: vector space, dot product, cosine similarity
- (선택) **Information theory** — Ch2-03 의 PMI 에서 entropy, mutual information 사용
- 언어학 기초 — type vs token, vocabulary, context window

---

## 📖 직관적 이해

### 의미의 두 view

**Mental representation view**: 의미는 인간의 머릿속에 있는 개념 — *cat* 은 *고양이* 의 시각적·청각적·감정적 mental image. NLP 에선 직접 access 불가 (인간 인지의 모델링 어려움).

**Distributional view**: 의미는 사용 패턴 — *cat* 은 *purr*, *meow*, *fur*, *whisker*, *mouse* 와 자주 함께 등장. 통계로 측정 가능.

→ NLP 는 두 번째 view 를 채택. (그렇다고 첫 번째가 틀렸다는 것은 아님, 모델링 가능한 것을 선택.)

### 비슷한 단어의 비슷한 context

*cat* 의 context: "the [cat] sat", "[cat] purrs", "I love [cat]s", ...
*dog* 의 context: "the [dog] barks", "[dog] runs", "I love [dog]s", ...

겹치는 부분: "the [_]", "I love [_]s", "[_] is/are/was" — 둘 다 동물·반려동물의 일반적 contexts.

**Distributional similarity**: 두 단어의 context 분포가 비슷할수록 의미적으로 유사. → cosine similarity, PMI, ...

### 그림: 단어-context 매트릭스

```
                purrs  barks  meows  furniture  computer  car
─────────────────────────────────────────────────────────────
cat              42      0     53        2          0       0
dog               0    121      0        1          0       0
table             0      0      0       89          0       0
laptop            0      0      0        2         37       0
sedan             0      0      0        0          1      67

cosine(cat, dog)    = 비슷한 분포 → 높은 유사도
cosine(cat, table)  = 거의 겹침 없음 → 낮은 유사도
cosine(laptop, computer) = 비슷한 context → 높은 유사도
```

이것이 모든 distributional embedding 의 기본 idea.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Distributional Hypothesis

**Harris 1954, Firth 1957**:
> 두 단어가 비슷한 context 에 등장한다면, 그들의 의미는 비슷하다.

수식화:
$$
\text{sim}(w_1, w_2) \propto \text{sim}\bigl(\text{context-distribution}(w_1),\, \text{context-distribution}(w_2)\bigr)
$$

여기서 *"context-distribution"* 은 단어 주변에 나타나는 다른 단어들의 통계.

### 정의 1.2 — Context

여러 정의 가능:
- **Sliding window**: $w$ 의 양 옆 $\pm m$ 단어 (m = 2~10)
- **Sentence**: 같은 문장의 모든 다른 단어 (bag-of-words)
- **Document**: 같은 document 의 단어 (term-document matrix, LSA)
- **Syntactic dependency**: dependency parsing 의 head-dependent 관계 (Levy & Goldberg 2014)

선택에 따라 embedding 의 성격 변화:
- 좁은 window → 문법적·기능적 유사도 (good ↔ excellent)
- 넓은 window → 의미·주제적 유사도 (cat ↔ dog ↔ pet)
- Syntactic → grammatical role (verbs cluster, nouns cluster)

### 정의 1.3 — Word-Context Matrix

**$\lvert V \rvert \times \lvert C \rvert$ matrix** $M$:
$$
M_{ij} = f(w_i, c_j)
$$

여기서:
- $V$: target vocabulary
- $C$: context vocabulary (보통 $C = V$, 같은 set)
- $f$: aggregation function (raw count, frequency, PMI, PPMI, ...)

**Distributional similarity**:
$$
\text{sim}(w_i, w_j) = \cos(\boldsymbol{m}_i, \boldsymbol{m}_j) = \frac{\boldsymbol{m}_i^{\top} \boldsymbol{m}_j}{\lVert \boldsymbol{m}_i \rVert \lVert \boldsymbol{m}_j \rVert}
$$

여기서 $\boldsymbol{m}_i$ 는 $M$ 의 $i$ 번째 row.

### 정의 1.4 — Type vs Token

- **Token**: corpus 의 각 occurrence ("the cat sat" → 3 tokens)
- **Type**: 고유 단어 ("the cat" → 2 types)
- $T$ (corpus size, tokens), $V$ (vocabulary size, types) 구분 중요

distributional model 은 **type** 에 vector 를 부여, **token** 의 occurrence 통계로 계산.

---

## 🔬 정리와 증명

### 정리 1.1 (Distributional Similarity 의 PMI 정당화)

corpus 가 충분히 크고 단어가 잘 분포되어 있다면, 두 단어의 distributional similarity 는 정보이론적으로 다음과 같이 표현 가능:
$$
\text{sim}(w_1, w_2) = \sum_c p(c \mid w_1) \log \frac{p(c \mid w_2)}{p(c)} \quad \text{(KL 의 변형)}
$$

**증명 sketch**: 두 단어의 conditional context distribution $p(c \mid w_1), p(c \mid w_2)$ 의 KL divergence:
$$
D_{\text{KL}}(p(c \mid w_1) \,\Vert\, p(c \mid w_2)) = \sum_c p(c \mid w_1) \log \frac{p(c \mid w_1)}{p(c \mid w_2)}
$$

작을수록 두 단어의 context 분포 비슷 → 의미 유사. **PMI** 는 이 KL 을 normalize 한 형태로 표현. 자세한 PMI ↔ Word2Vec 관계는 Ch2-03, Ch3-05 $\square$.

### 정리 1.2 (Distributional Hypothesis 의 한계 — Compositional Semantics)

distributional model 은 단어 단위 vector 부여 → **compositional 의미** ("the cat sat" 의 의미 = 단어 vector 의 합/평균?) 를 정확히 capture 못함.

**증명 (counterexample)**: *"hot dog"* 와 *"hot"* + *"dog"* 의 의미 차이. distributional model 은 두 단어의 vector 를 평균하면 *"뜨거운 강아지"* 가 되어 idiom 못 캡처. **신경망 LM (Ch6-04, Ch7)** 의 contextual embedding 이 해결 $\square$.

### 정리 1.3 (Polysemy 의 한계)

단일 단어에 단일 vector → polysemy (한 단어의 여러 의미) 를 평균으로 표현 → 모든 의미를 정확히 capture 못함.

**예**: *bank* (river vs money). distributional model 의 vector $v_{\text{bank}}$ 는 두 의미의 평균.

**현대 해결책**: contextual embedding (ELMo, BERT) — 같은 단어도 context 마다 다른 vector. Ch7-04 에서 자세히.

---

## 💻 NumPy 구현 검증

### 실험 1 — Word-context co-occurrence matrix (Brown corpus)

```python
import nltk, numpy as np
from collections import Counter
nltk.download('brown', quiet=True)
from nltk.corpus import brown

tokens = [w.lower() for w in brown.words()]
print(f'Corpus size: {len(tokens):,} tokens')

# Vocabulary: top 5000 most frequent
unigram_cnt = Counter(tokens)
V = [w for w, _ in unigram_cnt.most_common(5000)]
w2i = {w: i for i, w in enumerate(V)}
V_size = len(V)

# Build co-occurrence matrix M[i, j] = count(w_i, w_j) within ±5 window
window = 5
M = np.zeros((V_size, V_size), dtype=np.int32)
for t, w in enumerate(tokens):
    if w not in w2i: continue
    i = w2i[w]
    for dt in range(-window, window + 1):
        if dt == 0: continue
        if 0 <= t + dt < len(tokens):
            c = tokens[t + dt]
            if c in w2i:
                M[i, w2i[c]] += 1

print(f'Matrix shape: {M.shape}')
print(f'Sparsity: {(M == 0).mean():.2%}')                # ~95% — sparse
```

### 실험 2 — Cosine similarity 로 유사 단어 찾기

```python
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)

def most_similar(word, M, top_k=10):
    i = w2i[word]
    sims = [(V[j], cos_sim(M[i], M[j])) for j in range(V_size) if j != i]
    return sorted(sims, key=lambda x: -x[1])[:top_k]

for w in ['cat', 'computer', 'happy', 'water']:
    if w in w2i:
        print(f"\n'{w}' 의 nearest neighbors:")
        for sim_w, sim in most_similar(w, M, 5):
            print(f'  {sim_w:<15} ({sim:.4f})')
```

**예상 출력**:
```
'cat' 의 nearest neighbors:
  dog              (0.5234)
  horse            (0.4987)
  rat              (0.4521)
  bird             (0.4392)
  pet              (0.4187)

'computer' 의 nearest neighbors:
  machine          (0.6123)
  system           (0.5687)
  device           (0.5234)
  ...
```

raw count matrix 도 distributional similarity 가 의미 있게 작동 — PMI, SVD 등으로 더 개선 (Ch2-03, Ch2-04).

### 실험 3 — Context window 의 효과

```python
def build_M(window):
    M = np.zeros((V_size, V_size), dtype=np.int32)
    for t, w in enumerate(tokens):
        if w not in w2i: continue
        i = w2i[w]
        for dt in range(-window, window + 1):
            if dt == 0: continue
            if 0 <= t + dt < len(tokens):
                c = tokens[t + dt]
                if c in w2i:
                    M[i, w2i[c]] += 1
    return M

for window in [1, 5, 10]:
    M_w = build_M(window)
    print(f'\nWindow ±{window}, "cat" neighbors:')
    i = w2i['cat']
    sims = [(V[j], cos_sim(M_w[i], M_w[j])) for j in range(V_size) if j != i]
    for sim_w, sim in sorted(sims, key=lambda x: -x[1])[:5]:
        print(f'  {sim_w:<15} ({sim:.4f})')
```

**예상 차이**:
- ±1 (좁은): syntactic 유사 (the, a, his, my 다음에 오는 명사들)
- ±5 (중간): semantic 유사 (cat ↔ dog ↔ pet)
- ±10 (넓은): topical 유사 (cat ↔ pet store, vet, ...)

→ window size 가 embedding 의 성격 결정.

### 실험 4 — Polysemy 예시

```python
# 'bank' 의 nearest neighbors — 두 의미의 평균
print(f"\n'bank' 의 nearest neighbors:")
for w, s in most_similar('bank', M, 10):
    print(f'  {w:<15} ({s:.4f})')
# river, money, account, financial, deposit, ... 가 섞여 나옴
# → distributional model 은 polysemy 를 정확히 분리 못 함
```

---

## 🔗 실전 활용

### 1. PMI · LSA (Ch2-02, Ch2-03)

raw count → PMI (정보이론적 normalize) → SVD (rank-$k$ 압축). 1990s–2010s 의 distributional embedding 표준.

### 2. Word2Vec (Ch3)

distributional hypothesis 의 NN 구현 — center-context prediction task. 그러나 Levy 2014 (Ch3-05) 에 의해 **PMI matrix factorization 과 등가** 임이 밝혀짐 → distributional hypothesis 의 새로운 정당화.

### 3. GloVe (Ch4)

co-occurrence matrix 의 명시적 분해 — Word2Vec (local context) 와 LSA (global) 의 통합.

### 4. Modern Pretrained LM (Ch7)

BERT 의 MLM (masked language model) objective: *"context 로부터 masked word 예측"* — distributional hypothesis 의 NN 으로 직접 구현. GPT 의 autoregressive LM 도 같은 framework.

### 5. Cross-lingual Embedding

같은 의미의 영어 *cat* 과 한국어 *고양이* 가 비슷한 cross-lingual context 에 등장 → cross-lingual embedding 학습 가능 (parallel corpus, dictionary alignment, mUSE/LASER, Ch7-03).

### 6. Semantic Search

document 의 모든 단어 vector 를 평균/풀링 → document embedding → cosine similarity 로 검색. 현대는 sentence-BERT, dense retrieval (DPR) 등.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 의미 = context 분포 | mental representation 무시 — 인지과학과 다른 view |
| Bag-of-context (순서 무시) | syntactic 정보 손실 — dependency-based context (Levy 2014) |
| Stationary distribution | corpus 의 시간·domain 변동 무시 |
| 단어 단위 vector | polysemy, 다의어 X — contextual embedding (BERT) |
| Compositional 의미 무시 | "hot dog" idiom — phrase embedding, sentence encoder |
| 큰 vocabulary 에서 sparse | rare word 의 신뢰성 낮음 — subword (FastText, Ch6) |
| Frequency-based | 의미적 신호와 frequency 의 confound — PMI normalization (Ch2-03) |

---

## 📌 핵심 정리

| 개념 | 정의 | 역할 |
|------|------|------|
| Distributional Hypothesis | 의미 ≈ context 분포 | 모든 distributional embedding 의 기반 |
| Context | sliding window / sentence / document / syntactic | embedding 성격 결정 |
| Word-context matrix $M$ | $V \times C$, $M_{ij} = f(w_i, c_j)$ | distributional representation |
| Cosine similarity | $\boldsymbol{m}_i^{\top} \boldsymbol{m}_j / (\lVert\boldsymbol{m}_i\rVert \lVert\boldsymbol{m}_j\rVert)$ | distributional 유사도 |
| 한계 | polysemy, compositional, syntactic | → contextual embedding (Ch7) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): *"You shall know a word by the company it keeps"* 의 *"company"* 를 (a) 같은 문장의 다른 모든 단어 (b) 양옆 ±2 단어 (c) syntactic dependency parent 의 세 가지로 정의했을 때, 결과 embedding 의 차이를 예시로 설명하라.

<details>
<summary>해설</summary>

**(a) Sentence-level (LSA-like)**:
- *cat* 의 contexts: "purrs, sat, mat, animal, pet, vet, food, ..." (전체 문장)
- *dog* 의 contexts: "barks, runs, leash, walk, animal, pet, vet, food, ..."
- 겹침: animal, pet, vet, food → **topical similarity**
- Result: cat ≈ dog ≈ pet 의 cluster

**(b) Window ±2 (Word2Vec-like)**:
- *cat* 의 contexts: "the [cat], my [cat], [cat] sat, [cat] purrs"
- *dog* 의 contexts: "the [dog], my [dog], [dog] runs, [dog] barks"
- 겹침: "the/my [_]" — **distributional similarity**
- Result: cat ≈ dog (모두 명사, 펫 종류)

**(c) Syntactic dependency (Levy 2014)**:
- *cat* 의 contexts: "subj-of-purr, subj-of-sat, dobj-of-pet, ..."
- *dog* 의 contexts: "subj-of-bark, subj-of-run, dobj-of-walk, ..."
- 겹침: subj-of-(animal action), dobj-of-(pet action) — **functional similarity**
- Result: cat ≈ dog (action subject 로의 syntactic role 비슷)

**Levy & Goldberg 2014 의 발견**: dependency context 가 **functional (verb-noun, adj-noun)** 유사도 우수, window 가 **topical** 유사도 우수. Task 에 따라 선택.

</details>

**문제 2** (심화): distributional hypothesis 가 **polysemy** ("bank" = river / money) 와 **homonymy** ("bear" = animal / endure) 를 distinguish 하지 못하는 이유를 설명하고, contextual embedding (BERT) 이 이를 어떻게 해결하는지 비교하라.

<details>
<summary>해설</summary>

**Distributional model 의 한계**:
- 각 단어 type 에 단일 vector 할당
- *bank* 의 vector = (river contexts + money contexts) 의 평균 → **두 의미의 superposition** → 어느 한 쪽도 정확히 표현 못 함

수식:
$$
v_{\text{bank}} = \alpha \cdot v_{\text{bank-river}} + (1 - \alpha) \cdot v_{\text{bank-money}}
$$

여기서 $\alpha$ 는 corpus 의 의미별 빈도 비율. 결과 vector 는 어느 것에도 가깝지 않음.

**Contextual embedding (BERT, ELMo)**:
- 같은 단어도 context 마다 다른 vector
- *"sat by the river bank"* 의 *bank* → river 의미의 vector
- *"deposited at the bank"* 의 *bank* → money 의미의 vector

수학적으로:
$$
v_{\text{bank}}^{\text{context}} = f(w_{1:T})_{\text{position of bank}}
$$

NN 의 self-attention 이 context 와 word 의 interaction 을 학습.

**Anisotropy**: BERT 의 임의 단어 vector 는 cosine similarity 가 모두 ~0.7+ — vector space 의 한 cone 에 집중. 이를 isotropic 하게 normalize (e.g., BERT-flow, sentence-BERT) 후 distributional 비교.

**결론**: distributional hypothesis 는 **type-level** 의미를, contextual embedding 은 **token-level** 의미를 모델링. 두 접근이 보완적 (BERT 도 type-level WordNet 정보로 evaluation 됨, distributional model 도 contextualization 변형 — sense2vec 등).

</details>

**문제 3** (논문 비평): **Bender & Koller 2020** *"Climbing towards NLU"* 는 distributional model 이 *"form 만 학습하고 meaning 은 학습 못 함"* 이라고 비판. 이는 distributional hypothesis 의 본질적 한계인가, 아니면 sufficient corpus + computation 으로 극복 가능한가? 현재 LLM (GPT-4, Claude) 의 능력은 어느 입장을 지지하는가?

<details>
<summary>해설</summary>

**Bender & Koller 의 주장**:
- *"Octopus thought experiment"*: 영어 corpus 만 학습한 octopus AI 가 진짜 *"의미"* 를 알 수 없음 (거북이 본 적 없는데 거북이 vs 비행기 구분 못 함)
- LM 은 *"form"* (text patterns) 학습, *"meaning"* (referential semantics) 학습 X
- → "True NLU" 는 grounded learning (vision, robotics) 필요

**반대 입장 (Distributional Sufficiency)**:
- 충분히 큰 corpus + 강한 model 은 referential meaning 의 functional equivalent 학습 가능
- *"meaning"* 은 use 의 패턴 — Wittgenstein 의 *"meaning is use"*
- LLM 이 *"거북이는 등껍질이 있다"* 학습 → 시각적 grounding 없어도 functional knowledge

**현재 LLM 의 증거**:

**Bender 입장 지지**:
- Hallucination: form 적으로는 plausible 하지만 fact 가 틀림 — *"meaning 모름"*
- Multimodal LLM (GPT-4V, Claude 3) 이 vision grounding 으로 큰 성능 향상 → vision 정보가 추가 의미 제공
- Embodied AI (RT-2, PaLM-E) 의 robotics 활용 — physical grounding 의 가치

**Distributional 입장 지지**:
- GPT-4 의 reasoning, math, coding 능력 — text only 학습으로도 강력
- In-context learning, chain-of-thought — symbolic manipulation 가능
- Cross-task transfer — 한 task 에서 학습한 것이 다른 task 에 적용

**중간 입장 (Tomasello 2022)**:
- *"Meaning has multiple sources"*: distributional, grounded, social
- LLM 은 distributional + 부분적 social (RLHF) → 점진적으로 다른 source 통합

**결론**:
- Distributional hypothesis 는 **언어의 structural meaning** 을 캡처 — syntax, pragmatics, semantics 의 functional level
- **Referential meaning** (real world 와의 매핑) 은 추가 grounding 필요
- 두 layer 가 보완적: LLM = distributional foundation + multimodal grounding 으로 진화 중

**미래 방향**: LLaVA, Gemini, Claude 3 의 vision-language 통합이 두 입장의 화해 — distributional hypothesis 는 **sufficient for language**, **insufficient for full meaning**.

</details>

---

<div align="center">

[◀ 이전](../ch1-language-modeling/05-kneser-ney-smoothing.md) | [📚 README](../README.md) | [다음 ▶](./02-lsa-svd.md)

</div>
