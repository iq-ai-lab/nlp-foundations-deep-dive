# 01. Intrinsic Evaluation — Analogy · Similarity

## 🎯 핵심 질문

- **Intrinsic evaluation** — embedding 자체의 quality 를 측정 — 가 무엇이고 extrinsic 와 어떻게 다른가?
- **Word similarity** benchmarks (WordSim-353, SimLex-999, MEN) 의 구성과 metric (Spearman/Pearson correlation) 의 의미?
- **Analogy task** (Google 19,544 questions, BATS) — 3CosAdd vs 3CosMul 의 정확한 method?
- 왜 *"WordSim 의 high correlation 이 downstream task quality 를 보장 X"* — intrinsic vs extrinsic 의 gap?
- Modern era 에서 contextual embedding (BERT) 의 intrinsic eval 의 어려움 — *"context-free metric 의 limit"*?

---

## 🔍 왜 Intrinsic Evaluation 이 NLP 의 Standard 인가

NLP embedding 의 quality 측정 방법:

**Intrinsic evaluation**:
- Embedding 자체의 properties 측정
- Word similarity, analogy, clustering quality
- Independent of downstream task
- 빠르고 standardized

**Extrinsic evaluation** (Ch7-02):
- 실제 task (NER, sentiment, QA) 의 performance
- 결정적 metric
- Task-specific, 비싸고 시간 걸림

**둘 다 필요**:
- Intrinsic: 빠른 development, hyperparameter tuning
- Extrinsic: final validation

이 문서는 word similarity 와 analogy 의 구체적 benchmarks, evaluation methods, intrinsic vs extrinsic gap 을 다룹니다.

---

## 📐 수학적 선행 조건

- [Ch3 Word2Vec](../ch3-word2vec/01-skipgram-cbow.md) — embedding 의 cosine similarity
- [Ch4 GloVe](../ch4-glove/04-vector-arithmetic.md) — vector arithmetic, 3CosAdd
- **Statistics**: Pearson, Spearman correlation
- (선택) Information retrieval — ranking metrics

---

## 📖 직관적 이해

### Word Similarity Task

human-annotated similarity scores 를 model 의 cosine similarity 와 비교:

**WordSim-353** (Finkelstein 2002): 353 word pairs, human rated 0-10:
| pair | human score |
|------|-------------|
| tiger - cat | 7.35 |
| money - bank | 8.50 |
| computer - keyboard | 7.62 |
| cup - drink | 7.25 |
| canyon - landscape | 6.10 |
| food - cup | 5.00 |

Model evaluation: $\cos(\vec{w_1}, \vec{w_2})$ ranking 과 human scores ranking 의 **Spearman correlation**.

### Analogy Task

*"a is to b as c is to ?"* 의 4번째 단어 예측.

Google analogy (Mikolov 2013): 19,544 questions:
- Semantic (8,869): king-queen, paris-france, etc.
- Syntactic (10,675): walk-walking, big-bigger, etc.

Method (3CosAdd):
$$
d^* = \arg\max_{d \neq a, b, c} \cos(\vec{d}, \vec{b} - \vec{a} + \vec{c})
$$

Accuracy: 정답률.

### 그림: Intrinsic Evaluation Pipeline

```
Embedding (Word2Vec, GloVe, FastText) 학습
    ↓
WordSim-353:
    pair → cos(v1, v2) → rank
    human scores → rank
    Spearman correlation

Google Analogy:
    (a, b, c) → 3CosAdd → predict d
    accuracy

Pros: 빠름, standardized
Cons: 표면적, downstream 과 differ 가능
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Word Similarity Datasets

**WordSim-353** (Finkelstein 2002):
- 353 English word pairs
- Human annotators (16) 이 0-10 점수
- 평균 점수가 ground truth
- categories: similarity vs relatedness 부분 분리 (Agirre 2009)

**SimLex-999** (Hill 2015):
- 999 pairs, **strictly similarity** (not relatedness)
- e.g., (sad, happy) — antonyms but related → low SimLex score (1.5)
- 더 엄격한 benchmark

**MEN** (Bruni 2014):
- 3000 pairs
- Crowdsourced from corpus + Flickr tags

**Rare Word (RW)** (Luong 2013):
- 2034 pairs of rare words
- → FastText 등 subword model 에 favorable

### 정의 1.2 — Spearman Rank Correlation

**Pearson** correlation:
$$
\rho_{\text{Pearson}} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sqrt{\sum (x_i - \bar{x})^2 \cdot \sum (y_i - \bar{y})^2}}
$$

→ linear correlation, scale-sensitive.

**Spearman** correlation:
$$
\rho_{\text{Spearman}} = \rho_{\text{Pearson}}(\text{rank}(x), \text{rank}(y))
$$

→ rank correlation, scale-invariant.

WordSim 등 evaluation 에선 **Spearman** 표준 (model 의 cosine sim 과 human score 의 absolute scale 다름).

### 정의 1.3 — Analogy Task Evaluation

**Google analogy** (Mikolov 2013b):
- 19,544 questions
- 14 categories (5 semantic + 9 syntactic)
- e.g., capital-common, family, opposite, ...

**BATS** (Gladkova 2016):
- Larger, more diverse (40 categories)
- Includes morphological, lexicographic, encyclopedic, semantic

**Method 1 — 3CosAdd**:
$$
d^* = \arg\max_{d \neq a, b, c} \cos(\vec{d}, \vec{b} - \vec{a} + \vec{c})
$$

**Method 2 — 3CosMul** (Levy & Goldberg 2014b):
$$
d^* = \arg\max_d \frac{\cos(\vec{d}, \vec{b}) \cos(\vec{d}, \vec{c})}{\cos(\vec{d}, \vec{a}) + \epsilon}
$$

3CosMul 이 약간 더 정확 (one dominant vector 의 영향 균형).

**Accuracy**: 정답률 (top-1).

### 정의 1.4 — Categorization Tasks

**Concept categorization** (Battig 1969):
- 56 concepts, 10 categories (animal, fruit, vegetable, ...)
- Embedding 의 clustering quality (purity, NMI)

**Outlier detection**:
- Set of words: 5 from same category + 1 outlier
- Embedding 의 average cosine 으로 outlier 식별

### 정의 1.5 — Modern Benchmarks

**SimVerb-3500** (Gerz 2016): verb similarity, more diverse.

**HyperLex** (Vulic 2017): hypernym vs hyponym (cat ⊂ animal).

**RG-65, MC-30**: smaller, classic benchmarks.

---

## 🔬 정리와 증명

### 정리 1.1 (WordSim 의 Limit)

WordSim-353 같은 small dataset 의 high correlation 이:
- ✅ Embedding 의 *"distributional similarity"* 의 quality 측정
- ❌ All NLP tasks 의 quality 보장 X (extrinsic 와 differ)

**Empirical**: Schnabel 2015 *"Evaluation methods for unsupervised word embeddings"*:
- WordSim correlation 과 NER F1 의 correlation 이 not strong
- → intrinsic 만으로 model 선택 위험

### 정리 1.2 (Analogy 의 Linear Structure 가정)

Vector arithmetic *king - man + woman = queen* 가 작동하려면:
- Embedding 이 linear structure 를 가짐
- *"gender"* axis 가 vector difference 로 표현
- (Ch4-04 의 GloVe 정당화)

→ analogy 가 *"linear emergent structure"* 의 evidence.

### 정리 1.3 (Static Embedding 의 Intrinsic Eval Validity)

Word2Vec, GloVe, FastText 같은 static embedding:
- ✅ Intrinsic eval 의 명확한 mapping (single vector per word)
- ❌ Polysemy 처리 X — *bank* (river/money) 의 single vector

→ intrinsic eval 이 *"average over senses"* — limited interpretability.

### 정리 1.4 (Contextual Embedding 의 Intrinsic Eval 어려움)

BERT, GPT 같은 contextual embedding:
- 같은 word 도 context 마다 다른 vector
- → *"single vector per word"* 의 가정 무너짐

**해결책**:
- Average over multiple contexts (anisotropy 의 영향)
- Specific context 에서 evaluation (e.g., *"bank"* in fixed sentence)
- → intrinsic eval 의 partial 가능

---

## 💻 Python 구현 검증

### 실험 1 — Pretrained GloVe 로 WordSim 평가

```python
# pip install gensim
from gensim.models import KeyedVectors
import numpy as np
from scipy.stats import spearmanr

# Load pretrained GloVe (가상 path)
# wv = KeyedVectors.load_word2vec_format('glove.6B.100d.txt', binary=False)

# 가상 evaluation
def evaluate_word_similarity(model_wv, dataset_path):
    """dataset_path: file with 'word1 word2 score' lines."""
    pairs = []
    with open(dataset_path, 'r') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 3:
                w1, w2, score = parts[0], parts[1], float(parts[2])
                pairs.append((w1, w2, score))
    
    pred_scores = []
    true_scores = []
    not_found = 0
    for w1, w2, score in pairs:
        if w1 in model_wv and w2 in model_wv:
            v1 = model_wv[w1]
            v2 = model_wv[w2]
            cos_sim = v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
            pred_scores.append(cos_sim)
            true_scores.append(score)
        else:
            not_found += 1
    
    rho, p_value = spearmanr(pred_scores, true_scores)
    print(f'Pairs: {len(pred_scores)}, Not found: {not_found}')
    print(f'Spearman ρ = {rho:.4f}, p = {p_value:.4e}')
    return rho

# evaluate_word_similarity(wv, 'wordsim353.txt')
# Expected: GloVe 100d ≈ 0.50, GloVe 300d ≈ 0.66
```

### 실험 2 — Google Analogy 평가

```python
def evaluate_analogy(model_wv, analogy_path, method='3cosadd'):
    """analogy_path: file with '4 words per line' (a b c d)."""
    correct = 0
    total = 0
    with open(analogy_path, 'r') as f:
        for line in f:
            parts = line.lower().split()
            if len(parts) != 4: continue
            a, b, c, d_true = parts
            
            if all(w in model_wv for w in [a, b, c, d_true]):
                v_a, v_b, v_c = model_wv[a], model_wv[b], model_wv[c]
                
                if method == '3cosadd':
                    target = v_b - v_a + v_c
                    sims = {}
                    for w in model_wv.key_to_index:
                        if w in {a, b, c}: continue
                        v_w = model_wv[w]
                        sims[w] = v_w @ target / (np.linalg.norm(v_w) * np.linalg.norm(target) + 1e-10)
                    d_pred = max(sims, key=sims.get)
                
                if d_pred == d_true:
                    correct += 1
                total += 1
                
                if total >= 100: break  # subset for speed
    
    print(f'Analogy accuracy: {correct}/{total} = {correct/total:.2%}')
    return correct / total

# evaluate_analogy(wv, 'google_analogy.txt')
# Expected: GloVe 300d ≈ 70-75% on Google
```

### 실험 3 — 3CosAdd vs 3CosMul

```python
def analogy_3cosmul(a, b, c, model_wv, top_k=5, eps=0.001):
    if not all(w in model_wv for w in [a, b, c]): return []
    v_a, v_b, v_c = model_wv[a], model_wv[b], model_wv[c]
    
    def normalize(v):
        return v / (np.linalg.norm(v) + 1e-10)
    
    sims = {}
    for w in model_wv.key_to_index:
        if w in {a, b, c}: continue
        v_w = normalize(model_wv[w])
        # Cosine similarities (already normalized)
        cos_b = v_w @ normalize(v_b)
        cos_c = v_w @ normalize(v_c)
        cos_a = v_w @ normalize(v_a)
        sims[w] = (cos_b * cos_c) / (cos_a + eps)
    
    return sorted(sims, key=sims.get, reverse=True)[:top_k]

# Compare
test_analogies = [
    ('man', 'king', 'woman'),       # → queen
    ('paris', 'france', 'rome'),     # → italy
    ('walking', 'walked', 'running'), # → ran
]

# 가상 비교
print(f'3CosAdd vs 3CosMul accuracy 차이:')
print(f'  Mikolov 2013: 3CosAdd = 67%')
print(f'  Levy & Goldberg 2014b: 3CosMul = 70%')
# 보통 3CosMul 이 약간 우수
```

### 실험 4 — Spearman 의 위치

```python
def compute_spearman_demo():
    """Spearman vs Pearson 비교."""
    # Linear data
    x_lin = np.array([1, 2, 3, 4, 5])
    y_lin = np.array([2, 4, 6, 8, 10])
    
    # Non-linear monotonic
    x_nl = np.array([1, 2, 3, 4, 5])
    y_nl = np.array([1, 4, 9, 16, 25])  # quadratic
    
    from scipy.stats import pearsonr, spearmanr
    print(f'Linear: Pearson = {pearsonr(x_lin, y_lin)[0]:.3f}, Spearman = {spearmanr(x_lin, y_lin)[0]:.3f}')
    print(f'Quadratic: Pearson = {pearsonr(x_nl, y_nl)[0]:.3f}, Spearman = {spearmanr(x_nl, y_nl)[0]:.3f}')
    # Linear: 둘 다 1.0
    # Quadratic: Pearson < 1, Spearman = 1 (rank 보존)

compute_spearman_demo()
```

---

## 🔗 실전 활용

### 1. Embedding 비교

새 embedding 학습 시 standard intrinsic benchmarks 로 baseline 비교:
- WordSim-353: 일반적
- SimLex-999: 더 엄격 (similarity vs relatedness)
- Google analogy: linear structure 검증

### 2. Hyperparameter Tuning

window size, dim, negative samples 등 hyperparameter 의 효과를 빠르게 측정.

### 3. Cross-method 비교

Word2Vec vs GloVe vs FastText 의 같은 corpus 학습 후 intrinsic 비교.

### 4. Bias Detection

Bolukbasi 2016: WordSim 의 gender bias 측정 — *"man : programmer :: woman : homemaker"* 같은 stereotype.

### 5. Modern era 의 intrinsic eval

- BERT/GPT: anisotropy 처리 후 평가 (Ethayarajh 2019)
- STS-B (sentence similarity): sentence embedding 평가
- BERT-flow, sentence-BERT 등의 baseline

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| WordSim-353 의 small size | 통계적 noise 큼 — bootstrapping CI |
| Human annotation 의 subjectivity | inter-annotator agreement 제한 |
| Single vector per word | polysemy 처리 X |
| English-only datasets | 다언어 evaluation 부족 — 다언어 WordSim |
| Static method assumption | contextual embedding 의 limit |
| Intrinsic ≠ Extrinsic | downstream task 별 검증 필요 |

---

## 📌 핵심 정리

| Benchmark | Pairs/Questions | Type | Notable |
|-----------|-----------------|------|---------|
| WordSim-353 | 353 | Similarity | Classic baseline |
| SimLex-999 | 999 | Similarity (strict) | Antonym distinguish |
| MEN | 3,000 | Similarity | Larger |
| RW | 2,034 | Rare words | Subword advantage |
| Google Analogy | 19,544 | Analogy | Semantic + Syntactic |
| BATS | 99,200 | Analogy (40 categories) | More diverse |

**Methods**:
- Word similarity: cosine + Spearman correlation
- Analogy: 3CosAdd 또는 3CosMul, accuracy

**Intrinsic evaluation 의 limit**: extrinsic 와 differ 가능 → 두 evaluation 모두 필요.

---

## 🤔 생각해볼 문제

**문제 1** (기초): WordSim-353 vs SimLex-999 의 결정적 차이는? *"happy - sad"* 가 두 dataset 에서 어떻게 다른 score 받는가?

<details>
<summary>해설</summary>

**WordSim-353** (Finkelstein 2002):
- *"similarity OR relatedness"* 의 mixed
- *"happy"* 와 *"sad"* 가 antonyms 이지만 둘 다 *emotions* — related
- → score 가 medium-high (e.g., 4-5)

**SimLex-999** (Hill 2015):
- *"strict similarity only"*
- *"happy"* 와 *"sad"* 가 의미적으로 다름 (positive vs negative emotion)
- → low score (e.g., 1.5)

**Why distinguish?**

distributional similarity (corpus statistics) 가:
- *related* word 도 비슷한 contexts 에 등장 (둘 다 emotion contexts)
- → distributional similarity 가 *related* 에 strong

**Empirical evidence**:

embedding 의 SimLex-999 점수가 WordSim-353 보다 보통 낮음:
- GloVe 300d on WordSim: ρ ≈ 0.66
- GloVe 300d on SimLex: ρ ≈ 0.40

→ *related* 와 *strict similarity* 의 distributional 학습 어려움 차이.

**의의**:

- Distributional embedding 의 *"natural"* signal = relatedness
- True similarity (synonymy) 는 더 어려움
- → SimLex 가 더 demanding benchmark

**Modern 처리**:

- BERT contextual: SimLex 점수 향상
- Specialized methods (counter-fitting, retrofitting): synonymy 향상
- → 다양한 *"similarity"* 의 nuanced 처리

**Lesson**:

- Benchmark 의 specific definition 이 model 의 strength/weakness 노출
- *"similarity"* 의 multiple meanings 의 awareness 필요

</details>

**문제 2** (심화): 3CosMul (Levy & Goldberg 2014b) 가 3CosAdd 보다 나은 이유 — *"single vector dominance"* 의 mechanism?

<details>
<summary>해설</summary>

**3CosAdd**:
$$
\arg\max_d \cos(\vec{d}, \vec{b} - \vec{a} + \vec{c})
$$

**Problem**: $\vec{b} - \vec{a} + \vec{c}$ 의 magnitude 가 single vector 에 dominated 가능.

**예**: *"man : king :: woman : ?"*
- $\vec{king}$ 의 norm 이 매우 크면 — $\vec{king} - \vec{man} + \vec{woman}$ 이 거의 $\vec{king}$ 방향
- → 정답 *queen* 대신 *king* 자체가 top — single vector dominance

**3CosMul** 의 multiplicative form:
$$
\arg\max_d \frac{\cos(\vec{d}, \vec{b}) \cdot \cos(\vec{d}, \vec{c})}{\cos(\vec{d}, \vec{a}) + \epsilon}
$$

각 cosine 이 (-1, 1] 의 범위 — 한 term 의 dominance 어려움. 곱셈 으로 *"전체 condition 만족"* 의 d 를 찾음.

**효과**:
- $d$ 가 *"$b$ 와 비슷 AND $c$ 와 비슷 AND $a$ 와 다름"* 모두 만족해야 high score
- Single vector 의 dominance 회피

**Empirical (Levy & Goldberg 2014b)**:

- Google analogy:
  - 3CosAdd: 70%
  - 3CosMul: 73%
- Improvement: 3% (consistent across categories)

**Theoretical justification**:

Levy & Goldberg 의 derivation:
- 3CosAdd ≈ Pearson correlation 형태
- 3CosMul ≈ partial correlation
- Multiplicative form 이 more nuanced

**Limit**:

- 두 method 모두 imperfect
- Modern 실패 cases (irregular forms, complex relations) 에 둘 다 어려움
- → contextual embedding (BERT) 이 더 robust

**Modern era**:

- LLM (GPT, Claude) 의 in-context analogy
- Vector arithmetic 의 explicit 사용보다 prompting
- → analogy 의 새 paradigm

**결론**:

- 3CosMul 이 *"3CosAdd 의 marginal improvement"*
- Single vector dominance 회피의 mathematical insight
- 그러나 fundamental 한계 (linear structure 의 가정) 동일

</details>

**문제 3** (논문 비평): Schnabel 2015 가 *"intrinsic eval 의 high correlation 이 extrinsic task quality 보장 X"* 를 보고. 그렇다면 intrinsic eval 의 의미는 무엇인가? Modern era 에서 여전히 사용되는 이유?

<details>
<summary>해설</summary>

**Schnabel 2015 의 발견**:

- 다양한 embedding 을 다양한 intrinsic + extrinsic benchmarks 에서 비교
- WordSim correlation 과 NER F1 의 correlation 이 weak
- → intrinsic 우수 ≠ extrinsic 우수

**그러나 intrinsic eval 가 still useful**:

**(1) Quick development cycle**:
- Embedding 학습 후 즉시 평가 가능
- Hyperparameter search 의 ROI
- Extrinsic 은 task 별 model + training 필요

**(2) Standardization**:
- WordSim-353, Google analogy 가 universal benchmarks
- Cross-paper 비교 가능
- Reproducibility

**(3) Property-specific testing**:
- Word similarity: distributional quality
- Analogy: linear structure
- Bias detection: ethical evaluation
- → specific aspects 의 isolation

**(4) Model debugging**:
- Embedding 의 quality issues 발견
- Vocabulary coverage, OOV handling

**Limit**:

- Final model selection 에 unreliable
- Multiple intrinsic 의 ensemble 권장
- Extrinsic 으로 validate

**Modern era 의 evolution**:

**Static embedding era (2013-2018)**:
- Intrinsic eval 의 dominance
- WordSim, analogy 가 standard

**Contextual era (2018+)**:
- Static intrinsic 의 limit (BERT 의 single vector 어려움)
- Specific contextual benchmarks: STS-B, SentEval
- Probing tasks: BERTology

**LLM era (2020+)**:
- Intrinsic 의 partial 적용
- *"Internal representation"* 의 probing
- Activation analysis (mechanistic interpretability)

**현재 standard**:

- 새 embedding 발표: WordSim + analogy + STS-B + downstream
- LLM 발표: GLUE, SuperGLUE, MMLU + 기타 benchmarks
- Multi-faceted evaluation

**Lessons from Schnabel 2015**:

1. **Single benchmark 의 위험**: bias 가능
2. **Multi-faceted evaluation 의 필요**: intrinsic + extrinsic
3. **Property isolation 의 가치**: 어떤 quality 가 어디 측정되는지 명확

**Modern recommendations**:

- **Quick iteration**: intrinsic
- **Final validation**: extrinsic
- **Property analysis**: probing tasks
- **Production**: real-world A/B testing

**결론**:

- Intrinsic eval 의 *"quick + standardized + property-specific"* 의 가치
- Final decision 에 unreliable, 그러나 development 의 essential tool
- Modern era 에서도 prominent role
- *"Multiple complementary evaluations"* 의 ML 의 standard practice

**Open question**:

- LLM 의 *"intrinsic eval"* 가 무엇인가? (representation analysis, attention patterns, ...)
- Multi-modal 의 evaluation? (vision-language alignment)
- Fairness, bias 의 standardized intrinsic?

→ NLP evaluation 의 active research area.

</details>

---

<div align="center">

[◀ 이전](../ch6-fasttext/04-charcnn-elmo-bridge.md) | [📚 README](../README.md) | [다음 ▶](./02-extrinsic-evaluation.md)

</div>
