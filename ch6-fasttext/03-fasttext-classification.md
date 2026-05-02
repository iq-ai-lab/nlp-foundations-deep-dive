# 03. fastText 의 Classification Mode (Joulin 2017)

## 🎯 핵심 질문

- **Joulin et al. 2017** 의 *"Bag of Tricks for Efficient Text Classification"* — 단순한 *"평균 embedding + linear layer"* 가 어떻게 deep model 과 경쟁하는가?
- BoW (bag-of-words) baseline 보다 우수하지만 deep model (CNN, LSTM) 보다 simple — 이 *"middle ground"* 의 ROI?
- N-gram features 의 추가 — *"new york"* 같은 phrase 정보의 capturing?
- Hierarchical softmax 의 classification 활용 — millions of class 처리?
- Modern era 의 *"document classification"* 표준 — sentence-BERT vs FastText 의 trade-off?

---

## 🔍 왜 fastText Classification 이 *"Strong Baseline"* 인가

2016 년 NLP classification 의 standard:
- **Bag-of-words + Logistic Regression**: simple, fast, but ignores word order
- **CNN (Kim 2014)**: better quality, but slower
- **LSTM**: highest quality, slowest

**Joulin et al. 2017** *"Bag of Tricks for Efficient Text Classification"* (EACL 2017):

> *"평균 word embedding + linear layer 의 단순한 model 이 CNN/LSTM 과 비슷한 quality, 속도 100x 우수"*

**핵심 model**:
1. Document → words → word embedding lookup
2. **Average** all word embeddings → document vector
3. Linear layer + softmax → class prediction

**놀라운 결과**:
- Yahoo Answers, Amazon Reviews 등 large dataset 에서 deep model 과 1–2% accuracy 차이
- 100x 빠른 학습 (분 단위)
- production friendly

이 문서는 fastText classification 의 architecture, n-gram features, hierarchical softmax 활용을 다룹니다.

---

## 📐 수학적 선행 조건

- [01. FastText (subword)](./01-fasttext-subword.md) — base architecture
- [Ch3-03 Hierarchical Softmax](../ch3-word2vec/03-hierarchical-softmax.md) — millions of class 처리
- **ML basics**: softmax classification, linear layer, cross-entropy
- (선택) BoW, TF-IDF 의 traditional baselines

---

## 📖 직관적 이해

### Document Classification 의 단순화

input: document = 단어 list $[w_1, w_2, \ldots, w_T]$.
output: class $c \in \{1, \ldots, C\}$.

**fastText**:
1. Word embedding lookup: $\vec{w_i} \in \mathbb{R}^d$
2. Average: $\vec{D} = \frac{1}{T} \sum_i \vec{w_i}$
3. Linear: logits $= W \vec{D} + b$
4. Softmax: $p(c \mid D) = \exp(\text{logit}_c) / \sum_{c'} \exp(\text{logit}_{c'})$

→ **shallow 1-layer NN**.

### 그림: fastText Classification

```
Document: "The movie was fantastic and entertaining."
                │
                ▼ word embedding lookup
[v_the] [v_movie] [v_was] [v_fantastic] [v_and] [v_entertaining]
                │
                ▼ average
              v_doc
                │
                ▼ linear + softmax
        p(positive) = 0.92
        p(negative) = 0.08

Total parameters: V × d + d × C (very small)
Training: 분 단위로 millions of documents
```

### N-gram 의 추가

평균 embedding 의 한계: word order 무시 ("not good" = "good not" → 같은 평균).

**N-gram features**: bigram (또는 trigram) 도 word vocabulary 에 추가:
- *"not good"* → token + bigram `(not, good)` 의 embedding 도 평균에 포함
- → phrase-level information 학습

```python
# Before: ["the", "movie", "was", ...]
# After:  ["the", "movie", "was", ..., "the_movie", "movie_was", ...]
```

→ **simple addition** — embedding lookup 의 token 만 늘림.

---

## ✏️ 엄밀한 정의

### 정의 3.1 — fastText Classification Model

document $D = [w_1, \ldots, w_T]$, vocabulary $V$, classes $\{1, \ldots, C\}$, embedding dim $d$.

**Parameters**:
- $A \in \mathbb{R}^{V \times d}$: word embedding matrix
- $B \in \mathbb{R}^{C \times d}$: classifier weight matrix
- (no bias 또는 simple bias)

**Forward**:
$$
\vec{D} = \frac{1}{T} \sum_{i=1}^T A[w_i, :]
$$
$$
\text{logits} = B \cdot \vec{D}
$$
$$
p(c \mid D) = \frac{\exp(\text{logits}_c)}{\sum_{c'=1}^C \exp(\text{logits}_{c'})}
$$

**Loss** (cross-entropy):
$$
\ell(D, y) = -\log p(y \mid D)
$$

(여기서 $y$ 는 true label.)

### 정의 3.2 — N-gram Features

document tokens 에 bigrams (또는 trigrams) 추가:
$$
\text{tokens}_{\text{augmented}} = \text{words} \cup \{\text{bigram}(w_i, w_{i+1})\}_{i=1}^{T-1}
$$

vocabulary 가 word + bigram → 더 큰 $V$, 그러나 hashed for memory.

### 정의 3.3 — Hash Bucketing for N-grams

word + n-gram vocab 폭발 방지 (Ch6-01 의 hash bucketing 같은 idea):
$$
B \approx 10^7 \quad \text{buckets for n-grams}
$$

n-gram → hash bucket → embedding lookup. Collision 가능하지만 overhead 작음.

### 정의 3.4 — Hierarchical Softmax for Classification

class 수 $C$ 가 클 때 (millions, e.g., language ID with 100+ classes, 또는 product categories):
- Standard softmax: $O(C \cdot d)$ per prediction
- Hierarchical softmax (Ch3-03): $O(\log C \cdot d)$
- → millions of classes 도 fast

Joulin 2017 의 large-scale (Yahoo Answers 의 9 classes, Amazon 의 5 classes 는 작지만) 에서 활용.

### 정의 3.5 — Multi-label Variant

multi-label classification (one document → multiple classes):
$$
p(c \mid D) = \sigma(\text{logits}_c) \quad \text{(sigmoid per class, not softmax)}
$$

각 class 의 binary 결정 → loss 는 binary cross-entropy 의 합.

---

## 🔬 정리와 증명

### 정리 3.1 (fastText 의 Computational Complexity)

per document forward + backward:
- Word embedding lookup: $O(T)$
- Average: $O(T \cdot d)$
- Linear: $O(C \cdot d)$
- Softmax: $O(C)$

**Total**: $O(T \cdot d + C \cdot d)$.

**비교**:
- CNN (Kim 2014): $O(T \cdot d \cdot k \cdot f)$ where $k$ = filter size, $f$ = num filters
- LSTM: $O(T \cdot d^2)$
- BERT: $O(T^2 \cdot d + T \cdot d^2)$

→ **fastText 가 압도적으로 빠름** ($k \cdot f, d, T$ factor 모두 적게).

### 정리 3.2 (Bag-of-Embeddings 의 Information Loss)

평균 aggregation:
$$
\vec{D} = \frac{1}{T} \sum_i \vec{w_i}
$$

→ **위치 정보 없음**, **order 무시**.

**Loss**:
- *"not good"* 와 *"good not"* 의 same vector
- *"man bites dog"* 와 *"dog bites man"* 의 same vector

**부분 보완 — N-gram features**:
- bigram features 추가 → local order 부분 capture
- 그러나 long-range dependency 여전히 X

→ **fundamental trade-off**: speed vs order awareness.

### 정리 3.3 (Empirical 결과의 정리)

Joulin 2017 의 8 datasets (AG News, Sogou News, DBPedia, Yelp, Amazon, ...):

| Dataset | char-CNN | VDCNN | fastText | Δ (fastText - best) |
|---------|----------|-------|----------|---------------------|
| AG News | 91.6 | 91.3 | **92.5** | +0.9 |
| Sogou | 96.3 | 96.8 | **96.8** | tie |
| DBP | 98.7 | 98.7 | **98.6** | -0.1 |
| Yelp P. | 95.4 | 95.7 | **95.7** | tie |
| Yelp F. | 62.1 | 64.7 | **63.9** | -0.8 |
| Yahoo | 71.2 | 73.4 | **72.3** | -1.1 |
| Amazon F. | 59.5 | 63.0 | **60.2** | -2.8 |
| Amazon P. | 94.5 | 95.7 | **94.6** | -1.1 |

→ fastText 가 평균적으로 1–2% 격차 — 그러나 학습 속도 100x 빠름.

→ **ROI 측면에서 매우 강력**.

### 정리 3.4 (N-gram Features 의 효과)

bigram features 추가:
- AG News: 92.5 (no n-gram) → 92.5 (with bigram) — marginal
- Yelp F.: 60.7 (no) → 63.9 (with) — significant
- Amazon F.: 55.8 (no) → 60.2 (with) — significant

→ **task 에 따라 n-gram features 의 효과 큼** (긴 review text 에서 phrase-level info important).

---

## 💻 Python 구현 검증

### 실험 1 — fastText classification 직접 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class FastTextClassifier(nn.Module):
    def __init__(self, V, d, C):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.linear = nn.Linear(d, C)
    
    def forward(self, doc_tokens):
        """doc_tokens: [B, T] (padded)"""
        embs = self.embed(doc_tokens)                    # [B, T, d]
        doc_vec = embs.mean(dim=1)                       # [B, d]
        logits = self.linear(doc_vec)                    # [B, C]
        return logits

# Toy training (simplified)
torch.manual_seed(0)
V, d, C = 1000, 50, 4
model = FastTextClassifier(V, d, C)
opt = torch.optim.SGD(model.parameters(), lr=0.1)

# Random data
n_samples = 1000
docs = torch.randint(0, V, (n_samples, 30))            # [N, T=30]
labels = torch.randint(0, C, (n_samples,))             # [N]

for epoch in range(10):
    logits = model(docs)
    loss = F.cross_entropy(logits, labels)
    opt.zero_grad(); loss.backward(); opt.step()
    acc = (logits.argmax(-1) == labels).float().mean().item()
    print(f'Epoch {epoch}: loss = {loss.item():.4f}, acc = {acc:.3f}')
```

### 실험 2 — N-gram features 의 effect

```python
def get_bigrams(tokens):
    return [(tokens[i], tokens[i+1]) for i in range(len(tokens) - 1)]

def hash_bigram(b, n_buckets=1000000, vocab_size=1000):
    """Hash bigram to bucket above word vocab."""
    return vocab_size + (hash(b) % n_buckets)

# Augmented document
def augment_with_bigrams(tokens):
    bigrams = get_bigrams(tokens)
    bigram_ids = [hash_bigram(b) for b in bigrams]
    return tokens + bigram_ids

# Comparison: with vs without bigrams
sample_doc = ["not", "really", "very", "good"]
sample_ids = [10, 20, 30, 40]   # simulated word IDs
with_bigrams = augment_with_bigrams(sample_ids)
print(f'Without bigrams: {sample_ids}')
print(f'With bigrams:    {with_bigrams}')
# bigrams 가 추가됨 — *"not good"* 의 phrase-level info
```

### 실험 3 — fastText library 사용

```python
# pip install fasttext
import fasttext

# Training
# Format: __label__class text...
training_data = """
__label__pos The movie was wonderful and exciting.
__label__neg This film was boring and terrible.
__label__pos Amazing performance by the actors.
__label__neg Worst movie I have ever seen.
""" * 100

with open('/tmp/train.txt', 'w') as f:
    f.write(training_data)

model = fasttext.train_supervised(
    input='/tmp/train.txt',
    epoch=10, lr=0.1, dim=100, ws=5, minCount=1,
    wordNgrams=2,                          # bigram features
    minn=2, maxn=4,                        # subword n-grams
    loss='softmax'
)

# Predict
print(model.predict("The acting was great"))
print(model.predict("This was a terrible film"))

# Save / load
model.save_model('/tmp/ft_classifier.bin')
```

### 실험 4 — Speed comparison: fastText vs LSTM (가상)

```python
import time

class LSTMClassifier(nn.Module):
    def __init__(self, V, d, C, hidden=128):
        super().__init__()
        self.embed = nn.Embedding(V, d)
        self.lstm = nn.LSTM(d, hidden, batch_first=True)
        self.linear = nn.Linear(hidden, C)
    
    def forward(self, x):
        embs = self.embed(x)
        _, (h, _) = self.lstm(embs)
        return self.linear(h.squeeze(0))

# Speed test
V, d, C = 10000, 100, 10
batch = 256
seq_len = 100

ft_model = FastTextClassifier(V, d, C)
lstm_model = LSTMClassifier(V, d, C)

x = torch.randint(0, V, (batch, seq_len))

start = time.time()
for _ in range(100):
    _ = ft_model(x)
ft_time = time.time() - start

start = time.time()
for _ in range(100):
    _ = lstm_model(x)
lstm_time = time.time() - start

print(f'fastText: {ft_time:.3f}s for 100 batches')
print(f'LSTM:     {lstm_time:.3f}s for 100 batches')
print(f'Speedup:  {lstm_time/ft_time:.1f}x')
# 보통 ~10x 이상 fastText 빠름
```

---

## 🔗 실전 활용

### 1. Spam Detection / Sentiment

email spam, review sentiment 등 — fastText 가 강력한 baseline.
HuggingFace 의 BERT-based model 도 마찬가지로 작동하지만 fastText 가 lighter.

### 2. Language Identification

multilingual document → 언어 분류 (fastText 의 *"language identification"* model).
176 언어 분류, 99%+ accuracy, ms 단위 inference.

### 3. Topic Classification

news article 의 topic (politics, sports, tech, ...) 분류.

### 4. Multi-label

product 의 multiple categories — Amazon, eBay 등.

### 5. Production / Industrial Use

Facebook 의 internal NLP 의 fastText 광범위 사용 (2017 시점).
현재는 BERT-based model 도 deploy, 그러나 fastText 가 latency-critical case 에서 잔존.

### 6. Modern alternatives

- **DistilBERT, TinyBERT**: BERT 의 compressed 버전, 비슷한 quality + 빠른 inference
- **Sentence-BERT**: better semantic embedding
- **fastText**: still useful for very large-scale (millions of classes), low-latency

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Bag-of-embeddings (order 무시) | N-gram features 로 부분 보완 |
| Linear classifier | 복잡한 decision boundary 어려움 |
| Single embedding per word | polysemy — contextual model 우위 |
| Average aggregation | weighted avg, attention 가능 |
| Static word vectors | pretrained → fine-tuning |
| English-centric | multilingual 가능, balanced corpus 필요 |
| Hash collision (n-grams) | $B$ 키우거나 explicit vocab |

---

## 📌 핵심 정리

| Aspect | fastText classifier | CNN (Kim) | LSTM | BERT |
|--------|---------------------|-----------|------|------|
| Architecture | Embed + avg + linear | Embed + conv + pool + linear | Embed + LSTM + linear | Transformer |
| Parameters | $V \cdot d + C \cdot d$ | + filters | + LSTM | + many layers |
| Speed | **Fastest** | Fast | Slow | Slowest |
| Quality | Strong baseline | Good | Better | **Best** |
| Use case | Latency-critical, large-scale | Standard | Standard | SOTA |

**Joulin 2017 의 lesson**: *"Sometimes simple is enough"* — careful engineering 의 simple baseline 이 complex SOTA 와 경쟁.

---

## 🤔 생각해볼 문제

**문제 1** (기초): fastText classifier 의 average pooling 이 *"not good"* 와 *"good not"* 을 같은 vector 로 표현. 이는 sentiment classification 에서 어떤 영향? bigram features 가 어떻게 해결?

<details>
<summary>해설</summary>

**Average pooling 의 limitation**:

*"not good"* 와 *"good not"* 의 word average:
$$
\vec{D} = \frac{\vec{not} + \vec{good}}{2}
$$

→ **same vector** for both. Sentiment 정반대 ("not good" = negative, "good not" = ungrammatical / neutral) 인데 distinguish 못함.

**Real impact (sentiment classification)**:

- *"This movie is good"* — clearly positive
- *"This movie is not good"* — clearly negative
- Word average: 두 document 의 vector 가 비슷 (단지 *"not"* 의 contribution 만 차이)

→ negation 의 영향이 약함, sentiment classification 정확도 저하.

**Joulin 2017 의 ablation**:
- No bigrams: Yelp Full Reviews 60.7%
- + bigrams: 63.9% (+3.2%)
- → significant improvement

**Bigram features 의 해결**:

augmented document tokens:
- *"This movie is not good"* → words + bigrams: `[this, movie, is, not, good, this_movie, movie_is, is_not, not_good]`
- *"good"* alone (positive) 와 *"not_good"* (negative) 가 별도 token
- → 두 의미 의 separation

**Embedding 학습**:
- *not_good* 의 embedding 이 *good* 과 다른 방향 학습
- *not_bad* 도 마찬가지

**예시**:
- $\vec{good}$ ≈ $(0.8, 0.1, ...)$ (positive direction)
- $\vec{not\_good}$ ≈ $(-0.7, 0.1, ...)$ (negative direction)
- → average 시 negation 의 영향 명확

**Trade-off**:

**Bigrams 의 장점**:
- ✅ Negation, idiom 처리
- ✅ Phrase-level info ("New York" 등)
- ✅ Marginal cost (hash bucketing 으로 memory 효율)

**Bigrams 의 단점**:
- ❌ Vocabulary 폭발 (hash bucketing 필요)
- ❌ Longer sequences
- ❌ Long-range dependency 여전히 X (3+ words 떨어진 negation)

**Trigram, 4-gram**:
- 더 강력한 phrase capture
- 그러나 vocabulary 폭발 더 심각
- → 보통 bigram 으로 충분

**Modern alternative**:

- LSTM, Transformer 가 sequential model 로 order info 자동 capture
- BERT 의 self-attention 이 long-range dependency 처리
- → fastText 의 bigram trick 의 limitation 을 architectural improvement 로 해결

**Production lesson**:

- Simple model + bigram features 가 *"good enough"* baseline
- Heavy model 의 ROI 가 task-specific
- Latency-critical: fastText + bigram, quality-critical: BERT

</details>

**문제 2** (심화): Joulin 2017 의 *"fastText 가 deep model 과 비슷한 quality"* 결과가 *"deep learning 의 진가가 NLP classification 에선 marginal"* 의 의미인가? 어떤 task 에서 deep model 이 결정적 우위?

<details>
<summary>해설</summary>

**Joulin 2017 의 결과**:

- 8 datasets 에서 fastText 가 deep model (char-CNN, VDCNN) 과 1–2% 격차
- 학습 속도 100x 빠름

**Interpretation**:

**(a) "Deep learning is marginal for classification"**:

이 view 는 partial:
- Document classification 의 task 가 *"key word detection"* 으로 환원 가능
- *"movie was great"* → *"great"* 가 dominant signal → BoW 면 충분
- → deep architecture 의 marginal value

**(b) "Datasets used aren't challenging enough"**:

Joulin 2017 의 datasets:
- AG News (4 classes)
- DBPedia (14 classes)
- Yelp/Amazon polarity (2 classes)
- 모두 *"dominant signal in document"*

**Challenging tasks 에서**:

**(1) Reading comprehension** (SQuAD):
- Context + question → answer span
- Long-range reasoning, syntactic understanding 필요
- BERT >> fastText (huge gap)

**(2) Natural Language Inference** (NLI):
- Premise → Hypothesis 의 entailment
- Logical reasoning, negation handling
- BERT >> fastText

**(3) Question Answering** (Jeopardy):
- Complex factual queries
- World knowledge 필요
- LLM >> BoW baseline

**(4) Machine Translation**:
- Sequence-to-sequence
- Order critical
- Transformer >> BoW

**Key insight**:

**Classification 의 task 별 차이**:
- **Topic classification**: 특정 keywords sufficient → fastText OK
- **Sentiment classification**: 일부 negation, irony 필요 → fastText with bigrams 부분 OK
- **Aspect-based sentiment**: target 별 sentiment → contextual 필요 → BERT 우위
- **Stance detection** (irony, sarcasm): nuanced understanding → BERT 우위

**Modern empirical (BERT vs fastText)**:

| Task | fastText | BERT | Gap |
|------|----------|------|-----|
| AG News | 92.5 | 94.5 | +2.0 |
| IMDB Sentiment | 88.0 | 95.5 | +7.5 |
| MNLI | 60.0 | 84.6 | +24.6 (huge) |
| SQuAD F1 | 50.0 | 92.0 | +42.0 (huge) |

→ **NLU tasks (NLI, QA) 에서 BERT 의 huge advantage**.

**결론**:

- *"Deep learning is marginal"* 은 **classification task 의 specific subset 에 valid**
- General NLU (NLI, QA, complex reasoning) 에선 deep contextual model 의 huge advantage
- **Task selection 의 critical importance** — 단순 task 만 보면 잘못된 결론

**Production recommendation**:

- Latency-critical, simple task: fastText
- Quality-critical, complex task: BERT/GPT
- Mixed: ensemble 또는 cascade

**Lesson**:

- Empirical research 의 dataset selection bias 의 awareness
- *"Strong baseline"* 의 honest 비교 — Joulin 2017 의 큰 contribution
- 그러나 *"baseline beats deep"* 의 over-generalization 경계

**Modern era 의 evolution**:

- BERT (2018): 모든 NLU task 에서 huge improvement
- GPT-3 (2020): few-shot generalization
- LLaMA, Claude: massive scale + RLHF
- → fastText 의 *"simple is enough"* lesson 의 재검토

**그러나 fastText 의 lasting value**:

- Quick prototyping, baseline 비교
- Latency-critical production
- Resource-constrained settings (mobile, edge)
- Educational example of *"good enough"* engineering

</details>

**문제 3** (논문 비평): fastText classification 이 *"BoW + LR"* 와 *"deep model"* 사이의 *"middle ground"*. Modern era (2024) 에서 이 niche 가 여전히 valid 한가, 아니면 BERT/GPT 가 모든 곳을 대체했는가?

<details>
<summary>해설</summary>

**Niche 의 modern status**:

**Production NLP (2024)**:

**BERT-based models (DistilBERT, ALBERT, MobileBERT)**:
- Original BERT 의 compressed version
- 5x smaller, 2x faster
- 비슷한 quality
- → fastText 의 quality advantage 잠식

**Sentence-BERT, simCSE**:
- Document/sentence embedding 의 semantic 우위
- fastText 보다 compact 하지 않지만 quality 우수

**LLM-as-classifier (GPT-3.5, Claude)**:
- Few-shot prompt → classification
- Zero training data 필요
- 그러나 high latency, expensive

**fastText 의 잔존 niche**:

**(1) Extreme latency requirements**:
- Real-time spam filtering (millisecond budget)
- Mobile / edge deployment (limited compute)
- → fastText 의 sub-millisecond inference

**(2) Massive class count**:
- Product categorization (millions of classes)
- Hierarchical softmax 의 효율
- BERT 도 가능하지만 cost 큼

**(3) Quick prototyping**:
- 새 task 의 baseline
- "If fastText works, great; if not, escalate"
- → ML engineering 의 standard practice

**(4) Resource-constrained**:
- Low-resource language NLP
- Limited training data
- Small model, fast iteration

**(5) Production stability**:
- Already-deployed fastText pipelines
- Migration to BERT 의 cost (engineering, monitoring)
- → "if it works, don't break it"

**Modern evolution of fastText niche**:

**TinyBERT, MobileBERT** (2020):
- BERT 의 quality + fastText-like speed
- Edge deployment
- → fastText 의 some niche 잠식

**ONNX, TensorRT optimization**:
- Heavy model 의 inference 최적화
- fastText vs optimized BERT 의 격차 축소

**Hardware acceleration**:
- GPU/TPU 의 BERT inference 가 빠름
- fastText 의 CPU advantage 가 GPU 시대에 약화

**LLM 의 cost reduction**:
- GPT-4o-mini, Claude Haiku: 빠르고 저렴
- fastText 의 cost advantage 가 일부 잠식

**Future trend**:

**Convergence**:
- BERT 의 efficient variants 가 fastText 와 비슷한 latency
- LLM 의 smaller efficient version

**Specialization**:
- fastText: very specific use cases (sub-millisecond, massive scale)
- BERT-class: general NLP
- LLM: complex reasoning

**Open question**:

만약 *"fastText was great in 2017, irrelevant by 2030"* 라면:
- Production team 들의 migration timing
- Educational value 의 lasting (foundational understanding)
- *"Simple baseline first"* 의 ML engineering principle 의 evolution

**Lesson**:

- **Niche 의 evolution**: 매년 좁아지지만 not extinction
- **Engineering pragmatism**: best 가 아닌 *"good enough at right cost"* 의 가치
- **Algorithm vs engineering**: fastText 의 lesson 이 *"sometimes engineering wins"*

**Recommendation (2024 perspective)**:

- New project: BERT-based 가 default (DistilBERT, MobileBERT)
- Latency-critical: fastText 또는 ONNX BERT
- Massive scale: fastText with hierarchical softmax
- Educational: fastText 의 simplicity 가 first NLP project 에 useful

**결론**:

- fastText classification 의 niche 가 점진적으로 shrinking
- 그러나 *"Bag of Tricks"* 의 lessons (n-gram features, hierarchical softmax, simple model) 가 modern engineering 에 살아남음
- *"Strong baseline"* 의 importance 가 timeless lesson
- BERT/LLM 의 dominance 에도 불구하고 fastText 의 specific use cases 잔존

**Final lesson**:

- ML 의 *"new better algorithm"* 의 cycle 에서 fastText 가 historically pivotal
- 모든 algorithm 이 결국 specific niche 또는 educational artifact
- *"Right tool for right problem"* 의 engineering wisdom

</details>

---

<div align="center">

[◀ 이전](./02-morphology-rich-languages.md) | [📚 README](../README.md) | [다음 ▶](./04-charcnn-elmo-bridge.md)

</div>
