# 02. Extrinsic Evaluation — NER · POS · Sentiment

## 🎯 핵심 질문

- **Extrinsic evaluation** — embedding 을 downstream task 에 사용한 final performance — 가 intrinsic 와 어떻게 다른가?
- **NER (CoNLL-2003)**, **POS tagging**, **Sentiment (IMDB, SST)** 의 standard benchmarks 와 metric (F1, accuracy) 의 의미?
- **Frozen embedding vs Fine-tuning**: small data 에선 frozen, large data 에선 fine-tune 의 trade-off?
- 각 task 에서 어떤 embedding (Word2Vec, GloVe, FastText, ELMo, BERT) 이 우수한가 — task-specific best?
- Modern era 의 *"sentence embedding"* (SBERT) — single sentence representation 의 표준?

---

## 🔍 왜 Extrinsic Evaluation 이 Final Decision 인가

Ch7-01 의 intrinsic evaluation 의 한계:
- Word similarity correlation 이 NER F1 보장 X (Schnabel 2015)
- Specific aspect 만 측정
- Real-world task 와 differ

**Extrinsic evaluation**:
- Embedding 을 actual NLP task 의 input 으로
- Task 의 standard metric (F1, accuracy, BLEU) 측정
- Multiple tasks → comprehensive picture

이 문서는 NER, POS, Sentiment 의 standard benchmarks, fine-tuning paradigm, 그리고 task-specific embedding 선택을 다룹니다.

---

## 📐 수학적 선행 조건

- [01. Intrinsic Evaluation](./01-intrinsic-evaluation.md) — embedding 자체 평가
- [Ch3 Word2Vec](../ch3-word2vec/01-skipgram-cbow.md), [Ch4 GloVe](../ch4-glove/01-glove-motivation.md), [Ch6 FastText](../ch6-fasttext/01-fasttext-subword.md) — 다양한 embedding
- **NN basics**: BiLSTM-CRF for NER, classification head
- **Statistics**: precision, recall, F1, macro vs micro

---

## 📖 직관적 이해

### NER (Named Entity Recognition)

input: sentence
output: 각 token 의 entity type (PERSON, ORG, LOC, MISC, O)

```
"Barack Obama visited the White House."
   B-PER  I-PER   O    O   B-LOC I-LOC O
```

**Standard model** (2014–2018):
- Embedding (Word2Vec/GloVe/FastText) → BiLSTM → CRF
- Pretrained embedding 의 quality 가 final F1 결정

### POS Tagging

input: sentence
output: 각 token 의 part-of-speech (NN, VB, ADJ, ...)

```
"The cat sat on the mat."
 DT   NN  VBD IN DT  NN  .
```

**Standard model**:
- Embedding → BiLSTM → softmax (per-token)
- Penn Treebank 기준 ~97% accuracy (saturated)

### Sentiment Classification

input: document/sentence
output: positive / negative (or finer: 1-5 stars)

```
"This movie was fantastic!" → positive
"Terrible film, waste of time." → negative
```

**Standard model**:
- Embedding → averaging or CNN/LSTM → linear → softmax
- IMDB ~88-92%, SST-2 ~90%

### 그림: Extrinsic Evaluation Pipeline

```
Pretrained embedding (Word2Vec, GloVe, FastText, ELMo, BERT)
                    ↓
Task-specific model (BiLSTM-CRF, CNN, ...)
                    ↓
Train on labeled data (CoNLL, IMDB, SST)
                    ↓
Evaluate on test set (F1, accuracy)
                    ↓
Compare embedding 들의 final task performance
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — NER Benchmark (CoNLL-2003)

**Dataset**: news articles (Reuters), English + German.
- Entities: PER (person), ORG (organization), LOC (location), MISC (misc)
- ~14,000 sentences (English)

**Standard model**: BiLSTM-CRF (Lample 2016):
1. Word embedding lookup (pretrained 또는 random init)
2. Char-CNN 또는 char-LSTM (character info)
3. Concatenate word + char embeddings
4. BiLSTM (각 layer)
5. CRF layer (sequence labeling)

**Metric**: entity-level F1 (token-level F1 보다 strict).

### 정의 2.2 — POS Tagging Benchmark (Penn Treebank)

**Dataset**: WSJ articles, 45 POS tags.
- Section 0-18: train, 19-21: dev, 22-24: test

**Standard model**:
- Embedding → BiLSTM → softmax per token

**Metric**: token-level accuracy (saturated ~97%).

### 정의 2.3 — Sentiment Benchmarks

**IMDB Movie Reviews** (Maas 2011):
- 50,000 reviews, balanced positive/negative
- 25k train + 25k test

**SST-1, SST-2** (Socher 2013):
- Stanford Sentiment Treebank
- Phrase-level annotations
- SST-2: binary (pos/neg)
- SST-1: 5-class (very neg, neg, neutral, pos, very pos)

**Yelp Polarity, Amazon Polarity**: large-scale (millions).

**Standard model**:
- Embedding → CNN/LSTM/avg pooling → softmax

### 정의 2.4 — F1 Score

binary classification:
$$
\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad \text{F1} = \frac{2 \cdot P \cdot R}{P + R}
$$

multi-class:
- **Micro F1**: 모든 class 의 TP/FP/FN 합산 후 계산 (class 분포 영향)
- **Macro F1**: 각 class F1 의 평균 (class 별 동등 weight)

**Entity-level F1** (NER):
- Entity boundary 와 type 모두 정확해야 TP
- *"Barack Obama"* 의 *"Barack"* 만 PER 라고 해도 entity 단위로 wrong (incomplete)

### 정의 2.5 — Frozen vs Fine-tuning

**Frozen embedding**:
- Pretrained embedding 의 weights 고정
- 위 layer 만 학습
- Small data 에 적합 (overfitting 방지)

**Fine-tuning**:
- Pretrained 위 layer 의 학습 + embedding 도 update
- Large data 에 적합 (representation 도 task-specific)
- Lower learning rate for embedding (gradual update)

---

## 🔬 정리와 증명

### 정리 2.1 (Embedding Quality 와 Task Performance 의 Correlation)

다양한 embedding 의 다양한 task 에서:
- Pretrained > random init (5-10% improvement on small data)
- 더 큰 corpus 학습 embedding > 작은 corpus
- Contextual (BERT) > Static (Word2Vec) on most tasks

**Empirical** (Reimers 2017, Akbik 2018):
- NER (CoNLL-2003): random ~80, GloVe 87, ELMo 92, BERT 92
- → embedding quality 가 directly task F1 결정

### 정리 2.2 (Task-Specific Embedding Preferences)

각 task 의 specific 요구:

**NER**: morphology, capitalization 중요
- FastText (char n-grams): proper noun 의 char features
- Char-CNN + word: 더 우수
- BERT: SOTA

**POS tagging**: syntactic info
- Skip-gram (smaller window) 가 distributional syntactic info
- BERT: SOTA (saturated)

**Sentiment**: semantic, opinion words
- GloVe (global statistics): overall sentiment
- Word2Vec (local context): nuanced
- BERT: SOTA

→ no *"one size fits all"*, task 별 best.

### 정리 2.3 (Frozen vs Fine-tuning 의 Trade-off)

dataset size $N$:
- $N < 1k$: frozen — overfitting 방지
- $N \in [1k, 100k]$: gradual fine-tune (small LR for embedding)
- $N > 100k$: full fine-tune

**Catastrophic forgetting**:
- Fine-tuning 시 pretrained knowledge 손실 가능
- Solution: low LR for embedding, regularization

### 정리 2.4 (Pretrained Embedding 의 Sample Efficiency)

random init vs pretrained 의 NER F1 (CoNLL-2003):
- random + 10% data: F1 ~65
- random + 100% data: F1 ~88
- GloVe + 10% data: F1 ~80
- GloVe + 100% data: F1 ~91

→ **pretrained 가 small data 에서 큰 advantage**, large data 에선 marginal.

---

## 💻 Python 구현 검증

### 실험 1 — NER with BiLSTM (가상 setup)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BiLSTMNER(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_tags,
                 pretrained=None, freeze=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        if pretrained is not None:
            self.embed.weight.data.copy_(torch.from_numpy(pretrained))
            if freeze:
                self.embed.weight.requires_grad = False
        
        self.lstm = nn.LSTM(embed_dim, hidden_dim // 2,
                           bidirectional=True, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_tags)
    
    def forward(self, tokens, mask):
        embs = self.embed(tokens)
        outputs, _ = self.lstm(embs)
        logits = self.classifier(outputs)
        return logits

# Comparison: random init vs GloVe init
# Real implementation: load CoNLL-2003, train models, compare F1
# Expected:
#   Random init + LSTM: F1 ~80
#   GloVe + LSTM: F1 ~87
#   FastText + LSTM: F1 ~88
#   ELMo + LSTM-CRF: F1 ~92
#   BERT-base: F1 ~92
```

### 실험 2 — Sentiment with averaging

```python
class FastTextSentiment(nn.Module):
    """Joulin 2017 의 fastText-style classifier."""
    def __init__(self, vocab_size, embed_dim, num_classes, pretrained=None):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim)
        if pretrained is not None:
            self.embed.weight.data.copy_(torch.from_numpy(pretrained))
        self.classifier = nn.Linear(embed_dim, num_classes)
    
    def forward(self, tokens, mask):
        embs = self.embed(tokens)                          # [B, T, d]
        # Masked average
        masked = embs * mask.unsqueeze(-1).float()
        avg = masked.sum(dim=1) / mask.sum(dim=1, keepdim=True).float()
        return self.classifier(avg)

# Train on IMDB
# Expected results:
#   Random init: ~85%
#   Word2Vec: ~88%
#   GloVe: ~88%
#   FastText: ~88%
#   BERT-base: ~94%
```

### 실험 3 — F1 score 계산

```python
from sklearn.metrics import precision_recall_fscore_support

# 가상 NER predictions
y_true = ['B-PER', 'I-PER', 'O', 'O', 'B-LOC', 'I-LOC']
y_pred = ['B-PER', 'I-PER', 'O', 'O', 'B-LOC', 'O']         # missing I-LOC

# Token-level
p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
print(f'Token-level macro F1: P={p:.3f}, R={r:.3f}, F1={f:.3f}')

# Entity-level
def to_entities(tags):
    """Convert BIO tags to entity spans."""
    entities = []
    cur_entity = None
    for i, tag in enumerate(tags):
        if tag.startswith('B-'):
            if cur_entity:
                entities.append(cur_entity)
            cur_entity = (tag[2:], i, i)
        elif tag.startswith('I-'):
            if cur_entity and cur_entity[0] == tag[2:]:
                cur_entity = (cur_entity[0], cur_entity[1], i)
            else:
                if cur_entity: entities.append(cur_entity)
                cur_entity = None
        else:
            if cur_entity: entities.append(cur_entity)
            cur_entity = None
    if cur_entity: entities.append(cur_entity)
    return entities

ent_true = set(to_entities(y_true))
ent_pred = set(to_entities(y_pred))
tp = len(ent_true & ent_pred)
fp = len(ent_pred - ent_true)
fn = len(ent_true - ent_pred)
p = tp / (tp + fp + 1e-10)
r = tp / (tp + fn + 1e-10)
f = 2 * p * r / (p + r + 1e-10)
print(f'Entity-level F1: P={p:.3f}, R={r:.3f}, F1={f:.3f}')
# Entity-level 이 더 strict (incomplete entity 가 wrong)
```

### 실험 4 — Embedding 비교 (가상 numbers)

```python
# 가상의 multiple embeddings on multiple tasks
import pandas as pd

results = {
    'Embedding': ['Random', 'Word2Vec', 'GloVe', 'FastText', 'ELMo', 'BERT-base'],
    'NER (CoNLL-03 F1)': [80.5, 86.8, 87.5, 88.2, 92.0, 92.5],
    'POS (PTB Acc)': [96.5, 97.2, 97.3, 97.4, 97.7, 97.9],
    'IMDB Sentiment': [85.0, 87.5, 88.0, 88.5, 92.0, 94.5],
    'SST-2': [80.0, 82.5, 83.0, 83.5, 88.0, 92.5],
    'Time (rel)': [1, 1, 1, 1.2, 5, 10],
    'Memory (rel)': [1, 1, 1, 2, 5, 10],
}

df = pd.DataFrame(results)
print(df.to_string(index=False))

# Lessons:
# - Pretrained > random (5-15% improvement)
# - Contextual (ELMo, BERT) > Static (Word2Vec, GloVe, FastText) by 2-4%
# - Cost (time, memory) increases significantly
```

---

## 🔗 실전 활용

### 1. NLP Pipeline 의 standard step

새 NLP project 의 표준 evaluation:
1. Choose embedding (BERT-based 가 default)
2. Build task model
3. Train on labeled data
4. Evaluate on test set (F1, accuracy)

### 2. Production Decision Making

- Quality vs cost trade-off
- BERT 가 quality wins, fastText 가 latency wins

### 3. Specialized Domain

biomedical (BioBERT), legal (Legal-BERT), code (CodeBERT) 등 domain-specific 가 general 보다 우수.

### 4. Multilingual

- mBERT (multilingual BERT): NER 등 다국어 task
- XLM-R: superior multilingual
- 한국어 KoBERT, KoGPT

### 5. Modern era

- LLM (GPT-4, Claude) 의 zero-shot / few-shot 으로 fine-tuning 우회
- 그러나 specialized domain 의 fine-tuning 여전히 우수

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Single benchmark 의 representative | multiple benchmarks 필요 |
| English-centric | 다언어 evaluation 부족 |
| Standard architecture | task-specific architecture 의 영향 |
| Fixed test set | overfitting to benchmarks (Recht 2019) |
| Cost ignored | latency, memory 의 production trade-off |
| Closed-domain | open-domain (LLM) 의 evaluation 어려움 |

---

## 📌 핵심 정리

| Task | Benchmark | Metric | Best static | Best contextual |
|------|-----------|--------|-------------|-----------------|
| NER | CoNLL-2003 | Entity F1 | FastText (88) | BERT (92.5) |
| POS | Penn Treebank | Accuracy | GloVe (97.3) | BERT (97.9) |
| Sentiment | IMDB | Accuracy | FastText (88.5) | BERT (94.5) |
| Sentiment | SST-2 | Accuracy | GloVe (83) | BERT (92.5) |

**Findings**:
- Pretrained > random (always)
- Contextual > static (modern advantage)
- Task-specific best 다름 (no universal winner)
- Cost-quality trade-off 의 production decision

---

## 🤔 생각해볼 문제

**문제 1** (기초): NER 의 entity-level F1 이 token-level F1 보다 strict 인 이유는? 어느 metric 이 더 task 의 본질을 반영?

<details>
<summary>해설</summary>

**Token-level F1**:
- 각 token 별 tag prediction 정확도
- *"Barack Obama"* 의 *"Barack"* 만 정확하면 50% credit (token 단위)

**Entity-level F1**:
- Entity 의 boundary + type 모두 정확해야 TP
- *"Barack Obama"* 의 *"Barack"* 만 정확하면 0 credit (incomplete entity)

**왜 entity-level 이 strict?**:

- *"Barack"* (PER) + *"Obama"* (O) — token-level: 50% correct
- 그러나 entity 로는 *"Barack Obama"* 의 PER 식별 실패
- Real-world: incomplete entity 는 거의 useless

**Task 의 본질**:

NER 의 use case:
- Information extraction: *"Obama is President"* → person = ?
- Entity linking: Wikipedia 의 정확한 entity
- Question answering: *"Who was..."* → 정확한 person

→ **entity-level 이 task 의 진짜 요구 반영**.

**Token-level 의 use**:
- 학습 중 loss (CRF 또는 cross-entropy)
- 모델 architecture decision
- Debugging

**Both 사용**:
- Loss: token-level (smooth gradient)
- Reporting: entity-level (task의 본질)

**예시**:

```
True:  Barack(B-PER) Obama(I-PER) visited(O) White(B-LOC) House(I-LOC)
Pred1: Barack(B-PER) Obama(I-PER) visited(O) White(B-LOC) House(O)   ← incomplete LOC
Pred2: Barack(B-PER) Obama(O)     visited(O) White(B-LOC) House(I-LOC)   ← incomplete PER

Token-level (5 tokens):
  Pred1: 4/5 correct = 80%
  Pred2: 4/5 correct = 80%

Entity-level (2 entities):
  Pred1: 1/2 entities correct (PER yes, LOC no) = 50%
  Pred2: 1/2 (PER no, LOC yes) = 50%

→ Entity-level 이 더 demanding, real-world relevant
```

**Modern era**:

- BIO 외 BIOES (Begin, Inside, Outside, End, Single) 의 더 strict
- NER 의 SOTA 가 entity-level F1 으로 reported
- *"Span-based"* NER (Hu 2019) 의 alternative

**결론**:

- Token-level: training, debugging
- Entity-level: 진짜 task quality
- 두 metric 모두 reporting 권장

</details>

**문제 2** (심화): Schnabel 2015 의 *"intrinsic ≠ extrinsic"* 의 결과 — 어떤 task 에서 intrinsic 의 prediction 이 더 strong, 어디서 weak?

<details>
<summary>해설</summary>

**Schnabel 2015 의 systematic study**:

Multiple embeddings × Multiple intrinsic + extrinsic benchmarks.

**Findings**:

**Strong correlation (intrinsic predicts extrinsic well)**:
- Word similarity ↔ Sentiment classification (높은 Spearman)
- Word analogy ↔ Translation quality (moderate)

**Weak correlation**:
- Word similarity ↔ NER F1 (very weak)
- Word analogy ↔ Parsing (weak)

**Why?**

**Sentiment**:
- Word-level meaning 이 dominant signal
- *"good, bad, great, terrible"* 의 distributional similarity 가 직접 도움
- → intrinsic similarity 가 strong predictor

**NER**:
- Capitalization, morphology 도 중요
- Context 가 결정적 (*"Barack"* alone vs *"Barack Obama"*)
- Word similarity 만으론 insufficient
- → intrinsic 이 weak predictor

**Parsing (POS)**:
- Syntactic info 가 dominant
- Word similarity (semantic) 와 differ
- → intrinsic similarity 가 misleading

**Lessons**:

1. **Task 의 본질에 따라 다른 embedding properties 중요**
2. **Single intrinsic metric 의 위험**
3. **Task-specific evaluation 의 필수**

**Modern recommendation**:

- 새 embedding: multiple intrinsic + multiple extrinsic
- Task-specific selection: NER → char-aware, sentiment → distributional
- LLM era: 적은 fine-tuning + zero-shot

**구체적 추천**:

| Task | Best intrinsic predictor | Recommended embedding |
|------|-------------------------|----------------------|
| Sentiment | Word similarity | Word2Vec, GloVe, BERT |
| NER | Outlier detection (cluster purity) | FastText, BERT |
| POS | Categorization | Word2Vec, BERT |
| MT | Analogy + similarity | BERT, mBART |
| QA | Reading comprehension probes | BERT, GPT |

**결론**:

- Intrinsic eval 의 *"single number"* 가 misleading
- Task-aware evaluation 의 importance
- Multi-faceted approach 의 필수

</details>

**문제 3** (논문 비평): Modern era 의 LLM (GPT-4, Claude) 의 zero-shot/few-shot 이 fine-tuning 을 부분적으로 대체. 이 trend 가 *"extrinsic evaluation"* 의 의미를 어떻게 변화시키는가?

<details>
<summary>english Pre-LLM era**:

- Pretrained embedding/encoder + task-specific fine-tuning
- Standard pipeline: embed → task-specific model → train → evaluate
- Extrinsic eval = fine-tuned model 의 task accuracy

**LLM era (2020+)**:

- Zero-shot: prompt only, no fine-tuning
- Few-shot: in-context learning with examples
- → fine-tuning 의 partial replacement

**Extrinsic eval 의 변화**:

**(1) Multiple paradigms**:
- Fine-tuned: BERT/T5 의 traditional
- Zero-shot: GPT-3+ 의 prompt
- Few-shot: in-context examples
- Instruction-tuned: FLAN, InstructGPT
- → 같은 task 의 multiple evaluation 방법

**(2) Task generalization**:
- LLM 이 학습 안 한 task 에도 대응 가능
- → benchmark coverage 의 redefinition

**(3) Evaluation cost**:
- Zero-shot: API call (cheap, per query)
- Fine-tuning: GPU + data + time
- → cost-quality trade-off

**(4) Reproducibility**:
- Fine-tuned: deterministic (given seed)
- LLM zero-shot: API version 마다 변동
- → reproducibility crisis

**Modern benchmarks**:

**GLUE, SuperGLUE**: traditional NLU
- BERT 시대의 standard
- Modern LLM 도 still tested

**MMLU** (Hendrycks 2020): massive multitask
- 57 subjects
- LLM 의 few-shot 능력 측정

**BIG-bench** (Srivastava 2022): large benchmark
- 200+ tasks
- LLM 의 limit 탐색

**HELM** (Liang 2022): holistic evaluation
- Accuracy + bias + efficiency + robustness
- Multi-dimensional

**Chatbot Arena** (LMSys 2023):
- Human preference evaluation
- A/B testing of LLM
- Real-world quality

**Lessons**:

1. **Single accuracy metric 의 limit**: LLM 의 *"all-around"* 평가 어려움
2. **Multi-dimensional evaluation**: capability + safety + cost + alignment
3. **Continuous evaluation**: model versions 마다 재평가

**Trade-off**:

**Fine-tuning advantages**:
- Domain-specific quality
- Lower inference cost (smaller model)
- Reproducibility

**LLM zero/few-shot**:
- No training data needed
- Flexible (new tasks 대응)
- Higher quality on complex tasks

**Recommendation (2024)**:

- **Specialized domain + large data**: fine-tune BERT/T5
- **General task + small data**: LLM zero-shot
- **Production quality requirement**: A/B test both

**Future direction**:

- LLM 의 capability 가 fine-tuning 의 niche 압박
- 그러나 fine-tuning 의 specific advantages (cost, reproducibility) 잔존
- Hybrid approaches: LLM-distilled small models

**결론**:

- LLM era 가 extrinsic eval 의 paradigm shift
- *"Single benchmark accuracy"* 가 *"multi-dimensional capability"* 로
- Fine-tuning 과 LLM 의 hybrid 가 future
- Reproducibility 와 fairness 가 new challenges

**Open question**:

- LLM 의 *"true capability"* vs *"benchmark gaming"* 의 distinction
- Continuous evaluation 의 cost
- Multi-cultural, multi-lingual fairness

→ NLP evaluation 의 active research area, ML 의 *"empirical maturity"* 의 next phase.

</details>

---

<div align="center">

[◀ 이전](./01-intrinsic-evaluation.md) | [📚 README](../README.md) | [다음 ▶](./03-multilingual-embeddings.md)

</div>
