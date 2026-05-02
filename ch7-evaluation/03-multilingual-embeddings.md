# 03. Multilingual Embeddings

## 🎯 핵심 질문

- **mUSE** (Yang 2019), **LASER** (Artetxe 2019) 의 multilingual sentence embedding 이 어떻게 *"같은 의미 = 같은 vector"* 를 다언어로 학습하는가?
- Parallel corpus alignment, dictionary supervision, monolingual joint training 의 세 paradigm?
- **Zero-shot cross-lingual transfer** — 영어로 학습한 NER 가 한국어에 작동하는 mechanism?
- mBERT, XLM-R 등 contextual multilingual model 이 static (mUSE, LASER) 와 어떻게 다른가?
- *"Universal embedding"* 의 한계 — high-resource (영어, 중국어) 와 low-resource (Yoruba, Quechua) 의 quality gap?

---

## 🔍 왜 Multilingual Embedding 이 NLP 의 Key Challenge 인가

NLP 의 traditional 한계:
- 모든 task 가 specific language 에 학습 (English-centric)
- 한국어, 스페인어 등 다언어는 별도 학습
- Low-resource language (Swahili, Tibetan) 는 거의 무시

**Multilingual embedding 의 vision**:
> *"같은 의미의 단어 / 문장이 어떤 언어든 같은 vector space 에 mapped"*

→ **language-agnostic representation** — cross-lingual transfer, multilingual models 의 enabler.

**Approaches**:
1. **Bilingual / Multilingual Word Embedding**: parallel corpus alignment
2. **mBERT, XLM-R**: shared subword tokenizer + joint pretraining
3. **mUSE, LASER**: sentence-level multilingual encoder

이 문서는 multilingual embedding 의 paradigms, zero-shot transfer, low-resource challenges 를 다룹니다.

---

## 📐 수학적 선행 조건

- [Ch3 Word2Vec](../ch3-word2vec/01-skipgram-cbow.md), [Ch4 GloVe](../ch4-glove/01-glove-motivation.md) — monolingual baseline
- [Ch5 Subword Tokenization](../ch5-subword-tokenization/01-oov-and-tokenization.md) — multilingual tokenization
- (선택) RNN & LSTM, Transformer

---

## 📖 직관적 이해

### Cross-lingual Vector Space

**Goal**: 같은 의미의 단어가 close vector:
- *cat* (English) ≈ *gato* (Spanish) ≈ *고양이* (Korean) ≈ *猫* (Chinese)

**Naive 방법**:
- English Word2Vec 학습
- Korean Word2Vec 별도 학습
- → 두 vector space 가 다른 alignment, 직접 비교 X

**Aligned 방법**:
- Parallel corpus (translation pairs) 또는 dictionary 활용
- 두 vector space 의 linear transformation 학습
- $W^*: \vec{cat}_{\text{en}} \to \vec{고양이}_{\text{ko}}$
- → mapping 후 같은 space

### Modern Joint Training (mBERT)

shared model + shared subword vocab + 다언어 corpus 동시 학습:
- 영어 + 한국어 + 중국어 + 100+ 언어 의 multilingual BERT
- → emergent cross-lingual alignment

### 그림: Multilingual Embedding 의 Evolution

```
Stage 1 (2013-2015): Bilingual Word Embedding
  English W2V + Korean W2V + alignment matrix W
  → 두 vector space 의 mapping
  
Stage 2 (2016-2018): Multilingual Word Embedding (mUSE, LASER)
  Joint training on parallel corpora
  → unified vector space
  
Stage 3 (2018-2020): mBERT, XLM-R (contextual)
  Shared Transformer + shared tokenizer + multilingual MLM
  → contextual + multilingual

Stage 4 (2020+): LLM (GPT-4, Claude, mGPT)
  Large-scale multilingual pretraining
  → emergent multilingual capability
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Bilingual Word Embedding (Mikolov 2013c)

**Procrustes problem**: 두 monolingual embeddings $X_{\text{src}} \in \mathbb{R}^{n \times d}$, $Y_{\text{tgt}} \in \mathbb{R}^{n \times d}$ (translation pairs $n$ 개) 의 alignment:

$$
W^* = \arg\min_W \lVert XW - Y \rVert_F^2 \quad \text{s.t.} \quad W^{\top}W = I
$$

(orthogonal Procrustes — distance preserving.)

**Solution**: SVD $X^{\top}Y = U \Sigma V^{\top}$, $W^* = UV^{\top}$.

→ **closed-form** alignment.

### 정의 3.2 — mUSE (Multilingual Universal Sentence Encoder, Yang 2019)

**Architecture**:
- Shared Transformer (또는 CNN) for all languages
- Multi-task: translation ranking + monolingual SkipThought
- 16 languages

**Training**:
- Parallel sentences (English ↔ X) 의 cosine similarity maximize
- Negative pairs (random) 의 minimize
- Multi-lingual contrastive

**Output**: 512-d sentence vector, language-agnostic.

### 정의 3.3 — LASER (Language-Agnostic SEntence Representations, Artetxe 2019)

**Architecture**:
- Shared BiLSTM encoder + multilingual decoder
- Parallel corpora (93 languages → English) 학습
- 1024-d sentence embedding

**Training**:
- Encoder-decoder MT
- Encoder 의 output 이 language-agnostic representation
- Decoder 가 어떤 언어로든 generate

### 정의 3.4 — Multilingual BERT (mBERT)

**Architecture**:
- BERT-base (Transformer)
- Shared WordPiece tokenizer (110k vocab)
- 104 Wikipedia languages

**Training**:
- Multilingual MLM (masked LM) + NSP (next sentence prediction)
- No explicit cross-lingual signal — emergent alignment

### 정의 3.5 — XLM-R (Conneau 2020)

**Architecture**:
- RoBERTa-style (BERT 의 개선)
- 100 languages
- 250k SentencePiece vocab

**Training**:
- Multilingual MLM
- 2.5TB CommonCrawl corpus
- Larger model, longer training, more data

→ mBERT 의 superior version.

### 정의 3.6 — Zero-shot Cross-lingual Transfer

**Task**: 영어로 fine-tune → 다른 언어에 직접 적용 (no fine-tuning in target language).

**Example**:
1. Pretrain mBERT on multilingual corpus
2. Fine-tune on English NER (CoNLL-2003)
3. Test on 한국어 NER (no Korean training data)

→ mBERT 의 emergent cross-lingual representation 이 transfer enable.

---

## 🔬 정리와 증명

### 정리 3.1 (Procrustes Alignment 의 Optimality)

orthogonal constraint $W^{\top}W = I$ 하에서:
$$
W^* = \arg\min_W \lVert XW - Y \rVert_F^2
$$

**Solution**: $W^* = UV^{\top}$ where $X^{\top}Y = U \Sigma V^{\top}$ (SVD).

**증명**:
- $\lVert XW - Y \rVert_F^2 = \text{tr}((XW)^{\top}(XW)) - 2\text{tr}((XW)^{\top}Y) + \text{tr}(Y^{\top}Y)$
- $\text{tr}((XW)^{\top}(XW)) = \text{tr}(X^{\top}X)$ (orthogonal $W$ 보존 norm)
- → minimize $-\text{tr}(W^{\top} X^{\top} Y) = -\text{tr}(\Sigma V^{\top} W^{\top} U)$
- Maximum 시 $V^{\top} W^{\top} U = I \Rightarrow W = UV^{\top}$ $\square$

→ **closed-form**, no iterative optimization.

### 정리 3.2 (mBERT 의 Emergent Cross-lingual Representation)

Wu & Dredze 2019 의 분석:
- mBERT 의 layer 별 representation 분석
- Lower layers: language-specific (script, morphology)
- Middle layers: cross-lingual (semantic)
- Upper layers: task-specific

→ middle layers 가 cross-lingual transfer 의 key.

**Empirical**: zero-shot NER F1 on Korean (English fine-tuned mBERT): ~70 (random baseline ~30).

### 정리 3.3 (Cross-lingual Transfer 의 Quality 영향 요인)

Pires 2019 의 분석:
- **Linguistic similarity**: English → German (close) vs English → Japanese (far) — close 가 better transfer
- **Script similarity**: Latin script 끼리 vs Latin → CJK
- **Pretraining data quantity**: target language 의 corpus 비율

**Empirical results** (mBERT NER on multilingual benchmarks):
- English → German: 75% (high transfer)
- English → Korean: 68%
- English → Hindi: 65%
- English → Yoruba (low-resource): 45% (poor transfer)

### 정리 3.4 (Curse of Multilinguality)

Conneau 2020 의 발견:
- Single multilingual model 에 더 많은 언어 추가 → per-language quality 감소
- Trade-off: language coverage vs per-language SOTA

**Solution**:
- Larger model (XLM-R 가 mBERT 보다 더 robust)
- Per-language adapter (Pfeiffer 2020) — model 은 share, language-specific head

---

## 💻 Python 구현 검증

### 실험 1 — Procrustes alignment

```python
import numpy as np
from scipy.linalg import svd

def procrustes_alignment(X, Y):
    """Find optimal W such that XW ≈ Y."""
    M = X.T @ Y                                          # [d, d]
    U, _, Vt = svd(M)
    W = U @ Vt
    return W

# Toy example
np.random.seed(0)
n, d = 100, 50

# True alignment
W_true = np.linalg.qr(np.random.randn(d, d))[0]          # random orthogonal

# Source vectors
X = np.random.randn(n, d)
Y = X @ W_true + 0.01 * np.random.randn(n, d)            # noisy target

# Recover W
W_pred = procrustes_alignment(X, Y)

print(f'||W_pred - W_true||_F = {np.linalg.norm(W_pred - W_true, "fro"):.4f}')
# Small noise 으로 정확히 recover
```

### 실험 2 — Bilingual lexicon induction (가상)

```python
# 가상의 English-Spanish word vectors
def bilingual_lexicon_induction(en_vectors, es_vectors, train_pairs):
    """
    Train a translation matrix W from (en_vec, es_vec) training pairs.
    Then predict translations for new en words.
    """
    # Build training matrices
    X_train = np.array([en_vectors[en] for en, _ in train_pairs])
    Y_train = np.array([es_vectors[es] for _, es in train_pairs])
    
    # Learn W
    W = procrustes_alignment(X_train, Y_train)
    
    # For new English word, find nearest Spanish word in mapped space
    def translate(en_word):
        en_vec = en_vectors[en_word]
        mapped = en_vec @ W
        sims = {es: mapped @ vec / (np.linalg.norm(mapped) * np.linalg.norm(vec) + 1e-10)
                for es, vec in es_vectors.items()}
        return max(sims, key=sims.get)
    
    return translate

# 가상 사용
# train_pairs = [('cat', 'gato'), ('dog', 'perro'), ...]
# translate = bilingual_lexicon_induction(en_w2v, es_w2v, train_pairs)
# print(translate('lion'))  # → 예상: 'león'
```

### 실험 3 — mBERT zero-shot evaluation (가상)

```python
# pip install transformers
# from transformers import AutoTokenizer, AutoModel
# import torch

# tokenizer = AutoTokenizer.from_pretrained('bert-base-multilingual-cased')
# model = AutoModel.from_pretrained('bert-base-multilingual-cased')

# 가상 cross-lingual sentence similarity
sentences = {
    'en': "I love this movie",
    'es': "Me encanta esta película",
    'ko': "이 영화를 좋아합니다",
    'unrelated_en': "The weather is nice today",
}

# def get_cls_embedding(sentence):
#     inputs = tokenizer(sentence, return_tensors='pt')
#     with torch.no_grad():
#         outputs = model(**inputs)
#     return outputs.last_hidden_state[:, 0, :].squeeze().numpy()
# 
# embs = {lang: get_cls_embedding(sent) for lang, sent in sentences.items()}

# 가상 결과:
# cos(en, es) = 0.85   ← 같은 의미, 다른 언어, 비슷
# cos(en, ko) = 0.72   ← 같은 의미, 더 다른 언어
# cos(en, unrelated_en) = 0.40   ← 같은 언어이지만 다른 의미
print('Cross-lingual similarity expected results:')
print(f'  cos(EN-ES, same meaning) = 0.85')
print(f'  cos(EN-KO, same meaning) = 0.72')
print(f'  cos(EN-EN, different meaning) = 0.40')
```

### 실험 4 — Multilingual model 비교 (가상)

```python
# Cross-lingual NER benchmark (XTREME)
results = {
    'Embedding': ['mBERT', 'XLM-R', 'mUSE', 'LASER'],
    'Languages': [104, 100, 16, 93],
    'EN NER F1': [91, 92, 85, 80],
    'KO NER F1 (zero-shot)': [70, 75, 60, 55],
    'Avg multilingual NER': [73, 78, 68, 60],
    'Pretraining data (TB)': [0.1, 2.5, 0.3, 0.5],
}

import pandas as pd
df = pd.DataFrame(results)
print(df.to_string(index=False))

# Lessons:
# - XLM-R best (largest data, most languages)
# - mBERT good baseline
# - mUSE/LASER older, sentence-only
# - Cross-lingual transfer significantly worse than monolingual
```

---

## 🔗 실전 활용

### 1. mUSE / LASER (Sentence Embedding)

```python
# pip install tensorflow-hub
import tensorflow_hub as hub
muse = hub.load("https://tfhub.dev/google/universal-sentence-encoder-multilingual-large/3")
embeddings = muse(["Hello world", "안녕 세계", "你好世界"])
# 같은 의미의 다언어 sentences 가 비슷한 vectors
```

### 2. mBERT, XLM-R (Contextual)

```python
from transformers import AutoTokenizer, AutoModel
tokenizer = AutoTokenizer.from_pretrained('xlm-roberta-base')
model = AutoModel.from_pretrained('xlm-roberta-base')

# Cross-lingual NER, sentiment, QA, etc.
```

### 3. Zero-shot Cross-lingual Transfer

영어로 fine-tune → 다른 언어 적용:
- NER (XTREME benchmark)
- Sentiment (multilingual)
- Question answering (TyDiQA, XQuAD)

### 4. Multilingual Search / Retrieval

cross-lingual retrieval: English query → Spanish documents.

### 5. Modern era — LLM

- GPT-4: 100+ languages, emergent multilingual
- Claude: similar
- BLOOM, mT5: open-source multilingual LLM

→ static multilingual embedding 의 점진적 deprecation.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Linear alignment | nonlinear mapping 가능 (Lample 2018) |
| Parallel corpus 필요 | unsupervised methods (Conneau 2018, Lample 2018) |
| Curse of multilinguality | per-language adapter (Pfeiffer 2020) |
| Low-resource quality 낮음 | targeted pretraining, data augmentation |
| Cultural / contextual nuance | translation 의 limit, cultural adaptation |
| Tokenizer fairness (Petrov 2023) | larger vocab, byte-level |

---

## 📌 핵심 정리

| Method | Type | Languages | Approach |
|--------|------|-----------|----------|
| Procrustes alignment | Static, bilingual | 2 | Linear mapping |
| mUSE | Static, sentence | 16 | Multi-task contrastive |
| LASER | Static, sentence | 93 | MT-based encoder |
| **mBERT** | **Contextual** | **104** | **Joint MLM** |
| **XLM-R** | **Contextual** | **100** | **Larger MLM** |
| Modern LLM (GPT-4, Claude) | Emergent | 100+ | Massive pretraining |

**Zero-shot transfer**: 영어 fine-tune → 다른 언어 inference, mBERT 의 emergent capability.

**Curse of multilinguality**: more languages → less per-language quality, addressed by adapters.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Procrustes alignment 의 *"orthogonal constraint"* 가 왜 중요한가? 만약 unconstrained $W$ (linear) 면 어떤 문제?

<details>
<summary>해설</summary>

**Orthogonal constraint** $W^{\top} W = I$:
- $W$ 가 distance-preserving (isometry)
- Original embedding 의 geometric structure 보존
- Cosine similarity, distance 의 invariance

**Unconstrained $W$ 의 문제**:

만약 $W$ 가 임의의 linear transform:
- $W$ 가 scaling, shearing 가능
- Embedding 의 magnitude, angle 가 distorted
- 학습 데이터에 overfitting 위험

**예시**:

Training pairs (영어 - 스페인어): cat - gato, dog - perro, ...

Unconstrained $W$:
- Training pairs 에서 perfect fit (overfitting)
- 새 pair (lion - león) 에서 generalization poor

Orthogonal $W$:
- Training pairs 의 isometry 보존
- 새 pair 도 reasonable mapping

**Empirical** (Smith 2017, Artetxe 2018):
- Orthogonal: cross-lingual lexicon induction ~70%
- Unconstrained: ~50% (worse)

→ **structural prior** 의 importance.

**Geometric intuition**:

- 영어 embedding space 의 *"king - man + woman ≈ queen"* 의 vector arithmetic
- Orthogonal mapping 은 같은 arithmetic 보존 → 스페인어에서도 *"rey - hombre + mujer ≈ reina"*
- Linear transform 은 arithmetic 깨질 수 있음

**Modern alternatives**:

- **Iterative Procrustes**: alignment + new pairs discovery
- **Adversarial**: GAN-style alignment without dictionary (Lample 2018)
- **Joint training**: mBERT 의 implicit alignment

→ alignment 의 evolution.

**Lesson**:

- Geometric constraint (orthogonal) 의 inductive bias
- Less is more — fewer parameters, better generalization
- Modern era 가 explicit alignment → joint training 으로 진화

</details>

**문제 2** (심화): mBERT 가 *"explicit cross-lingual signal 없이"* (just multilingual MLM) emergent cross-lingual representation 학습. 어떻게 가능한가?

<details>
<summary>해설</summary>

**mBERT 의 setup**:
- Shared Transformer
- Shared subword vocab (110k WordPiece)
- 104 Wikipedia languages, monolingual MLM (no parallel)
- → no explicit *"이 영어 단어가 이 스페인어 단어와 같다"* signal

**Yet emergent cross-lingual transfer**: 영어 NER fine-tune → 한국어 NER F1 ~70 (random ~30).

**왜 작동?**

**(1) Shared subword vocabulary**:
- Latin alphabet (영어, 스페인어, 프랑스어) 의 char overlap
- *"-tion"*, *"-ment"* 같은 international suffixes
- Numbers, names (proper nouns) 의 universal
- → tokens share across languages

**(2) Distributional similarity across languages**:
- Universal grammar 의 patterns (subject-verb-object)
- Topic similarity (Wikipedia 의 same topics in different languages)
- → distributional learning 이 cross-lingual hint 자동 발견

**(3) Bottleneck of shared parameters**:
- Single Transformer 가 모든 언어 처리
- 같은 representation space 에 mapping 강제
- → emergent alignment

**Pires 2019, Wu & Dredze 2019 의 분석**:

- Lower layers: language-specific (script, morphology)
- Middle layers: cross-lingual semantic
- Upper layers: task-specific
- → cross-lingual property 가 specific layers 에 emerge

**Cross-lingual transfer 의 mechanism**:

1. mBERT 가 영어 의 *"PER, ORG, LOC"* 패턴 학습 (NER fine-tuning)
2. Korean 입력 시: shared representation space 에서 비슷한 패턴 활성화
3. → reasonable Korean NER

**그러나 limit**:

- Linguistically distant languages 의 transfer 약함 (영어 → Yoruba)
- High-resource (영어, 중국어) 의 dominance
- Curse of multilinguality (정리 3.4)

**Improvements over mBERT**:

**XLM-R** (Conneau 2020):
- 더 큰 model, 더 많은 data, longer training
- Better cross-lingual transfer

**XLM** (Conneau 2019):
- Translation Language Modeling (TLM): parallel corpus 의 explicit signal
- → better alignment

**XGLUE, XTREME**: cross-lingual evaluation benchmarks.

**Modern era**:

- mT5, BLOOM, mBART: large-scale multilingual
- LLM (GPT-4, Claude): emergent multilingual without explicit design
- → *"scale 이 multilinguality 의 key"*

**Lessons**:

1. **Shared parameters** 의 power — joint training 으로 emergent alignment
2. **Distributional learning 의 universal patterns** — language-agnostic 하게 학습
3. **Scale + diversity** 가 multilingual capability 의 enabler

**Open question**:

- Why does this emerge? (mechanistic explanation 부족)
- Limits of emergence (어디까지 transferable)
- Cultural / contextual nuance (linguistic structure 만으론 부족)

→ multilingual NLP 의 active research area.

</details>

**문제 3** (논문 비평): *"Curse of multilinguality"* (Conneau 2020) — 더 많은 언어가 per-language quality 저하. 이는 multilingual model 의 fundamental limit 인가, scaling 으로 극복 가능?

<details>
<summary>english Curse of multilinguality**:

Conneau 2020 의 발견:
- mBERT (104 lang) vs language-specific BERT
- 일부 task 에서 mBERT 이 monolingual 보다 낮음
- Languages 추가할수록 per-language quality 감소

**원인 분석**:

**(1) Capacity sharing**:
- Single model 의 fixed capacity (parameters)
- 더 많은 언어 → 각 언어에 less capacity
- → quality 감소

**(2) Vocab dilution**:
- Shared subword vocab (110k for 104 lang)
- 각 언어에 fewer specific subwords
- → tokenization efficiency 감소

**(3) Negative transfer**:
- Linguistically distinct languages 의 representation conflict
- → mutual interference

**Scaling 으로 극복?**

**(1) Larger models**:
- XLM-R (2020): mBERT 의 더 큰 version, better cross-lingual
- XLM-R XL, XXL: 더 큼, but diminishing returns
- → scaling 의 partial mitigation

**(2) Larger data**:
- mBERT: Wikipedia (~13B tokens)
- XLM-R: CommonCrawl (~2.5TB) — much larger
- → significant improvement

**(3) Per-language adapter (Pfeiffer 2020)**:
- Shared base + language-specific adapter
- 각 언어 specific representation
- Memory efficient, quality 좋음

**(4) Mixture of Experts (MoE)**:
- Dynamic routing — 각 token 의 best expert
- Language 별 expert 가능
- → capacity efficient

**Modern LLM (GPT-4, Claude, Gemini)**:

- Massive scale (100B+ params)
- Diverse multilingual data
- → curse 의 partial mitigation, but not eliminate

**Empirical (2024)**:

- High-resource languages (영어, 중국어, 스페인어): GPT-4 ≈ 영어 quality
- Mid-resource (한국어, 일본어, 러시아어): GPT-4 ~10% quality 차이
- Low-resource (Tigrinya, Yoruba): GPT-4 significantly worse

→ scaling 이 partial 해결, low-resource 여전히 문제.

**Fundamental limit?**

**Yes (some aspects)**:
- Cultural / contextual nuance: linguistic data 만으론 부족
- Truly low-resource: data 자체 부족
- Tokenizer bias (Petrov 2023): efficiency inequality

**No (other aspects)**:
- Capacity: 더 큰 model 로 해결 가능
- Negative transfer: better training schemes
- Vocabulary: larger shared vocab 또는 per-language

**Solutions**:

**(1) Hybrid**:
- Multilingual base + per-language fine-tune
- Best of both worlds

**(2) Cross-lingual data augmentation**:
- Back-translation, multilingual masking
- Low-resource 의 effective data 증가

**(3) Language family models**:
- Indo-European specific, CJK specific 등
- → curse 완화, sharing 유지

**Future direction**:

- Multimodal grounding (vision, audio): cultural nuance 의 complementary signal
- Specialized cultural adaptation
- Fairness-aware multilingual training

**결론**:

- *"Curse"* 가 partial fundamental, partial solvable
- Scaling 이 mitigation 의 main lever
- 그러나 fairness 와 quality equity 의 design choice
- *"Universal model"* 의 ideal vs practical limits

**Open question (2024)**:

- 100M+ language model 의 limits
- Language extinction (~3000 languages 위험) 의 NLP role
- Cultural appropriation vs preservation
- AI fairness 의 multilingual dimension

→ multilingual NLP 가 ML ethics 의 critical area.

</details>

---

<div align="center">

[◀ 이전](./02-extrinsic-evaluation.md) | [📚 README](../README.md) | [다음 ▶](./04-bridge-to-pretrained-lm.md)

</div>
