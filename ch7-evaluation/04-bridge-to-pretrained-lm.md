# 04. Static Embedding 의 한계와 Pretrained LM 으로의 진화

## 🎯 핵심 질문

- Static embedding (Word2Vec, GloVe, FastText) 의 **3 fundamental 한계** — polysemy, context-blindness, sentence-level 부재 — 가 어떻게 NLP 의 next phase 의 motivation 이 되었는가?
- **ELMo (Peters 2018)** 의 contextual embedding 이 이 한계를 어떻게 부분 해결했는가?
- **BERT (Devlin 2019)** 의 Transformer + Masked LM 이 어떻게 NLP 의 paradigm shift 가 되었는가?
- **GPT (Radford 2018)** 의 causal LM 이 BERT 와 어떻게 complementary 인가?
- 이 NLP Foundations 레포가 *"Pretrained LM Deep Dive"* 의 직접 prerequisite 인 이유?

---

## 🔍 왜 Static Embedding 이 LLM Era 의 Foundation 인가

NLP 의 evolution (2013-2024):

```
2013: Word2Vec (Mikolov)        ── Distributional embedding 의 첫 success
2014: GloVe (Pennington)        ── Matrix factorization 통합
2015: PPMI + SVD baseline (Levy) ── 이론적 unification
2016: char-CNN (Kim)            ── Char-aware features
2017: FastText (Bojanowski)     ── Subword embedding
2018: ELMo (Peters)             ── Contextual embedding 의 breakthrough
2018: BERT (Devlin)             ── Transformer + MLM 의 paradigm shift
2018: GPT-1 (Radford)           ── Causal LM 의 alternative
2019: GPT-2, RoBERTa, T5
2020: GPT-3, scaling laws
2022: ChatGPT, InstructGPT
2023: GPT-4, Claude, Gemini
2024: Multimodal LLM
```

각 step 이 previous 의 limitation 해결:
- Word2Vec → ELMo: polysemy
- ELMo → BERT: bidirectional + Transformer
- BERT → GPT-3: scale + emergence
- GPT-3 → ChatGPT: alignment + RLHF

이 문서는 Static embedding 의 한계를 정리하고, Pretrained LM 으로의 transition 을 다룹니다. **다음 레포 (Pretrained LM Deep Dive)** 의 출발점.

---

## 📐 수학적 선행 조건

- [Ch1-Ch7 의 모든 내용] — distributional embedding 의 전체 흐름
- [Ch6-04 char-CNN/ELMo Bridge](../ch6-fasttext/04-charcnn-elmo-bridge.md) — ELMo 의 introduction
- (다음 레포): Transformer architecture, attention, pretraining objectives

---

## 📖 직관적 이해

### Static Embedding 의 3 한계

**(1) Polysemy (다의어)**:

*bank* 가 두 의미:
- "river bank" — 강가
- "bank account" — 은행

Static: single vector $\vec{bank}$ — 두 의미 의 average.

→ 정확한 sense distinguish 불가.

**(2) Context-blindness**:

같은 word 가 같은 vector 항상:
- *"I am running"* 의 *running* 
- *"running away"* 의 *running*
- *"running for office"* 의 *running*
- → 다른 의미인데 같은 vector

**(3) Sentence-level representation 부재**:

document/sentence 의 의미 = 단어 vectors 의 평균?
- *"The cat sat on the mat."* vs *"The mat sat on the cat."* — 같은 평균 vector
- → compositional semantics 부재

### Contextual Embedding 의 해결 (ELMo, BERT)

같은 word 도 context 마다 다른 vector:
- *bank* in *"river bank"* → 위치 의미의 vector
- *bank* in *"bank account"* → 금융 의미의 vector

Architecture:
- BiLSTM (ELMo) 또는 Transformer (BERT) 가 sequence 처리
- 각 position 의 hidden state 가 context-aware representation
- → polysemy 자동 해결

### 그림: 30 년의 NLP Evolution

```
1990s: Hand-crafted features
       │
       ▼ Statistical learning
2000s: HMM, CRF
       │
       ▼ Neural networks
2008: Collobert SENNA (multi-task NN)
       │
       ▼ Distributed representation
2013: Word2Vec, GloVe (static)
       │
       ▼ Subword
2017: FastText (subword embedding)
       │
       ▼ Contextual
2018: ELMo, BERT, GPT (pretrained LM)
       │
       ▼ Scale
2020: GPT-3 (175B)
       │
       ▼ Alignment
2022: ChatGPT, RLHF
       │
       ▼ Multimodal
2023: GPT-4V, Claude 3, Gemini
       │
       ▼ ...
2024+: ?
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Static Embedding 의 3 한계

**(1) Polysemy**: word $w$ 의 multiple senses $s_1, s_2, \ldots$ 가 single vector:
$$
\vec{w}_{\text{static}} = \frac{1}{n} \sum_i n_i \vec{s_i}
$$
(corpus 빈도 가중 평균.)

**(2) Context-blindness**:
$$
\text{embed}(w, \text{ctx}_1) = \text{embed}(w, \text{ctx}_2) = \vec{w}_{\text{static}}
$$
context 무관 하게 동일.

**(3) No sentence-level**:
$$
\vec{S}_{\text{naive}} = \frac{1}{T} \sum_t \vec{w_t}
$$
order, syntax, compositional semantics 무시.

### 정의 4.2 — Contextual Embedding (Peters 2018, Devlin 2018)

$$
\vec{w}(\text{ctx}) = f(w_1, w_2, \ldots, w_T)_{\text{position of } w}
$$

여기서 $f$ 는:
- ELMo: BiLSTM + char-CNN
- BERT: Transformer
- GPT: Transformer (causal)

→ **same word 의 different vectors** for different contexts.

### 정의 4.3 — Pretrained LM Pipeline

**Step 1 — Pretraining**:
- Large corpus (Wikipedia + BookCorpus + Web)
- Self-supervised objective (MLM, CLM)
- Universal representation 학습

**Step 2 — Fine-tuning** (또는 zero/few-shot):
- Task-specific labeled data
- Lower learning rate
- Task-specific head 추가

→ ImageNet style transfer learning 의 NLP 변형.

### 정의 4.4 — Pretraining Objectives

**Masked Language Model (BERT)**:
$$
\mathcal{L}_{\text{MLM}} = -\sum_{t \in M} \log p(w_t \mid w_{\setminus M})
$$
random 15% tokens 를 mask, predict.

**Causal Language Model (GPT)**:
$$
\mathcal{L}_{\text{CLM}} = -\sum_t \log p(w_t \mid w_{<t})
$$
left-to-right autoregressive (Ch1-01 의 chain rule).

**Next Sentence Prediction (BERT, original)**:
- Two sentences pair → predict if A follows B
- Later removed (RoBERTa)

### 정의 4.5 — In-Context Learning (GPT-3+)

**Zero-shot**:
```
Translate English to French: "Hello" → 
```
→ model output: "Bonjour"

**Few-shot**:
```
sea otter → loutre de mer
peppermint → menthe poivrée
plush giraffe → girafe en peluche
cheese → 
```
→ model output: "fromage"

→ no fine-tuning, in-context examples 만으로 task 학습.

---

## 🔬 정리와 증명

### 정리 4.1 (Polysemy 의 정량적 영향)

word $w$ 의 senses $\{s_1, s_2\}$, frequencies $p_1, p_2$:
$$
\vec{w}_{\text{static}} = p_1 \vec{s_1} + p_2 \vec{s_2}
$$

**Cosine to specific sense**:
$$
\cos(\vec{w}_{\text{static}}, \vec{s_1}) = \frac{p_1 \lVert \vec{s_1} \rVert + p_2 \vec{s_1} \cdot \vec{s_2}/\lVert \vec{s_1} \rVert}{\lVert \vec{w}_{\text{static}} \rVert}
$$

→ majority sense 에 closer, minority sense 에 distant.

**Empirical (Reisinger & Mooney 2010)**:
- Multi-sense embeddings 가 single static 보다 sense-specific tasks 에서 우수
- → polysemy 의 정량적 영향 입증

### 정리 4.2 (BERT 의 Layer-wise Linguistic Information)

Tenney 2019, Hewitt 2019 의 분석:
- Layer 1-3: morphology, POS
- Layer 4-8: syntax, dependency
- Layer 9-12: semantics, pragmatics

→ Transformer 의 implicit linguistic learning, *"NLP pipeline 의 emergent"*.

### 정리 4.3 (Scaling Law of LLM, Kaplan 2020)

LM 의 test loss $L$ 와 parameters $N$, data $D$, compute $C$:
$$
L(N) \approx L_\infty + (N_c / N)^{\alpha_N}
$$
$$
L(D) \approx L_\infty + (D_c / D)^{\alpha_D}
$$
$$
L(C) \approx L_\infty + (C_c / C)^{\alpha_C}
$$

→ **power law** scaling: 더 큰 model + 더 많은 data + 더 많은 compute → systematically better.

**Implication**: GPT-3 (175B), GPT-4 (~1.7T?), Claude 3, Gemini 의 emergence.

### 정리 4.4 (Emergent Abilities — Wei 2022)

LLM scale 이 일정 threshold 넘으면 새 abilities emerge:
- Chain-of-thought reasoning
- In-context learning
- Few-shot transfer
- Code generation
- Math reasoning

→ **scale 이 새 capability 의 enabler**.

---

## 💻 Python 비교 검증

### 실험 1 — Static vs Contextual on polysemy

```python
import torch
from transformers import AutoTokenizer, AutoModel

# Load BERT
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
model = AutoModel.from_pretrained('bert-base-uncased')

def get_word_embedding(sentence, target_word):
    """BERT 의 contextual embedding."""
    tokens = tokenizer.tokenize(sentence)
    target_pos = tokens.index(target_word) if target_word in tokens else -1
    if target_pos < 0: return None
    
    inputs = tokenizer(sentence, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Last layer hidden states, target position (skip CLS)
    return outputs.last_hidden_state[0, target_pos + 1, :].numpy()

# Polysemy test
sent1 = "I sat by the river bank."
sent2 = "Deposit the money at the bank."
sent3 = "The bank of the river was muddy."

emb1 = get_word_embedding(sent1, 'bank')
emb2 = get_word_embedding(sent2, 'bank')
emb3 = get_word_embedding(sent3, 'bank')

import numpy as np
def cos_sim(v1, v2):
    return v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2))

print('BERT contextual embedding for "bank":')
print(f'  cos(river bank 1, bank account) = {cos_sim(emb1, emb2):.3f}')
print(f'  cos(river bank 1, river bank 2) = {cos_sim(emb1, emb3):.3f}')

# Expected:
# Different senses: cos < 0.6
# Same sense: cos > 0.85
# → BERT 가 polysemy 자동 해결
```

### 실험 2 — Word2Vec vs BERT 비교 (가상 results)

```python
results = {
    'Method': ['Word2Vec (static)', 'GloVe (static)', 'FastText (static)',
               'ELMo (contextual)', 'BERT-base', 'BERT-large', 'GPT-3'],
    'Polysemy resolution': ['No', 'No', 'No', 'Partial', 'Yes', 'Yes', 'Yes'],
    'Context-aware': ['No', 'No', 'No', 'Yes', 'Yes', 'Yes', 'Yes'],
    'Sentence representation': ['Avg', 'Avg', 'Avg', 'Layer combine', '[CLS] token', '[CLS] token', 'Hidden state'],
    'GLUE avg': [60, 62, 63, 71, 82, 84, 85],
    'Emergence (few-shot)': ['No', 'No', 'No', 'No', 'No', 'Limited', 'Yes'],
}

import pandas as pd
df = pd.DataFrame(results)
print(df.to_string(index=False))
```

### 실험 3 — In-context learning 시뮬레이션 (GPT-style)

```python
# GPT-3+ 의 few-shot capability 시뮬레이션
prompts = [
    {
        'task': 'Sentiment classification (zero-shot)',
        'prompt': '''Classify sentiment as positive or negative.

Text: "This movie was amazing!"
Sentiment:'''
    },
    {
        'task': 'Sentiment classification (few-shot)',
        'prompt': '''Classify sentiment as positive or negative.

Text: "I loved this book!"
Sentiment: positive

Text: "Worst movie ever."
Sentiment: negative

Text: "This restaurant was fantastic!"
Sentiment:'''
    },
    {
        'task': 'Translation (few-shot)',
        'prompt': '''Translate English to French.

cat → chat
dog → chien
house → maison
tree →'''
    },
]

# 가상 LLM output:
expected_outputs = ['positive', 'positive', 'arbre']

print('LLM In-context learning examples:')
for p, exp in zip(prompts, expected_outputs):
    print(f'\nTask: {p["task"]}')
    print(f'Expected output: {exp}')
    # Real: API call to GPT-3, Claude, etc.
```

### 실험 4 — Static embedding 의 Final Position 정리

```python
# Static embeddings 의 use cases (2024)
use_cases = {
    'Production LLM (chatbot)': 'BERT/GPT-based',
    'NER, QA, sentiment': 'BERT-based',
    'Sentence embedding': 'Sentence-BERT, SimCSE',
    'Cross-lingual': 'XLM-R, mBERT',
    'Quick prototyping': 'FastText 또는 BERT-distilled',
    'Latency-critical': 'FastText, DistilBERT',
    'Massive class count': 'FastText with hierarchical softmax',
    'Educational baseline': 'Word2Vec, GloVe',
    'Specialized domain (small data)': 'Domain-specific fine-tuned BERT',
    'Open-source LLM': 'LLaMA, Mistral, BLOOM',
    'Closed-source LLM': 'GPT-4, Claude, Gemini',
}

print('NLP의 modern landscape (2024):')
for task, model in use_cases.items():
    print(f'  {task:<35s} → {model}')
```

---

## 🔗 실전 활용 — 다음 단계

### 1. Pretrained LM Deep Dive (직접 후속)

- ELMo, BERT, GPT, T5, RoBERTa, ALBERT, ELECTRA, ...
- Contextual embedding 의 자세한 architecture
- Pretraining objectives 의 비교
- Fine-tuning techniques

### 2. Transformer Deep Dive

- Self-attention, multi-head attention
- Position encoding, layer normalization
- Pre-LN vs Post-LN
- Scaling law

### 3. LLM Pretraining Deep Dive

- GPT-3, Chinchilla, LLaMA, PaLM
- Scaling laws, data curation, mixture of experts
- Tokenization at scale

### 4. RLHF · Alignment Deep Dive

- InstructGPT, ChatGPT, Constitutional AI
- Reward modeling, PPO, DPO
- Safety, helpfulness, honesty

### 5. Multimodal LLM

- CLIP, DALL-E, GPT-4V, Claude 3
- Vision-language alignment
- Embodied AI

---

## ⚖️ 가정과 한계 — Static Embedding 의 Final Word

| 한계 | 해결 (modern) |
|------|--------------|
| Polysemy | Contextual embedding (ELMo, BERT) |
| Context-blindness | Self-attention (Transformer) |
| Sentence-level 부재 | Sentence-BERT, [CLS] pooling |
| Linguistic structure 부재 | BERTology probing |
| Multilingual gap | XLM-R, mBERT, LLM |
| Bias (Bolukbasi 2016) | Debiasing, RLHF, alignment |
| Compositional semantics | Transformer 의 attention |
| Fixed vocabulary | Subword (BPE, SentencePiece) |
| Static knowledge | LLM 의 emergent in-context learning |

→ **Static embedding 이 NLP 의 foundation 이지만 LLM era 에서 superseded**.

---

## 📌 핵심 정리

| Era | Representative | Approach | Capability |
|-----|----------------|----------|------------|
| Pre-2013 | LSA, PMI | Count-based | Word similarity |
| 2013-2017 | Word2Vec, GloVe, FastText | **Static distributed** | Distributional semantics |
| 2018 | ELMo | Contextual + LSTM | Polysemy |
| 2018-2020 | BERT, GPT-1, GPT-2 | **Pretrained Transformer** | NLU + generation |
| 2020-2022 | GPT-3, T5, Chinchilla | **Massive scale** | Few-shot, emergent |
| 2022-2024 | ChatGPT, GPT-4, Claude | **RLHF + alignment** | Conversational AI |
| 2024+ | Multimodal, agentic | **Vision + reasoning** | General intelligence? |

**이 NLP Foundations 레포의 위치**:
- Distributional embedding (Word2Vec, GloVe, FastText) — Pretrained LM 의 직접 prerequisite
- 다음 레포: **Pretrained LM Deep Dive** — ELMo → BERT → GPT 의 자세한 derivation

---

## 🤔 생각해볼 문제

**문제 1** (기초): Static embedding 의 *"polysemy"* 한계 — *"bank"* 의 vector 가 두 의미 의 평균 — 가 sentence "I deposit money at the bank" 의 understanding 에 어떤 영향?

<details>
<summary>해설</summary>

**Static embedding 의 처리**:

Sentence: *"I deposit money at the bank"*
- 단어 vectors: $[\vec{I}, \vec{deposit}, \vec{money}, \vec{at}, \vec{the}, \vec{bank}_{\text{static}}]$
- $\vec{bank}_{\text{static}} = p_{\text{river}} \vec{bank}_{\text{river}} + p_{\text{money}} \vec{bank}_{\text{money}}$
- → bank 의 vector 가 두 의미 의 mixture

**Sentence-level aggregation**:

평균 (BoW):
$$
\vec{S} = \frac{1}{T} \sum_t \vec{w_t}
$$

→ *"deposit", "money", "at"* 의 financial context 가 강함, 그러나 *bank* 의 vector 가 noise 로 작용 (river 의미의 contribution).

**Sentiment / classification 의 영향**:

만약 task 가 *"financial activity detection"*:
- Word2Vec + BoW: $\vec{S}$ 의 일부가 river 의미 → confidence 약함
- BERT contextual: *bank* 의 vector 가 *"deposit money"* context 에 따라 financial 의미만 → strong financial activity

**Empirical impact**:

- WSD (Word Sense Disambiguation) task: static embedding ~65%, BERT ~85%
- Reading comprehension: static + BiLSTM ~70 EM, BERT ~90 EM
- → 큰 quality 격차

**근본적 한계**:

- Single vector per word type 의 가정
- Distributional learning 의 limit (frequency-weighted average)
- → architectural change 필요 (contextual encoder)

**ELMo / BERT 의 해결**:

- *bank* in *"river bank"* → vector A
- *bank* in *"bank account"* → vector B
- Different vectors → 정확한 sense

**Modern LLM**:

- GPT-4 의 prompt understanding: *"bank"* in different contexts 자동 distinguish
- Reasoning: financial vs natural context 의 explicit awareness

**Lessons**:

- Static embedding 의 *"good enough for many tasks"* 의 specific limit
- Polysemy-heavy tasks (WSD, reading comprehension) 에서 contextual 의 필수
- LLM era 에서 polysemy 가 거의 trivial (architectural breakthrough)

**Practical recommendation**:

- Quick prototyping, distributional similarity: static OK
- Production NLU: contextual (BERT, GPT)
- Polysemy-aware tasks: BERT 또는 specialized WSD model

</details>

**문제 2** (심화): BERT 의 *"masked LM"* objective 가 ELMo 의 *"forward + backward separately"* 보다 우수한 이유 — true bidirectional 의 의미는?

<details>
<summary>english **ELMo (Peters 2018)**:

- Forward LSTM: $p(w_t \mid w_{<t})$
- Backward LSTM: $p(w_t \mid w_{>t})$
- Concatenate hidden states for representation
- → "shallow bidirectional" — separate training, joint use

**BERT (Devlin 2018)**:

- Masked LM: random 15% mask, predict from both directions
- $p(w_t \mid w_{\setminus t})$ — full bidirectional context
- → "deep bidirectional" — joint training

**왜 deep bidirectional 이 더 우수?**

**(1) Joint optimization**:

- ELMo: forward + backward 각각 own objective
- BERT: single objective with full context
- → BERT 가 information 의 더 좋은 integration

**(2) Information richness**:

- ELMo 의 forward pass 는 future 를 못 봄
- BERT 의 attention 은 모든 position 의 information 사용
- → richer representation per position

**(3) Standard NLU benchmark**:

- GLUE: ELMo ~71, BERT-base ~82
- Significant gap (10+ points)

**그러나 BERT 의 trade-off**:

**Problem 1 — Train-test mismatch**:
- 학습 시: 15% tokens masked
- Inference: no masking
- → distribution shift

**Problem 2 — Generation 어려움**:
- BERT 는 encoder, 좋은 generation 어려움
- GPT 의 causal LM 이 generation 우위

**Modern variations**:

**RoBERTa** (Liu 2019):
- BERT 의 hyperparameter tuning
- More data, longer training, no NSP
- → improved, but architecturally same

**ALBERT** (Lan 2019):
- Parameter sharing
- Smaller, faster
- → efficient BERT

**ELECTRA** (Clark 2020):
- Replaced token detection (instead of MLM)
- More efficient pretraining

**T5** (Raffel 2019):
- Encoder-decoder, text-to-text
- Both bidirectional encoding + autoregressive decoding

**GPT** (Radford):
- Causal LM (no masking)
- Generation-friendly
- Scaling 으로 NLU 도 우수 (GPT-3+)

**Modern unification**:

- BERT family (encoder-only): NLU
- GPT family (decoder-only): Generation + NLU (large scale)
- T5 family (encoder-decoder): Both
- → 다양한 architectures 의 specific strengths

**Lessons**:

1. **True bidirectional > pseudo-bidirectional**: ELMo → BERT 의 architectural improvement
2. **Joint training > separate training**: integration 의 importance
3. **Trade-offs**: bidirectional NLU vs generation
4. **Scale eventually unifies**: GPT-4 의 strong NLU, BERT-style 의 generation gap 좁아짐

**Practical recommendation**:

- NLU (classification, NER, QA): BERT family
- Generation (chatbot, summarization): GPT family
- Multitask: T5 family
- General LLM: GPT-class with scale

**결론**:

- BERT 의 deep bidirectional 이 ELMo 의 separate 보다 architectural breakthrough
- Modern era 에서 다양한 architectures 의 specific niche
- Scale 이 architectural difference 잠식 — LLM 의 *"all-purpose"* capability

</details>

**문제 3** (논문 비평): *"NLP 의 evolution"* — Word2Vec (2013) → BERT (2018) → GPT-3 (2020) → ChatGPT (2022) — 의 5년 cycle 이 *"too fast"*. Modern 학습자에게 어떤 방식이 best?

<details>
<summary>english Modern NLP 학습의 도전**:

- 새 paper 매주 발표
- Architectures 의 빠른 evolution
- 무엇을 깊이 학습, 무엇을 skip?

**역사적 흐름의 가치**:

**Why study Word2Vec / GloVe / FastText (2024)?**:

1. **Foundational understanding**: distributional hypothesis 의 mathematical instantiation
2. **Conceptual clarity**: simple model 이 complex idea 의 best teaching tool
3. **Modern inheritance**: Word2Vec 의 idea (PMI MF) 가 Transformer 에 implicit
4. **Hyperparameter intuition**: window, dim, negative samples 의 empirical lessons
5. **Production niche**: latency-critical, low-resource use cases

**Why not skip directly to BERT/GPT?**:

- BERT 의 black-box understanding
- *"Why does this work?"* 의 답 못 찾음
- Hyperparameter 의 magic numbers 모름
- Future evolution 예측 어려움

**Recommended learning path**:

**Foundation (이 레포)**:
1. Probability, Information Theory, Linear Algebra basics
2. Distributional hypothesis (Ch2)
3. Word2Vec, GloVe (Ch3, Ch4)
4. Subword tokenization (Ch5)
5. FastText, char-CNN (Ch6)
6. Evaluation methods (Ch7)

**Intermediate (다음 레포)**:
7. ELMo, BERT, GPT (Pretrained LM Deep Dive)
8. Transformer (architecture deep dive)
9. Fine-tuning, transfer learning

**Advanced**:
10. Scaling laws, GPT-3+
11. RLHF, alignment, ChatGPT
12. Multimodal LLM

**Time investment estimates**:

- Foundation (1-3): 1-2 months (이 레포)
- Intermediate (4-6): 1-2 months
- Advanced (7-9): ongoing

**Modern learner 의 challenge**:

- LLM 의 black box understanding 의 risk
- *"Just use ChatGPT"* 의 trap (engineering 의 deep understanding 부족)
- Critical thinking 의 importance (모든 hype 신뢰 X)

**Why deep understanding matters**:

- Better prompt engineering (mechanism 이해)
- Effective debugging (failure mode 의 understanding)
- Innovation potential (new ideas 의 fundamentals)
- Career longevity (LLM 후 next paradigm 도 fundamentals 기반)

**Modern resource recommendations**:

- 이 series 의 deep dive repos
- Papers (Mikolov 2013, Devlin 2018, Brown 2020)
- Anthropic / OpenAI 의 technical blog
- Hugging Face course
- Stanford CS224N (lectures)

**Career advice (NLP 2024)**:

- Foundation 의 deep understanding (1-2 years)
- Modern LLM 의 hands-on (ongoing)
- Research direction 또는 production engineering 의 specialization

**결론**:

- Fast evolution 가 *"skip foundation"* 의 excuse 아님
- Foundation 의 deep understanding 이 modern era 의 effective navigator
- 이 NLP Foundations 레포 → Pretrained LM Deep Dive → LLM Pretraining Deep Dive 의 progression
- Lifelong learning 의 mindset

**Final encouragement**:

- *"Don't be intimidated by the speed of change"*
- Foundation 의 timeless lessons
- 매년 새 model 도 결국 같은 distributional learning, scaling, alignment 의 patterns
- → solid foundation 이 best long-term investment

</details>

---

## 🎓 이 레포의 마지막 메시지

NLP Foundations Deep Dive 의 32개 문서를 통해:

1. **Language Modeling** (Ch1): N-gram, perplexity, smoothing 의 statistical foundation
2. **Distributional Semantics** (Ch2): Harris 1954 의 hypothesis 가 PMI · LSA 로 수식화
3. **Word2Vec** (Ch3): Skip-gram, Negative Sampling, Levy 의 implicit MF unification
4. **GloVe** (Ch4): Pennington 의 ratio formulation 한 줄 유도
5. **Subword Tokenization** (Ch5): BPE, WordPiece, Unigram, SentencePiece 의 LLM 기반
6. **FastText** (Ch6): Subword embedding, char-CNN, ELMo 의 contextual bridge
7. **Evaluation** (Ch7): Intrinsic, Extrinsic, Multilingual, 그리고 Pretrained LM 으로의 transition

→ **다음 레포**: [Pretrained LM Deep Dive](https://github.com/iq-ai-lab/pretrained-lm-deep-dive)

ELMo → BERT → GPT → LLM 의 자세한 derivation 으로 modern NLP 의 깊은 이해를 이어가세요.

---

<div align="center">

[◀ 이전](./03-multilingual-embeddings.md) | [📚 README](../README.md) | [다음 ▶](../README.md)

**🎉 NLP Foundations Deep Dive 완주 축하합니다! 🎉**

</div>
