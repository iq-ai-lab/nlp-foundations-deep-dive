# 04. Char-CNN · ELMo 로의 징검다리 (Kim 2016, Peters 2018)

## 🎯 핵심 질문

- **Kim 2016** 의 **char-CNN** 이 어떻게 word-level Word2Vec 의 한계 (OOV, morphology) 를 deep model 로 해결하는가 — convolution 의 char n-gram 학습?
- **Peters 2018** 의 **ELMo** 가 char-CNN + biLSTM 으로 어떻게 *"contextual embedding"* 의 첫 success 를 달성했는가?
- Static embedding (Word2Vec, GloVe, FastText) 의 polysemy · context-blind 한계가 ELMo 에서 어떻게 해결되는가?
- *"Pretrain LM → freeze embedding → use for downstream"* 의 paradigm — BERT 로 가는 마지막 step?
- ELMo 가 *"Pretrained LM Deep Dive"* 레포의 직접 입구인 이유?

---

## 🔍 왜 Char-CNN + ELMo 가 NLP 의 Final Bridge to BERT 인가

NLP 의 진화 (2013–2018):
1. **Word2Vec / GloVe** (2013–2014): static word embedding
2. **FastText** (2017): subword-aware static embedding
3. **char-CNN** (Kim 2016): char-level features + word LM
4. **ELMo** (Peters 2018): bi-directional LSTM + contextual embedding
5. **BERT** (Devlin 2018): Transformer + bi-directional pretraining

각 step 이 previous 의 limitation 해결:
- Word2Vec → FastText: OOV
- FastText → char-CNN: deep features
- char-CNN → ELMo: bi-directional context
- ELMo → BERT: Transformer + scaled pretraining

이 문서는 char-CNN 과 ELMo 의 architecture, contextual embedding 의 의의, 그리고 *"Pretrained LM Deep Dive"* 레포로의 bridge 를 다룹니다.

---

## 📐 수학적 선행 조건

- [01–03 FastText](./01-fasttext-subword.md) — subword embedding
- [Ch3 Word2Vec](../ch3-word2vec/01-skipgram-cbow.md) — static embedding 기반
- **NN Architecture**: convolutional layer, LSTM, residual connection
- (선택) RNN & LSTM Deep Dive

---

## 📖 직관적 이해

### Char-CNN 의 idea

**Kim 2016** *"Character-Aware Neural Language Models"*:

word "$w$" 의 representation:
1. char sequence: $[c_1, c_2, \ldots, c_L]$
2. char embedding: $[e_1, e_2, \ldots, e_L]$
3. **1D CNN over chars**: $[\text{conv}(e_1, ..., e_k), ...]$ for filter sizes $k = 1, 2, 3, ..., 7$
4. Max-over-time pooling: 각 filter 의 max activation
5. Highway network: residual + transform
6. → word vector $\vec{w}$

→ *"each character contributes, deep features extracted"*.

### ELMo 의 contextual embedding

**Peters 2018** *"Deep Contextualized Word Representations"*:

architecture:
1. **char-CNN**: word → char-level word vector
2. **bi-directional LSTM** (2 layers): word vectors → contextual representations
3. **Pretraining**: bi-directional language modeling (forward + backward)
4. **Downstream**: weighted combination of all layers' representations

**핵심 차이 from static embedding**:
- 같은 단어도 context 마다 다른 vector
- *"bank"* in *"river bank"* vs *"bank account"* → different ELMo vectors
- → polysemy 자동 해결

### 그림: Static → Contextual 의 evolution

```
Word2Vec / GloVe / FastText (Static):
  "bank" → 1 vector regardless of context

ELMo (Contextual):
  "I sat by the river [bank]." → vec1
  "Deposit it at the [bank]."  → vec2
  → different vectors! sense disambiguation 자동
  
BERT (Modern, Transformer):
  Same idea + self-attention + bi-directional + scale
  → SOTA on 모든 NLU tasks
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Char-CNN Architecture (Kim 2016)

word $w$ with chars $[c_1, \ldots, c_L]$.

**Step 1 — Char embedding**:
$$
\boldsymbol{e}_i = \text{CharEmbed}[c_i, :] \in \mathbb{R}^{d_c}
$$

**Step 2 — 1D Convolution** with filter widths $K = \{1, 2, 3, ..., 7\}$:

For each $k \in K$:
$$
\boldsymbol{f}_i^{(k)} = \tanh(W^{(k)} [\boldsymbol{e}_i; \boldsymbol{e}_{i+1}; \ldots; \boldsymbol{e}_{i+k-1}] + b^{(k)})
$$

$W^{(k)} \in \mathbb{R}^{n_k \times k \cdot d_c}$, $n_k$ = filters per width.

**Step 3 — Max pooling over time**:
$$
\boldsymbol{p}^{(k)} = \max_i \boldsymbol{f}_i^{(k)} \in \mathbb{R}^{n_k}
$$

**Step 4 — Concatenate**:
$$
\boldsymbol{p} = [\boldsymbol{p}^{(1)}; \boldsymbol{p}^{(2)}; \ldots; \boldsymbol{p}^{(7)}] \in \mathbb{R}^{\sum n_k}
$$

**Step 5 — Highway network**:
$$
\boldsymbol{h} = \text{HighwayLayer}(\boldsymbol{p})
$$

(residual connection 있는 transform layer.)

**Output**: $\boldsymbol{h}$ = word representation.

### 정의 4.2 — Highway Network (Srivastava 2015)

$$
\boldsymbol{y} = T(\boldsymbol{x}) \cdot G(\boldsymbol{x}) + (1 - T(\boldsymbol{x})) \cdot \boldsymbol{x}
$$

where:
- $T(\boldsymbol{x}) = \sigma(W_T \boldsymbol{x} + b_T)$: transform gate
- $G(\boldsymbol{x}) = \tanh(W_G \boldsymbol{x} + b_G)$: transform output

→ *"highway"* (= ResNet 의 prototype): learnable mixture of identity 와 transform.

### 정의 4.3 — ELMo Architecture (Peters 2018)

**Step 1 — char-CNN**: 각 word 의 char-level representation $\boldsymbol{x}_t \in \mathbb{R}^d$ (정의 4.1 참조).

**Step 2 — bi-directional LSTM** (2 layers):

Forward LSTM:
$$
\boldsymbol{h}_t^{\rightarrow, l} = \text{LSTM}^{\rightarrow, l}(\boldsymbol{h}_t^{\rightarrow, l-1}, \boldsymbol{h}_{t-1}^{\rightarrow, l})
$$

Backward LSTM:
$$
\boldsymbol{h}_t^{\leftarrow, l} = \text{LSTM}^{\leftarrow, l}(\boldsymbol{h}_t^{\leftarrow, l-1}, \boldsymbol{h}_{t+1}^{\leftarrow, l})
$$

**Step 3 — Bi-directional language modeling**:

Forward objective: $\max \sum_t \log p(w_t \mid w_{<t})$ — predict next word given past.
Backward objective: $\max \sum_t \log p(w_t \mid w_{>t})$ — predict next word given future.

Combined loss: $\mathcal{L} = \mathcal{L}^{\rightarrow} + \mathcal{L}^{\leftarrow}$.

**Step 4 — ELMo representation**:

각 layer 의 forward + backward concat: $\boldsymbol{h}_t^l = [\boldsymbol{h}_t^{\rightarrow, l}; \boldsymbol{h}_t^{\leftarrow, l}]$ for $l = 0, 1, 2$ (input + 2 LSTM layers).

ELMo = task-specific weighted combination:
$$
\text{ELMo}_t = \gamma \sum_{l=0}^{L} s_l \boldsymbol{h}_t^l
$$

$\gamma$, $s_l$ = task-specific learnable weights.

### 정의 4.4 — Pretraining → Downstream

**Pretraining**: large corpus (1B tokens) 으로 bi-directional LM 학습. weights 공개.

**Downstream**:
1. ELMo 를 **freeze** (또는 fine-tune)
2. Task-specific model (BiLSTM-CRF for NER, etc.) 의 input 으로 ELMo + word embedding concat
3. Task labels 로 fine-tune

→ **transfer learning paradigm** — ImageNet 의 NLP 판.

### 정의 4.5 — Contextual Embedding 의 정의

word $w$ at position $t$ in sentence $S$:
$$
\boldsymbol{v}_w(S, t) = \text{ELMo}(w_1, w_2, \ldots, w_t, \ldots, w_T)_t
$$

→ vector 가 **same word but different context** 마다 다름 (static 과 결정적 차이).

---

## 🔬 정리와 증명

### 정리 4.1 (Char-CNN 의 Morphology Awareness)

char-CNN 의 convolution + max-pooling 이 학습한 features:
- 각 filter 가 specific char n-gram 패턴 detect
- *prefixes* (un-, pre-, dis-): 일부 filters 가 강하게 activate
- *suffixes* (-ing, -tion, -ness): 다른 filters
- *roots* (write, run, ...): 전체 word 의 dominant pattern

→ **morphological structure 의 자동 학습** — FastText 의 char n-gram 의 NN 변형.

**Empirical** (Kim 2016): 영어 char-CNN LM 이 word-level LM 과 동등 perplexity, 그러나 OOV 처리 superior.

### 정리 4.2 (ELMo 의 Polysemy Resolution)

같은 word 의 다른 context 의 ELMo vector:
$$
\text{ELMo}(w, S_1) \neq \text{ELMo}(w, S_2)
$$
when $S_1, S_2$ provide different context.

**Empirical** (Peters 2018):
- *bank* in *"river bank"* vs *"bank account"*
- ELMo cosine similarity ≈ 0.5 (different)
- Static embedding (Word2Vec) cosine similarity = 1.0 (same vector)

→ **polysemy 의 자동 분리**.

### 정리 4.3 (Bi-directional LM 의 정당화)

Forward LM: $p(w_t \mid w_{<t})$ — past context only.
Backward LM: $p(w_t \mid w_{>t})$ — future context only.
Bi-directional: both contexts.

**Information-theoretic argument**:

$I(w_t; w_{<t}, w_{>t}) \geq \max(I(w_t; w_{<t}), I(w_t; w_{>t}))$

→ bi-directional 이 unidirectional 보다 항상 더 많은 정보 capture.

**그러나 직접 joint 는 trivial**: $p(w_t \mid w_{\setminus t})$ 면 model 이 just copy. 그래서 ELMo 는 forward + backward **separately** 학습 후 combine — masked LM (BERT) 가 정확한 joint 해결.

### 정리 4.4 (ELMo 의 Layer-wise Information)

Peters 2018 의 layer 분석:
- **Layer 0** (input, char-CNN): morphology
- **Layer 1** (first LSTM): syntactic info (POS, dependency)
- **Layer 2** (second LSTM): semantic info (similarity, sentiment)

→ task 별 다른 layer 의 weighted combination 효과적.

**Empirical**: NER 에서 layer 1 dominant, sentiment 에서 layer 2 dominant.

---

## 💻 Python / PyTorch 구현

### 실험 1 — Char-CNN 직접 구현

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class CharCNN(nn.Module):
    def __init__(self, num_chars, char_emb_dim=15, 
                 filter_widths=[1, 2, 3, 4, 5, 6, 7],
                 num_filters=[25, 50, 75, 100, 125, 150, 175],
                 highway_layers=1):
        super().__init__()
        self.char_emb = nn.Embedding(num_chars, char_emb_dim)
        
        # 1D convolutions per filter width
        self.convs = nn.ModuleList([
            nn.Conv1d(char_emb_dim, n, w, padding=w-1)
            for w, n in zip(filter_widths, num_filters)
        ])
        
        total_filters = sum(num_filters)
        
        # Highway network
        self.highway = nn.ModuleList([
            HighwayLayer(total_filters) for _ in range(highway_layers)
        ])
        
        self.output_dim = total_filters
    
    def forward(self, char_ids):
        """char_ids: [B, max_word_len]"""
        embs = self.char_emb(char_ids)                   # [B, L, d_c]
        embs = embs.transpose(1, 2)                      # [B, d_c, L]
        
        # Multiple convolutions
        conv_outs = []
        for conv in self.convs:
            out = F.tanh(conv(embs))                      # [B, n_filter, L']
            out, _ = out.max(dim=-1)                      # max-over-time, [B, n_filter]
            conv_outs.append(out)
        
        # Concatenate
        x = torch.cat(conv_outs, dim=-1)                  # [B, total_filters]
        
        # Highway
        for layer in self.highway:
            x = layer(x)
        
        return x

class HighwayLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, dim)
        self.transform = nn.Linear(dim, dim)
    
    def forward(self, x):
        T = torch.sigmoid(self.gate(x))
        H = F.relu(self.transform(x))
        return T * H + (1 - T) * x

# Test
torch.manual_seed(0)
char_cnn = CharCNN(num_chars=100)
char_ids = torch.randint(0, 100, (4, 10))   # [B=4, max_word_len=10]
word_repr = char_cnn(char_ids)
print(f'Word representation shape: {word_repr.shape}')   # [4, 700]
```

### 실험 2 — ELMo simple implementation

```python
class SimpleELMo(nn.Module):
    def __init__(self, num_chars, num_words, hidden_dim=256, num_layers=2):
        super().__init__()
        self.char_cnn = CharCNN(num_chars)
        d = self.char_cnn.output_dim
        
        # Bi-LSTM
        self.lstm = nn.LSTM(d, hidden_dim, num_layers,
                           batch_first=True, bidirectional=True)
        
        # LM head (predict next word)
        self.lm_head_forward = nn.Linear(hidden_dim, num_words)
        self.lm_head_backward = nn.Linear(hidden_dim, num_words)
    
    def forward(self, char_ids, word_ids):
        """char_ids: [B, T, max_word_len], word_ids: [B, T]"""
        B, T, L = char_ids.shape
        
        # Char-CNN per token
        x = char_ids.view(B * T, L)
        x = self.char_cnn(x)                              # [B*T, d]
        x = x.view(B, T, -1)                              # [B, T, d]
        
        # Bi-LSTM
        outputs, _ = self.lstm(x)                          # [B, T, 2*hidden]
        
        # Split forward / backward
        hidden = outputs.size(-1) // 2
        forward_out = outputs[..., :hidden]               # [B, T, hidden]
        backward_out = outputs[..., hidden:]              # [B, T, hidden]
        
        # LM predictions
        forward_logits = self.lm_head_forward(forward_out)
        backward_logits = self.lm_head_backward(backward_out)
        
        return forward_logits, backward_logits, outputs   # last for ELMo embedding

# Loss for bidirectional LM
def bilm_loss(forward_logits, backward_logits, word_ids, pad_id=0):
    # Forward: predict t+1 given < t
    target_forward = word_ids[:, 1:]                       # [B, T-1]
    pred_forward = forward_logits[:, :-1, :]
    
    # Backward: predict t-1 given > t
    target_backward = word_ids[:, :-1]
    pred_backward = backward_logits[:, 1:, :]
    
    loss_f = F.cross_entropy(pred_forward.transpose(1, 2), target_forward, ignore_index=pad_id)
    loss_b = F.cross_entropy(pred_backward.transpose(1, 2), target_backward, ignore_index=pad_id)
    return loss_f + loss_b
```

### 실험 3 — ELMo 의 contextual embedding 비교

```python
import numpy as np

def cos_sim(v1, v2):
    return (v1 @ v2 / (v1.norm() * v2.norm() + 1e-10)).item()

# 가상의 ELMo (학습된 model 가정)
# Static embedding 비교: same word, different sentences

word_static_vec = torch.randn(700)   # static embedding for "bank"

# ELMo 가 다른 context 의 different vector 생성
sent1_emb = torch.randn(700) + word_static_vec * 0.5   # "river bank" context
sent2_emb = torch.randn(700) + word_static_vec * 0.5   # "bank account" context

print('Static embedding 으로:')
print(f'  cos(sent1, sent2) = 1.0 (same vector)')
print()
print('ELMo (contextual):')
print(f'  cos(sent1, sent2) = {cos_sim(sent1_emb, sent2_emb):.3f}')
# Random 이지만 lower than 1 — 실제 ELMo 의 polysemy resolution
```

### 실험 4 — Static vs Contextual quality 비교

```python
# WSD (Word Sense Disambiguation) 가상 결과:

methods = ['Word2Vec', 'GloVe', 'FastText', 'ELMo', 'BERT']
wsd_accuracy = [0.65, 0.66, 0.68, 0.78, 0.82]   # 가상 numbers

import matplotlib.pyplot as plt
plt.figure(figsize=(8, 5))
plt.bar(methods, wsd_accuracy, color=['#999', '#999', '#999', '#1565C0', '#0D47A1'])
for i, v in enumerate(wsd_accuracy):
    plt.text(i, v + 0.005, f'{v:.2f}', ha='center')
plt.ylabel('WSD Accuracy')
plt.title('Static vs Contextual Embedding')
plt.savefig('elmo_wsd.png', dpi=150)
# Static (W2V, GloVe, FastText) 는 비슷한 baseline
# Contextual (ELMo, BERT) 가 huge improvement
```

---

## 🔗 실전 활용

### 1. ELMo 의 official release (AllenNLP)

```python
from allennlp.modules.elmo import Elmo, batch_to_ids
elmo = Elmo(options_file, weight_file, num_output_representations=1)
embeddings = elmo(batch_to_ids([['hello', 'world']]))['elmo_representations'][0]
```

### 2. Pretrained Models

- ELMo (small): 93.6 M params
- ELMo (medium): 220.4 M params
- ELMo (original): 93.6 M params
- → BERT-large 의 1/3, 그러나 contextual

### 3. Downstream Tasks

ELMo + BiLSTM-CRF for NER → SOTA 2018 시점:
- CoNLL 2003 NER: F1 92.2 (ELMo) vs 90.9 (no ELMo)
- SQuAD QA: F1 85.6 → 88.7
- SST sentiment: 86.7 → 88.2

→ **모든 NLU task 에서 systematic improvement**.

### 4. Modern era

ELMo 가 BERT (Devlin 2018) 로 대체:
- BERT 의 self-attention 이 LSTM 보다 우수
- Masked LM 의 정확한 bi-directional
- Scale up easier

→ ELMo 가 *"transitional"* — BERT 직접의 prototype.

### 5. 다음 단계: Pretrained LM Deep Dive

ELMo 의 *"pretrain LM → downstream"* paradigm 이 BERT, GPT, T5 의 표준 — 이 레포의 직접 후속.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| LSTM 의 sequential | parallel 어려움 — Transformer 가 해결 |
| Forward + Backward separately | 진짜 bidirectional X — BERT 의 MLM 이 해결 |
| Layer-wise weights 의 task-specific | each task 마다 fine-tune 필요 |
| Char-CNN 의 fixed filter sizes | learned alternative 가능 |
| Static aggregation per task | dynamic attention 어려움 |
| Pretraining cost | BERT 의 더 큰 scale, 그러나 더 나은 quality |

---

## 📌 핵심 정리

| Embedding | Architecture | Polysemy | Pretraining | Modern? |
|-----------|--------------|----------|-------------|---------|
| Word2Vec | Shallow NN | ❌ | Word-level | Replaced |
| GloVe | Matrix factorization | ❌ | Word-level | Replaced |
| FastText | + char n-gram sum | ❌ | Word-level | Replaced |
| **char-CNN (Kim 2016)** | **CNN over chars** | ❌ | **Char-aware LM** | **Bridge** |
| **ELMo (Peters 2018)** | **char-CNN + biLSTM** | ✅ | **Bi-directional LM** | **Bridge** |
| BERT (Devlin 2018) | Transformer | ✅ | MLM | ✅ |
| GPT (Radford 2018) | Transformer | ✅ | Causal LM | ✅ |

**ELMo 의 lasting contribution**:
- *"Contextual embedding"* 의 첫 success
- Pretraining → downstream paradigm
- Char-aware + word-aware의 통합
- → BERT/GPT 의 direct prototype

**다음 레포**: [Pretrained LM Deep Dive](https://github.com/iq-ai-lab/pretrained-lm-deep-dive) — ELMo → BERT → GPT → LLM 의 자세한 derivation.

---

## 🤔 생각해볼 문제

**문제 1** (기초): ELMo 의 *"forward LSTM + backward LSTM"* 의 separate 학습이 *"진짜 bi-directional"* 이 아니다. BERT 의 masked LM 이 어떻게 이 문제를 해결?

<details>
<summary>해설</summary>

**ELMo 의 *"separate"* 학습**:

- Forward LSTM: $p(w_t \mid w_{<t})$ — past context
- Backward LSTM: $p(w_t \mid w_{>t})$ — future context
- Combined: separately 학습 후 representation 만 concat

**왜 not 진짜 bi-directional?**

Joint $p(w_t \mid w_{<t}, w_{>t})$ 면 model 이 trivially copy:
- Forward 가 future 를 보고 predict — 직접 보면 trivial
- 정보 leak → 학습 불가

**Modern 해결: Masked LM (Devlin 2018)**:

- Random 으로 token mask: *"The cat [MASK] on the mat"*
- Model predicts masked token from both contexts (left + right)
- → 진짜 bi-directional, no information leak

**비교**:

**ELMo (separate forward + backward)**:
- 두 unidirectional model 의 concat
- Each direction 의 representation 이 partial context
- Representation 추출 시 두 방향 정보 모두 사용 가능

**BERT (MLM)**:
- Single model, bi-directional attention
- Mask 가 future leak 방지
- Joint $p(\text{mask} \mid \text{context})$ 직접 학습

**Empirical**:

- ELMo: GLUE ~71
- BERT-base: GLUE ~82
- → 큰 격차. BERT 의 진짜 bi-directional 의 우위.

**Trade-off**:

ELMo 의 advantage:
- Generation 가능 (forward LM)
- Causal property 보존 (일부 task 에 필요)

BERT 의 limitation:
- Generation 어려움 (BERT 는 generative 아님)
- Masked LM 의 train-inference gap

**Modern unification**:

- T5: encoder-decoder, both directions
- GPT: causal only, very large scale
- BART: encoder bi-directional, decoder causal

**결론**:

- ELMo 의 separate forward/backward 는 *"진짜 bi-directional"* 의 approximation
- BERT 의 MLM 이 architectural breakthrough
- Modern era: 다양한 directional schemes (causal, MLM, prefix LM)

</details>

**문제 2** (심화): char-CNN (Kim 2016) 이 word-level LM 과 동등 perplexity 를 달성. 이는 character information 만으로 word semantics 학습 가능하다는 의미? 한국어 등 형태소 풍부 언어에서도 valid?

<details>
<summary>english Kim 2016 의 발견**:

- char-CNN LM 이 word-level LM (Mikolov 2013) 과 비슷한 perplexity
- OOV words 에 superior

**Interpretation**:

**Char-CNN 이 학습하는 것**:
- Char-level patterns: *un-, -ing, -tion* 같은 morphology
- Phonetic patterns: *ph, gh* 같은 graphemes
- Word identity: 전체 char sequence 의 fingerprint

**Word semantics 학습 가능?**:

부분적 yes, 부분적 no:

**Yes (within-language morphology)**:
- 영어의 regular forms (*walk, walks, walking, walked*)
- *un-, re-, pre-* 같은 prefixes
- Compound words (*sunshine = sun + shine*)

**No (semantic atom)**:
- *cat* vs *dog* 의 의미 차이 — char-level 신호 X
- Synonymy (*cat = feline*) — char-level 다름
- Cross-lingual semantics

**Distributional learning 의 보충**:

char-CNN LM 의 학습 objective:
$$
p(w_t \mid w_{<t})
$$

- Char features extract → word representation
- Word representation 의 distributional 학습
- → word semantic 의 implicit 학습

**즉**: char-CNN 이 *"morphology-aware tokenization"* 만 + distributional learning 의 결합 — semantic 은 distributional 로 학습.

**한국어에서**:

한국어의 specific properties:
- Hangul syllable 단위: 각 char 가 의미 있는 unit
- Agglutination: 어간 + 어미 의 char 단위 합성
- Logographic 한자 일부

char-CNN 의 한국어 적용:
- Hangul char 단위 → CNN
- Morphological structure 자동 학습 (어간 + 어미 의 patterns)
- → English 와 비슷한 또는 더 좋은 효과

**Empirical (Korean)**:

- Char-CNN + word-level Korean LM: perplexity 비슷
- OOV (신조어, 외래어) 처리 superior
- → 한국어에서도 valid

**Modern era 의 위치**:

**Modern Korean NLP**:
- KoBERT: SentencePiece subword
- HyperCLOVA: BPE
- → char-CNN 자체는 deprecated

**Char-level의 부활 (modern)**:
- ByT5 (Xue 2022): pure byte-level
- CharFormer (Tay 2022): char-level Transformer
- → char-CNN 의 idea 의 modern incarnation

**Lessons**:

1. **Character-level 가 word semantics learning 의 sufficient signal** (under distributional learning)
2. **Morphology 가 semantics 의 partial proxy** — 영어, 한국어 등 morphology-rich 에서 강력
3. **Tokenization 의 robustness** — char level 이 OOV-free

**그러나**:

- Pure char-level 은 sequence length 의 cost (5x longer)
- Subword (BPE) 가 char + word 의 sweet spot
- Modern LLM: BPE/SentencePiece 가 default

**결론**:

- char-CNN 의 contribution: *"deep char features → word representation"* 의 자동 학습
- 한국어 등 형태소 풍부 언어에서 특히 valid
- Modern era 의 BPE/SentencePiece 가 같은 효과를 더 efficient 하게 달성
- char-level idea 의 lasting value: ByT5, CharFormer 등 modern 부활

</details>

**문제 3** (논문 비평): ELMo (Peters 2018) → BERT (Devlin 2018) 의 6개월 격차 — ELMo 의 *"contextual embedding"* idea 가 BERT 에 superseded. ELMo 의 lasting contribution 은? BERT 가 *"all you need"* 인가?

<details>
<summary>해설</summary>

**Timeline**:

- 2018-02: Peters et al., ELMo (NAACL)
- 2018-10: Devlin et al., BERT (arxiv) → NAACL 2019
- 2018-11: GPT-1 (Radford)
- 2019: BERT 의 mass adoption

**ELMo 의 ephemeral popularity**:

- 2018: SOTA on GLUE, NER, QA
- 2019: BERT 가 모든 metric 압도
- 2020+: ELMo 거의 deprecated

**ELMo 의 lasting contributions**:

**(1) Contextual embedding 의 viability 입증**:
- 첫 large-scale contextual embedding success
- *"Static is not enough"* 의 community awareness
- → BERT, GPT, T5 의 path 열어줌

**(2) Pretraining → Downstream paradigm**:
- ImageNet 의 NLP 변형
- *"Train once, use everywhere"*
- → modern transfer learning 의 standard

**(3) Layer-wise representation analysis**:
- Lower layers: morphology, syntax
- Upper layers: semantics, pragmatics
- → BERTology research 의 prototype

**(4) char-CNN 의 NN 통합**:
- Char-aware + word-aware 의 combine
- → SubWord embeddings 의 inheritance

**(5) Engineering 의 lessons**:
- AllenNLP 같은 open-source release
- Pretrained model 의 gemeral 가용성
- → HuggingFace 의 model hub 의 prototype

**BERT 의 우월성**:

**Architectural**:
- Transformer >> LSTM (parallelizable, longer-range)
- Multi-head attention 의 richer representation
- Layer normalization 의 stability

**Training**:
- Masked LM 의 진짜 bi-directional
- Next sentence prediction (debatable, removed in RoBERTa)
- Larger scale

**Empirical**:
- GLUE: ELMo 71 → BERT 82
- 모든 task 에서 systematic improvement

**그러나 BERT 의 limitations**:

- Generation 어려움 (encoder only)
- Inference cost
- Pretraining objective 의 task-mismatch

→ GPT (causal LM), T5 (encoder-decoder), 등 alternative 발전.

**"BERT is all you need"?**:

**Yes (대부분 NLU)**:
- GLUE, SuperGLUE 의 dominance
- NER, QA, sentiment 의 SOTA

**No (specialized tasks)**:
- Generation: GPT 가 우위
- Long-context: Transformer-XL, Longformer 등
- Multilingual: XLM-R, mBART

**Modern era (2024)**:

- LLM (GPT-4, Claude, Gemini) 가 BERT 도 압도
- BERT 가 *"middle ground"* — encoder-only 의 specific niche

**ELMo 의 lasting role**:

- Educational: contextual embedding 의 introduction
- Historical: NLP 의 transitional figure
- Inspirational: future research 의 motivation

**Lessons from ELMo**:

1. **Right idea, wrong architecture**: contextual idea 가 핵심, LSTM 은 stepping stone
2. **Engineering matters**: open-source release 가 community adoption 의 key
3. **Pretraining → Downstream**: paradigm shift
4. **Rapid obsolescence**: 6개월 만에 BERT 에 superseded — 빠른 변화의 NLP

**Recommendations**:

- New research: BERT/GPT family default
- Educational: ELMo 의 historical context 학습 가치
- Production: ELMo 거의 사용 X, 그러나 *"contextual paradigm"* 은 standard

**결론**:

- ELMo 가 NLP 의 *"contextual revolution"* 의 catalyst
- BERT 가 그 revolution 을 win
- 그러나 ELMo 의 ideas 가 modern model 에 inheritance
- *"Right place, right time, but soon superseded"* — innovation 의 race

**Modern direction**:

- LLM 의 dominance — BERT, GPT, T5 도 *"smaller models"*
- ELMo, BERT 의 lessons 가 LLM 에 absorbed
- 다음 step: emergent capabilities, RLHF, multimodal

**Final lesson**:

- *"Pretrained LM"* paradigm 의 enabler 가 Word2Vec → ELMo → BERT → GPT 의 evolution
- 각 step 이 next step 의 foundation
- 다음 레포 (Pretrained LM Deep Dive) 가 이 thread 의 자세한 follow-up

</details>

---

<div align="center">

[◀ 이전](./03-fasttext-classification.md) | [📚 README](../README.md) | [다음 ▶](../ch7-evaluation/01-intrinsic-evaluation.md)

</div>
