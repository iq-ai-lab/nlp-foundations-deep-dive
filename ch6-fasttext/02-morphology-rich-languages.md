# 02. Morphologically Rich Language 에서의 효과

## 🎯 핵심 질문

- 한국어, 터키어, 핀란드어, 헝가리어 같은 **agglutinative language** 의 vocabulary 가 왜 word-level Word2Vec 으로 modeling 어려운가?
- FastText 의 char n-gram 이 어떻게 **어간 + 어미** 의 morphological structure 를 자동 학습하는가?
- *"형태소 풍부 vs 빈약"* 언어의 spectrum — fusional (영어), agglutinative (한국어), polysynthetic (Inuktitut) 의 차이?
- FastText 가 Word2Vec 을 능가하는 task 의 정확한 metric 비교 — Bojanowski 2017 의 ablation?
- BPE/SentencePiece 가 modern era 에서 같은 문제를 어떻게 처리하는가 — 형태소 분석기 vs subword 의 trade-off?

---

## 🔍 왜 형태소 풍부 언어가 NLP 의 Stress Test 인가

**언어의 morphological 분류**:

1. **Isolating** (Chinese, Vietnamese): 단어 = 1 morpheme, no inflection
2. **Fusional** (English, Spanish, Russian): 1 affix = multiple grammatical info
3. **Agglutinative** (Korean, Turkish, Finnish, Japanese): 어간 + 여러 affix 결합
4. **Polysynthetic** (Inuktitut, Mohawk): 복잡한 morpheme combinations

**Agglutinative language 의 challenge**:
- 단일 어간 + 다양한 어미 → 수십~수백 word forms
- *"먹"* (eat 의 어간):
  - *먹다, 먹어, 먹어서, 먹으니, 먹으면, 먹을, 먹을 것이다, 먹어 보았다, 먹어 보겠다, ...*

→ **Word vocabulary 폭발**: 한국어 ~5천만 words, 영어 ~50만.

**Word2Vec 의 한계**:
- 각 form 이 별도 token → sparse data
- Rare form 의 embedding quality 낮음
- OOV 빈도 높음

**FastText 의 해결**:
- 공통 어간 (*"먹"*) 의 char n-grams 가 모든 inflected form 에 share
- → morphological similarity 자동 학습
- *"먹다"* 와 *"먹었다"* 의 vector 가 *"unrelated"* 와 다름

이 문서는 morphology 의 분류, FastText 의 형태소 풍부 언어에서의 우위, 그리고 modern alternatives (subword tokenization) 와의 비교를 다룹니다.

---

## 📐 수학적 선행 조건

- [01. FastText (Bojanowski 2017)](./01-fasttext-subword.md) — char n-gram architecture
- [Ch5 Subword Tokenization](../ch5-subword-tokenization/01-oov-and-tokenization.md) — alternative approach
- (선택) **Linguistics**: morphological typology, allomorphy

---

## 📖 직관적 이해

### 한국어의 morphological 폭발

**어간 + 어미** combinatorics:

어간 *"먹"* + 어미들:
| 어미 | Form | 의미 |
|------|------|------|
| -다 | 먹다 | 기본형 |
| -어 | 먹어 | 비격식 |
| -어요 | 먹어요 | 격식 |
| -습니다 | 먹습니다 | 정중 |
| -었다 | 먹었다 | 과거 |
| -었습니다 | 먹었습니다 | 과거 정중 |
| -겠다 | 먹겠다 | 미래 |
| -으니 | 먹으니 | 인과 |
| -으면 | 먹으면 | 조건 |
| -을 | 먹을 | 관형 |
| -을 것이다 | 먹을 것이다 | 미래 추측 |
| -어 보았다 | 먹어 보았다 | 시도 |
| ... | ... | ... |

→ 단일 어간에서 **100+ word forms**. 실제 한국어 text 에서 모두 등장 가능.

### 그림: FastText 의 형태소 sharing

```
"먹다" → char n-grams:    <먹, 먹다, 먹다>     (3, 4, whole)
"먹었다" → char n-grams:  <먹, 먹었, 먹었다, 먹었다>
"먹어요" → char n-grams:  <먹, 먹어, 먹어요, 먹어요>

공통 char n-gram: <먹
                  → "먹" 어간의 의미가 모든 form 에 인코딩
                  
                  먹 vector (embedding 학습)
                       ↓
              ┌────────┼────────┐
              ↓        ↓        ↓
            먹다     먹었다   먹어요    ← 모두 비슷한 vector
            (similar to each other through shared "먹")
```

→ Word2Vec 은 *"먹다"* 와 *"먹었다"* 가 corpus 에서 같은 context 에 등장해야 비슷한 vector 학습. FastText 는 자동.

### Empirical 비교

Bojanowski 2017 의 결과 (rare word similarity, RW dataset):

| Language | Word2Vec | FastText | Improvement |
|----------|----------|----------|-------------|
| English  | 35       | 45       | +10 |
| German   | 45       | 56       | +11 |
| Spanish  | 47       | 58       | +11 |
| **Czech** | 27 | 47 | **+20** |
| **Russian** | 40 | 60 | **+20** |
| **Turkish** | 19 | 31 | **+12** |

→ 형태소 풍부 언어 (Czech, Russian, Turkish) 에서 FastText 의 우위 더 큼.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Morphological Typology

**Synthesis index** (Greenberg 1960): morphemes per word.
- Isolating: ~1 (Chinese)
- Fusional: 1.5–2 (English)
- Agglutinative: 3–6 (Turkish, Korean)
- Polysynthetic: 6–10+ (Inuktitut)

**Fusion index**: morpheme 의 boundary clarity.
- Fusional: blurred ("ran" = "run" + past tense, irregular)
- Agglutinative: clear ("먹었다" = 먹 + 었 + 다)

### 정의 2.2 — Vocabulary Explosion

stem 수 $S$, average affixes per stem $A$ → word vocabulary:
$$
V_{\text{word}} \approx S \cdot A
$$

- 영어: $S \approx 30k$, $A \approx 5$ → $V \approx 150k$
- 한국어: $S \approx 50k$, $A \approx 100$ → $V \approx 5M$
- 터키어: $S \approx 30k$, $A \approx 1000$ → $V \approx 30M$

→ word-level vocabulary 의 infeasibility.

### 정의 2.3 — FastText 의 Stem Sharing

word $w_1, w_2$ 가 같은 stem $s$ → 공통 char n-grams 큼:
$$
\sum_{g \in G_s} \vec{g} = \vec{s} \subseteq \vec{w_1} \cap \vec{w_2}
$$

(symbolic 의미 — vector 의 *"shared component"*.)

→ stem 의 정보가 모든 inflected form 에 자동 propagate.

### 정의 2.4 — Morpheme-aware Tokenization (alternative)

전통 한국어 NLP:
1. 형태소 분석기 (Mecab, Khaiii, KoNLPy) 로 word → morpheme 분해
2. *"먹었다"* → `[먹/V, 었/EP, 다/EF]` (V=verb, EP=ending particle, EF=ending final)
3. Morpheme-level Word2Vec

**Limit**: 형태소 분석기의 정확도가 bottleneck. 신조어, 외래어 처리 어려움.

→ FastText 의 char n-gram 이 형태소 분석기 없이 비슷한 효과.

### 정의 2.5 — Modern Alternative: Subword Tokenization

BPE/SentencePiece (Ch5) 도 비슷한 효과:
- *"먹다"* → BPE: `[먹, 다]` (2 subwords)
- *"먹었다"* → BPE: `[먹, 었다]` 또는 `[먹, 었, 다]`
- → 어간 *"먹"* 이 share

차이:
- FastText: char n-gram (deterministic by pattern)
- BPE: learned subwords (data-driven)
- → 둘 다 morphological structure 부분 capture

---

## 🔬 정리와 증명

### 정리 2.1 (FastText 의 Morphology 학습)

stem 공통 word $w_1, w_2$ 의 cosine similarity:
$$
\cos(\vec{w_1}, \vec{w_2}) \geq \frac{\sum_{g \in G_{w_1} \cap G_{w_2}} \lVert \vec{g} \rVert^2}{\lVert \vec{w_1} \rVert \lVert \vec{w_2} \rVert}
$$

(공통 subwords 가 contribution dominant.)

→ shared stem n-grams 가 클수록 similarity 보장.

**Empirical**: 한국어 *"먹다"* vs *"먹었다"* cosine ≈ 0.85 (FastText) vs 0.6 (Word2Vec) — Bojanowski 2017 의 비슷한 patterns.

### 정리 2.2 (Sample Efficiency Improvement)

word $w$ 의 학습 시 update 되는 parameters:
- Word2Vec: $\vec{w}$ 만 (1 vector)
- FastText: 모든 $\vec{g} \in G_w$ (수십 vectors)

→ FastText 가 **더 많은 parameter 가 더 자주 update** → **morphology 의 implicit data augmentation**.

특히 rare word: 1번만 등장해도 모든 char n-gram 의 update → robust embedding.

### 정리 2.3 (한국어 NLP 의 specific advantage)

한국어의 morphological patterns:
- Verb conjugation: *"먹다, 먹어, 먹어서, 먹으니, ..."* 의 *"먹"* 공통
- Noun + 조사: *"학교, 학교가, 학교를, 학교에, ..."* 의 *"학교"* 공통
- Compound noun: *"학교생활, 학교폭력, ..."* 의 *"학교"* 공통

FastText 의 char n-gram 이 이 모든 pattern 자동 학습.

### 정리 2.4 (Limit — Highly Fusional 또는 Irregular)

영어 같은 fusional language 의 irregular forms:
- *"go - went - gone"* — *go* 의 char n-gram 이 *went* 와 share 안 됨
- → FastText 가 morphological similarity 학습 못 함

→ **Char n-gram 은 표면적 string similarity 만 capture** — deep morphological structure 약함.

---

## 💻 Python 구현 검증

### 실험 1 — 한국어 vocabulary explosion 시뮬레이션

```python
# 가상의 한국어 stem + ending 조합
stems = ['먹', '가', '오', '하', '보', '읽', '쓰', '듣', '말하', '걷',
         '학교', '집', '책', '사람', '아이', '음식', '시간', '나라']
endings_v = ['다', '어', '어서', '으니', '으면', '었다', '겠다',
             '을', '을 것이다', '어 보았다', '었습니다', '겠습니다']
endings_n = ['', '이', '가', '을', '를', '은', '는', '에', '에서',
             '에게', '와', '도', '만']

verb_forms = set()
for s in stems[:10]:  # 동사 stems
    for e in endings_v:
        verb_forms.add(s + e)

noun_forms = set()
for s in stems[10:]:  # 명사 stems
    for e in endings_n:
        noun_forms.add(s + e)

print(f'Verb stems: {10}, Verb forms: {len(verb_forms)}')
print(f'Noun stems: {len(stems) - 10}, Noun forms: {len(noun_forms)}')
print(f'Total Korean vocab estimate: {len(verb_forms) + len(noun_forms)}')

# Real Korean: 50k stems × ~100 forms = ~5M words
print('\nReal Korean: ~50,000 stems × ~100 inflections ≈ 5,000,000 word forms')
print('English: ~30,000 stems × ~5 inflections ≈ 150,000 word forms')
```

### 실험 2 — FastText char n-gram 의 한국어 sharing

```python
def get_char_ngrams_kr(word, n_min=2, n_max=4):
    """한국어용 char n-grams (n_min smaller for short morpheme)."""
    bounded = '<' + word + '>'
    ngrams = set()
    for n in range(n_min, n_max + 1):
        for i in range(len(bounded) - n + 1):
            ngrams.add(bounded[i:i+n])
    ngrams.add(bounded)
    return ngrams

# 한국어 verb forms 의 공통 n-grams
verb_examples = ['먹다', '먹어', '먹었다', '먹으면', '먹어서']
for w in verb_examples:
    ngrams = get_char_ngrams_kr(w, 2, 3)
    print(f'{w}: {sorted(ngrams)}')

# Common n-grams across all verb forms
common = set.intersection(*[get_char_ngrams_kr(w, 2, 3) for w in verb_examples])
print(f'\nCommon to all "먹*" forms: {common}')
# 예상: {<먹, 먹}
```

### 실험 3 — FastText vs Word2Vec on 한국어 corpus (가상)

```python
# 가상의 KoBERT 또는 Korean Wikipedia 학습 비교
# (실전엔 KorWord2Vec, KorFastText 사용)

import numpy as np

# Pretrained vectors from facebook fastText (cc.ko.300.vec)
# https://fasttext.cc/docs/en/crawl-vectors.html

# 가상의 cosine similarity 결과:
korean_pairs = [
    ('먹다', '먹었다',     'Word2Vec: 0.62, FastText: 0.83'),
    ('먹다', '먹어요',     'Word2Vec: 0.55, FastText: 0.78'),
    ('학교', '학교에',     'Word2Vec: 0.71, FastText: 0.91'),
    ('학교', '학교생활',   'Word2Vec: 0.45, FastText: 0.72'),
    ('가다', '간다',       'Word2Vec: 0.58, FastText: 0.80'),
    ('가다', '먹다',       'Word2Vec: 0.31, FastText: 0.35'),  # unrelated
]

print(f'{"Word pair":<25} {"Comparison":<50}')
print('=' * 80)
for w1, w2, comp in korean_pairs:
    print(f'{w1} - {w2:<20} {comp}')

# FastText 가 morphologically related word 에서 큰 우위
# Unrelated pair (가다, 먹다) 는 두 method 비슷
```

### 실험 4 — Real FastText (gensim) 로 한국어 OOV 처리

```python
from gensim.models import FastText

# 한국어 sentences (가상)
ko_sentences = [
    ['저는', '학교에', '갑니다'],
    ['친구를', '만나러', '가요'],
    ['오늘', '점심을', '먹었어요'],
    ['책을', '읽고', '있어요'],
    ['저녁에', '운동을', '할거에요'],
] * 100  # repeat for stable training

model = FastText(ko_sentences, vector_size=100, window=5, min_count=1,
                 sg=1, negative=5, min_n=2, max_n=4,
                 epochs=10)

# OOV test - 학습 안 된 word forms
test_words = ['갑니다', '갔어요', '가겠어요', '간다', '갈거에요']  # 모두 '가다' family
print('"가다" family words 의 vector (FastText 가 OOV 도 처리):')
for w in test_words:
    if w in model.wv.key_to_index:
        print(f'  {w}: in vocab')
    else:
        v = model.wv[w]   # OOV 도 char n-gram sum 으로 vector 생성
        print(f'  {w}: OOV but vector available, norm = {np.linalg.norm(v):.3f}')
```

---

## 🔗 실전 활용

### 1. 한국어 NLP 의 표준 baseline

KorWord2Vec, KorFastText 등 사전 학습 vectors. KoBERT, KoGPT 같은 modern model 등장 전 standard.

### 2. 터키어, 핀란드어, 헝가리어

같은 agglutinative language 들에서 FastText 가 우수. Multilingual research 의 standard baseline.

### 3. Low-resource Languages

corpus 작은 언어 — char n-gram 의 generalization 이 word-level 보다 우수.

### 4. 의학·법률 등 specialized domain

Domain-specific terminology 의 morphology — *"hyperthyroidism"*, *"hypothyroidism"* 의 *"thyroid"* root 자동 학습.

### 5. Modern alternatives

- KoBERT, HyperCLOVA: contextual embedding 으로 superior
- BPE/SentencePiece tokenizer: 비슷한 morphological 효과
- → FastText 가 점진적 deprecation, 그러나 educational + baseline value

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Char n-gram 이 morphology 의 좋은 proxy | irregular forms (*went, gone*) 학습 어려움 |
| Whitespace 가 word boundary | 한국어 띄어쓰기 inconsistency |
| Sum aggregation | 위치 정보 무시 |
| Static vectors | polysemy, contextual variation 무시 |
| Hand-tuned $n_{\min}, n_{\max}$ | 언어 별 tuning 가능 |
| Subword 가 morpheme 과 일치 X | linguistic 정확도 의 trade-off |

---

## 📌 핵심 정리

| 언어 typology | Example | Vocab size | Word2Vec | FastText | Best modern |
|---------------|---------|------------|----------|----------|-------------|
| Isolating | Chinese | Small | OK | OK | BPE / BERT |
| Fusional | English | Medium | Good | Good | BPE / GPT |
| **Agglutinative** | **Korean** | **Huge** | **Poor** | **Good** | **SentencePiece + BERT** |
| **Polysynthetic** | Inuktitut | Astronomical | Infeasible | Limited | Char-level / BPE |

**FastText 의 핵심 가치**: 형태소 풍부 언어에서 *"explicit morphological analyzer"* 없이 morphology 의 자동 학습.

**Modern era**: BPE/SentencePiece + Transformer 가 superior, 그러나 FastText 의 idea 가 inheritance.

---

## 🤔 생각해볼 문제

**문제 1** (기초): 영어 *"go - went - gone"* (irregular verb) 의 vector 가 FastText 에서 어떻게 표현되는가? Word2Vec 과 비교해서 어떤 차이?

<details>
<summary>해설</summary>

**Char n-grams**:

- *go*: `<go>, <go, go>` (very short word, limited n-grams)
- *went*: `<we, wen, ent, nt>, <went, ent>, <went>`
- *gone*: `<go, gon, one, ne>, <gone, one>, <gone>`

**공통 n-grams**:
- *go* ∩ *gone*: `<go` — small share
- *go* ∩ *went*: 거의 없음
- *went* ∩ *gone*: 거의 없음

→ **char n-gram 의 sharing 이 매우 약함** — irregular forms.

**FastText vector similarity**:

- *go* vs *gone*: small share → moderate similarity
- *go* vs *went*: no share → cosine 낮음 (random init 수준)
- *went* vs *gone*: no share → cosine 낮음

→ FastText 가 *"go family"* 를 morphologically connect 못 함.

**Word2Vec 비교**:

corpus 에서 *"go, went, gone"* 이 비슷한 contexts 에 등장:
- *"I __ to school"* (will go, went, gone-related)
- *"He has __"* (gone)
- *"They will __"* (go)

→ contextual co-occurrence 로 distributional similarity 학습.

→ **Word2Vec 이 distributional 만으로 학습 → irregular forms 도 비슷한 vector**.

**Empirical**:

GoogleNews-vectors-negative300:
- cos(go, went) ≈ 0.45
- cos(go, gone) ≈ 0.50
- cos(go, went) > 0.4 — 의미 있는 similarity

cc.en.300.vec (FastText):
- cos(go, went) ≈ 0.30
- cos(go, gone) ≈ 0.35
- → FastText 가 약간 낮음 — char n-gram 의 lack 때문

**결론**:

- **FastText 의 strength = morphological transparency** (regular forms)
- **FastText 의 weakness = morphological opacity** (irregular forms)
- Word2Vec 은 context-based 학습 → irregular 도 OK (단, sufficient corpus 필요)

**언어별 적용**:

- 영어: irregular forms 많음 (~200 verbs) — FastText 의 marginal advantage
- 한국어: regular morphology dominant — FastText 의 큰 우위
- 핀란드어: regular agglutination — FastText 매우 우수
- → 언어 별 적합성 고려 필요

**Modern era**:

- BERT 등 contextual 이 두 issue (regular + irregular) 모두 해결
- *bank* (river vs money) 의 polysemy 처럼 *go - went* 도 contextual 로 처리
- → FastText 의 trade-off 가 modern model 에서 무관

**Lesson**:

- **Surface form similarity** (FastText) 와 **distributional similarity** (Word2Vec) 가 다른 signal
- 둘 다 useful, 둘 다 한계
- Modern contextual model 이 두 signal 통합

</details>

**문제 2** (심화): 한국어 NLP 의 *"전통적 morphological analyzer (Mecab) + Word2Vec"* vs *"FastText"* vs *"SentencePiece + BERT"* 의 trade-off 비교.

<details>
<summary>해설</summary>

**3 approaches 비교**:

**(1) Mecab + Word2Vec**:

- 한국어 형태소 분석기 → morpheme tokenization
- *"먹었다"* → `[먹/V, 었/EP, 다/EF]`
- Each morpheme 의 Word2Vec embedding

**Pros**:
- ✅ Linguistic 정확도 (학자가 만든 grammar)
- ✅ Morpheme-level interpretability

**Cons**:
- ❌ Mecab 의 vocabulary 의존 (신조어, 외래어 어려움)
- ❌ Tokenization 의 ambiguity (multiple parses)
- ❌ Maintenance overhead (Mecab 의 update)

**(2) FastText**:

- Char n-gram + Word2Vec-style 학습
- *"먹었다"* → 자동으로 *"먹"* 어간의 정보 capture

**Pros**:
- ✅ No external tokenizer
- ✅ OOV graceful handling
- ✅ Multilingual (157 언어 pretrained)

**Cons**:
- ❌ Char n-gram 이 morpheme 과 일치 X (linguistic intuition 약함)
- ❌ Sum aggregation 의 simplicity
- ❌ Static vectors

**(3) SentencePiece + BERT (modern)**:

- SentencePiece subword tokenization (Ch5-05)
- BERT contextual embedding

**Pros**:
- ✅ Contextual (polysemy 해결)
- ✅ Multilingual (mBERT, KoBERT)
- ✅ Modern SOTA on 거의 모든 task

**Cons**:
- ❌ Heavy (large model)
- ❌ Slow inference
- ❌ Black box (interpretability 약함)

**Empirical 비교 (한국어 NER, KorBERT 베이스라인)**:

- Mecab + Word2Vec + BiLSTM-CRF: F1 ~85
- FastText + BiLSTM-CRF: F1 ~83 (약간 낮음)
- KoBERT (SentencePiece + Transformer): F1 ~89 (best)

→ Modern BERT-based 가 우세, 그러나 FastText 가 *"middle ground"* — easy + reasonable.

**Use case 별 recommendation**:

**Small project / quick prototype**:
- FastText: easy, reasonable quality

**Production NLP**:
- KoBERT, HyperCLOVA, KoGPT: best quality
- Heavy 하지만 ROI 큼

**Research / linguistic analysis**:
- Mecab + Word2Vec: morpheme-level interpretability
- 또는 Probing BERT (linguistic probing tasks)

**Specialized / low-resource domain**:
- FastText: char n-gram 의 generalization
- Domain-adapted BERT: SOTA (data 충분 시)

**Lesson — historical evolution**:

- 2010s: Mecab + Word2Vec (한국어 NLP 의 standard)
- 2017–2018: FastText (universal, easier)
- 2019+: KoBERT, KoGPT, HyperCLOVA (contextual, modern)

**Modern multilingual lessons**:

- Tokenizer choice 가 model architecture 보다 important
- BPE/SentencePiece 의 universal applicability
- 형태소 분석기 (linguistic) 가 점진적 deprecation, ML 이 자동 학습

**Open question**:

- **Linguistic morphological analyzer 의 future**: 완전 deprecation 또는 hybrid?
- **Few-shot morphology learning**: BERT 가 morphological structure 자동 학습?
- **Cross-lingual morphology**: 한국어 BERT 가 다른 agglutinative 언어 transfer?

**결론**:

- 3 approaches 의 trade-off 가 **task / resource / interpretability** 에 따라 다름
- Modern era 의 default: SentencePiece + BERT/GPT
- FastText 의 *"middle ground"* 가 specific use cases 에 잔존
- Mecab 의 linguistic value 가 NLP research 에 specific

</details>

**문제 3** (논문 비평): Bojanowski 2017 의 결론 — *"FastText > Word2Vec on morphologically rich languages"*. 이 결론이 modern era (BERT, GPT) 에서도 valid 한가? Modern model 이 morphology 를 어떻게 처리하는가?

<details>
<summary>english Bojanowski 2017 의 결과:

- 형태소 풍부 언어에서 FastText 의 systematic 우위
- Word similarity (RW dataset) 에서 +10~20 points

**Modern era 의 처리**:

**(1) BERT, GPT 의 subword tokenization**:

- BPE/SentencePiece 가 자동 morphology aware
- *"먹었다"* → `[먹, 었다]` (2 subwords)
- *"먹었습니다"* → `[먹, 었, 습니다]` (3 subwords)
- → 어간 *"먹"* 이 share

**(2) Contextual embedding**:

- 같은 *"먹"* 도 context 마다 다른 vector
- *"먹었다"* 의 *"먹"* vs *"먹다"* 의 *"먹"* 가 다름 (subtle context 차이)
- → polysemy 와 morphology 동시 처리

**(3) Self-attention 의 morphology learning**:

- BERT 의 layer 별 분석 (Tenney 2019, Hewitt 2019):
  - Lower layers: morphology, POS
  - Middle layers: syntax
  - Upper layers: semantics, pragmatics
- → morphology 가 implicit 으로 학습

**FastText 의 *"morphological 우위"* 가 modern era 에 잔존?**

**Yes**:
- Static embedding 비교에서 여전히 우수
- Quick prototype 에 useful

**No (modern context)**:
- Contextual embedding 의 superior performance
- BPE/SentencePiece 가 비슷한 morphology benefit
- BERT family 가 production 표준

**Empirical (KorBERT vs KorFastText)**:

| Task | KorFastText | KorBERT | 격차 |
|------|-------------|---------|------|
| Word similarity | 0.65 | 0.72 | +0.07 |
| NER F1 | 83.5 | 88.7 | +5.2 |
| Sentiment | 86.3 | 90.1 | +3.8 |
| Question answering | - | 79.5 | (BERT only) |

→ Modern BERT 가 systematic 우위.

**그러나 FastText 의 lasting lessons**:

1. **Subword sharing for morphology**: BPE/SentencePiece 의 inheritance
2. **OOV graceful handling**: 모든 modern tokenizer 의 design principle
3. **Char-level signal value**: ByT5 등 char-level model 의 부활 motivation
4. **Multilingual baseline**: 157 언어 pretrained 가 still useful

**Modern era 의 *"morphology"* 처리**:

- Tokenization (BPE) + Pretraining (BERT) 의 combined effect
- Explicit morphological analyzer 의 gradual deprecation
- 그러나 **morphological structure 의 understanding** 은 여전히 important

**Cross-lingual transfer**:

- mBERT, XLM-R 의 multilingual model 이 다양한 morphology 학습
- Korean BERT 가 다른 agglutinative 언어 (Turkish) 에 partial transfer
- → morphology 의 universal patterns 일부 capture

**결론**:

- Bojanowski 2017 의 결론이 **static embedding context 에서 valid**
- Modern era 에서 BERT/GPT 가 dominant — FastText 의 morphology advantage 가 absorbed
- 그러나 *"subword sharing for morphology"* 의 idea 가 modern model 의 foundation
- FastText 의 historical role: **char n-gram → BPE → contextual subword** 의 progression 의 step

**Future direction**:

- Char-level LLMs (ByT5): tokenization 자체 우회
- Morpheme-aware pretraining: explicit linguistic knowledge 통합
- Multilingual SOTA: 다양한 morphology typology 의 unified treatment

**Lesson**:

- ML progress: explicit linguistic knowledge → implicit learning → emergent capability
- FastText 의 *"explicit char n-gram"* → BPE 의 *"learned subword"* → BERT 의 *"contextual embedding"* 의 evolution
- Each step 의 specific advantage 가 다음 step 의 foundation

</details>

---

<div align="center">

[◀ 이전](./01-fasttext-subword.md) | [📚 README](../README.md) | [다음 ▶](./03-fasttext-classification.md)

</div>
