# Embedding Model Cards

Reference cards for the embedding models under evaluation in the human-vs-GPT emotional storytelling study. Each card uses the same template and adds a **Specialization** section — what the model is actually built and tuned to do best, where it's weak, and how that maps to this project's three analytic surfaces: **story-level similarity** (human vs GPT), **keyword analysis** (human- vs GPT-selected keywords), and **retelling similarity** (longer texts). Specs verified against each model's Hugging Face card / official docs.

> **Two caveats that matter for this project.**
> 1. **Cosine scales are not comparable across models.** A fixed cosine threshold means different things for each model because each has its own similarity distribution (see the cross-model note). This is the root of the Section 6 coverage-asymmetry between e5-large-v2 and gte-large — prefer a per-model threshold sweep or percentile calibration over a shared absolute cutoff.
> 2. **MTEB numbers are legacy (original 56-task English) reported averages** unless noted. MTEB moved to v2 / MMTEB in 2026 and those scores are *not* directly comparable to the legacy figures. Treat them as relative signal.

---

## How to read the "Specialization" fields

MTEB groups embedding quality into task categories, each with its own metric. Knowing which category a model peaks in tells you what it's *for*:

- **Retrieval** (nDCG@10) — find relevant documents for a query. **Asymmetric** (short query ↔ long passage).
- **STS — Semantic Textual Similarity** (Spearman corr.) — how similar two sentences are. **Symmetric** (sentence ↔ sentence). **This is the category your story/retelling comparison most resembles.**
- **Pair Classification** (avg precision) — are two texts a duplicate/paraphrase/entailment pair.
- **Reranking** (MAP) — reorder candidates for a query.
- **Classification** (accuracy) — embeddings as features for a downstream classifier.
- **Clustering** (v-measure) — group similar texts with no labels.
- **Summarization** (Spearman) — score summary quality; every model here is weak on this.

A recurring shape for the encoder-only models below (illustrative, e5-base-v2 legacy per-task): Classification ~74, **PairClass ~86, STS ~81**, Reranking ~50, Retrieval ~50, Clustering ~45, Summarization ~33. In other words, this whole family is **strongest at symmetric similarity (STS / pair-classification)** and weakest at clustering/summarization — which happens to be good news for a similarity study.

---

## Specialization at a glance

| Model | Built primarily for | Symmetric / Asymmetric | Sweet spot in *this* study |
|---|---|---|---|
| word2vec-google-news-300 | Word-level lexical semantics (analogy, similarity) | n/a (word vectors) | **Keyword analysis** — lexical baseline |
| GloVe | Word-level lexical semantics (global co-occurrence) | n/a (word vectors) | **Keyword analysis** — second lexical baseline |
| all-MiniLM-L6-v2 | Fast general-purpose sentence similarity | Symmetric | Cheap full-dataset pass; short text & keywords |
| all-mpnet-base-v2 | High-quality general-purpose sentence similarity | Symmetric | **Primary** story / retelling similarity |
| e5-large-v2 | Passage **retrieval** (RAG / open-QA) | Asymmetric (usable symmetric) | Retrieval-oriented contrast; watch cosine saturation |
| gte-large | Balanced retrieval + STS + reranking, no prefixes | Symmetric-friendly | Matched pair with e5; low-friction similarity |
| mxbai-embed-large-v1 | General embeddings with **STS-optimized** loss | Symmetric-friendly | Strongest all-rounder for emotional-story similarity |
| BAAI/bge-m3 | **Multilingual + long-doc + hybrid** retrieval | Symmetric-friendly | Long retellings (no truncation); multilingual bridge |
| OpenAI text-embedding-3-* | General-purpose multilingual (closed API) | Symmetric-friendly | Optional commercial reference point |

---

## Cross-model comparability note (read before setting thresholds)

Even after L2-normalizing every model's output, the **distribution** of cosine similarities differs model-to-model, driven mainly by contrastive training temperature and loss:

- **e5-large-v2** trained with a very low InfoNCE temperature (0.01); its card states cosine scores are expected to bunch in ~**0.7–1.0**. A 0.75 cutoff sits near its floor and admits almost everything — the high-coverage side of your asymmetry.
- **gte-large** spreads cosine mass lower and wider, so the same cutoff acts as a much stricter filter — the low-coverage side.
- **mxbai** (AnglE loss) is specifically designed to spread scores through the mid-range that vanilla cosine saturates, so its distribution differs again; **bge-m3** (CLS, self-distillation) yet again.

**Fixes for Section 6:** (1) **per-model threshold sweep** — report coverage/quality curves and pick per-model operating points at matched precision or matched coverage; (2) **percentile / z-score calibration** — threshold on within-model rank so "top 10%" means the same everywhere. Reporting the sweep curves is the more reviewer-proof choice.

---

## word2vec-google-news-300

- **Source / ID:** `word2vec-google-news-300` (gensim downloader; original Google release)
- **Type:** Static, non-contextual word embeddings (lookup table)
- **Architecture / objective:** Skip-gram with negative sampling — learns to predict local context words within a sliding window
- **Training data:** ~100B tokens of Google News; ~3M words and phrases
- **Embedding dimension:** 300
- **Max sequence length:** n/a (word-level). Sentence vectors require **averaging** (or TF-IDF weighting) constituent word vectors; OOV tokens contribute nothing.
- **Pooling:** n/a (you choose the aggregation)
- **Normalization (default):** No — L2-normalize yourself
- **Prefix/prompt:** None · **Languages:** English · **Similarity:** Cosine (after averaging)
- **License:** freely distributed weights; gensim loader Apache-2.0

**Specialization.** Purpose-built for **word-level lexical semantics**: word similarity and the famous analogy structure (*king − man + woman ≈ queen*). Because it's *predictive* (skip-gram), it encodes fine-grained local co-occurrence, which makes it good at capturing synonymy and topical relatedness between individual terms. It has **no notion of composition, word order, negation, or polysemy** (one vector per surface form) and no sub-word handling (OOV = missing). It is not a sentence-embedding model; averaged sentence vectors sit near the floor on sentence benchmarks.

**Fit for this study.** This is a **keyword-analysis** tool, not a story-similarity tool. Comparing human- vs GPT-selected keywords is a word/short-phrase task, exactly where a static lexical model is appropriate and interpretable. Log OOV coverage per story (informal/narrative vocabulary raises OOV). Do **not** use it for whole-story or retelling similarity — averaging washes out the emotional signal you're measuring.

---

## GloVe (Global Vectors)

- **Source / ID:** Stanford NLP GloVe (`glove.6B.300d`, `glove.42B.300d`, `glove.840B.300d`)
- **Type:** Static, non-contextual word embeddings (lookup table)
- **Architecture / objective:** Count-based — factorizes a global word–word co-occurrence matrix (weighted least-squares on log co-occurrence ratios)
- **Training data:** 6B tokens (Wikipedia + Gigaword, 400K vocab); 42B (1.9M vocab); 840B Common Crawl (2.2M vocab)
- **Embedding dimension:** 50 / 100 / 200 / 300 (300 for the 42B & 840B releases)
- **Max sequence length:** n/a (word-level; average for sentences)
- **Normalization (default):** No · **Prefix/prompt:** None · **Languages:** English · **Similarity:** Cosine
- **License:** PDDL (data); code Apache-2.0

**Specialization.** Same **word-level lexical semantics** target as word2vec, but with a different inductive bias: where word2vec is *local and predictive*, GloVe is *global and count-based* — it fits directly to corpus-wide co-occurrence ratios, so it can encode global statistical structure (and rare-word relationships) that a windowed predictor may under-weight. In practice the two are close in quality; the value of running both is **robustness**: if a keyword-level finding holds under both a predictive and a count-based embedding, it's not an artifact of one training scheme. Same limitations: no composition, order, polysemy, or OOV handling.

**Fit for this study.** Second **keyword-analysis** baseline, paired with word2vec. Pick one variant and state it (840B.300d has the broadest vocabulary / lowest OOV). Keep aggregation and normalization identical to word2vec so the two static baselines are directly comparable.

---

## sentence-transformers/all-MiniLM-L6-v2

- **Source / ID:** `sentence-transformers/all-MiniLM-L6-v2`
- **Architecture / backbone:** 6-layer MiniLM (BERT-style, distilled from a larger teacher via deep self-attention distillation)
- **Training / objective:** Contrastive fine-tuning on **1B+ sentence pairs** (the "Train the Best Sentence Embedding Model" project)
- **Embedding dimension:** 384 · **Max sequence length:** 256 word-pieces (truncates beyond) · **Params:** ~22.7M
- **Pooling:** Mean · **Normalization (default):** Yes (ST pipeline normalizes)
- **Prefix/prompt:** None · **Languages:** English · **Similarity:** Cosine/dot · **License:** Apache-2.0
- **Legacy MTEB avg:** ≈56.3

**Specialization.** Built for **fast, general-purpose symmetric semantic similarity, clustering, and semantic search over short texts**. Its whole reason to exist is throughput: 384-dim vectors and a 6-layer encoder make it several times faster and ~2–5× smaller in memory than the large models, while still capturing solid sentence-level similarity. It specializes in *scale* — embedding hundreds of thousands of short items cheaply — at the cost of a lower quality ceiling and a hard 256-token limit that clips longer inputs.

**Fit for this study.** The **efficiency baseline**. Ideal for a fast pass over all 2,254 reader-rows and for **keyword / short-sentence** similarity where 256 tokens is plenty. Symmetric orientation matches the human-vs-GPT similarity setup. Flag it for **retellings**: anything past 256 word-pieces is silently truncated, so log truncation rate and don't rely on it for the longer stories.

---

## sentence-transformers/all-mpnet-base-v2

- **Source / ID:** `sentence-transformers/all-mpnet-base-v2`
- **Architecture / backbone:** MPNet base (combines masked + permuted language modeling)
- **Training / objective:** Same 1B+ pair contrastive recipe as all-MiniLM, larger backbone
- **Embedding dimension:** 768 · **Max sequence length:** 384 word-pieces (ST default; model supports 512) · **Params:** ~109M
- **Pooling:** Mean · **Normalization (default):** Yes
- **Prefix/prompt:** None · **Languages:** English · **Similarity:** Cosine/dot · **License:** Apache-2.0
- **Legacy MTEB avg:** ≈57.8 (long the strongest of the classic `all-*` models)

**Specialization.** The **best-rounded classic symmetric similarity model** — its design target is general-purpose **STS, paraphrase, clustering, and semantic search**, and for years it was the default "just embed my sentences and compare them" choice. The MPNet backbone gives it better bidirectional context modeling than the MiniLM/BERT bases, so it reads nuance in sentence meaning more reliably than all-MiniLM. It is *not* retrieval-specialized (no query/passage asymmetry) and uses a single dense vector, so very long or multi-topic passages lose detail.

**Fit for this study.** A strong candidate for your **primary story- and retelling-similarity model**: symmetric STS is exactly the operation you're performing when you compare a human story's embedding to a GPT story's embedding. It's the natural quality anchor, and pairing it with all-MiniLM (same data/recipe, different backbone size) cleanly isolates the effect of model scale on your findings.

---

## intfloat/e5-large-v2

- **Source / ID:** `intfloat/e5-large-v2`
- **Architecture / backbone:** 24-layer BERT-large-style encoder
- **Training / objective:** Weakly-supervised contrastive pre-training on large text-pair corpora + fine-tuning; InfoNCE at **low temperature (0.01)**
- **Embedding dimension:** 1024 · **Max sequence length:** 512 · **Params:** ~335M
- **Pooling:** Mean · **Normalization (default):** Yes (recommended)
- **Prefix/prompt:** **Required** — `query: ` and `passage: `. Symmetric tasks (STS, clustering, features): use `query: ` on **both** sides. Asymmetric retrieval: `query: ` / `passage: `.
- **Languages:** English only · **Similarity:** Cosine · **License:** MIT
- **Legacy MTEB avg:** ≈62.3; strong BEIR

**Specialization.** Built first and foremost for **retrieval** — passage retrieval, open-domain QA, and RAG — which is why it carries the `query:`/`passage:` prefix scheme: the model is trained to project a short query and a long relevant passage into nearby points in space (asymmetric matching). Within the encoder family its per-task shape still peaks on pair-classification/STS, but the *design intent* and the prefix machinery are retrieval-oriented, and it's tuned to separate relevant from hard-negative passages. The low training temperature that sharpens retrieval also **compresses its cosine range into ~0.7–1.0**, its defining quirk.

**Fit for this study.** Include it as the **retrieval-oriented contrast** to the STS-oriented models — useful for showing whether a retrieval-tuned space agrees with a similarity-tuned space on human-vs-GPT differences. Because your task is symmetric, use `query: ` on **both** sides and state it in Methods. This is the model whose cosine saturation drives the Section 6 asymmetry, so it's the one to foreground in the threshold sweep.

---

## thenlper/gte-large

- **Source / ID:** `thenlper/gte-large` (Alibaba DAMO, GTE family)
- **Architecture / backbone:** BERT-based encoder
- **Training / objective:** Multi-stage contrastive learning over a large, diverse corpus of relevance text pairs
- **Embedding dimension:** 1024 · **Max sequence length:** 512 · **Params:** ~335M
- **Pooling:** Mean · **Normalization (default):** Optional (`F.normalize`; normalize for consistency)
- **Prefix/prompt:** None · **Languages:** English · **Similarity:** Cosine · **License:** MIT
- **Legacy MTEB avg:** ≈63.1

**Specialization.** The **balanced generalist**: trained to perform well across **retrieval, STS, and reranking simultaneously** without any prefix or task instruction. Among the classic encoder models it is frequently the **strongest on STS and reranking**, and the "no prefix, just encode" ergonomics make it the low-friction default. It trades e5's explicit retrieval specialization for even coverage — a bit of everything, done well, with no usage footguns.

**Fit for this study.** Two roles. (1) A **matched pair with e5-large-v2**: identical 1024-dim / 512-token / mean-pooled geometry, so any coverage or quality gap between them reflects *training*, not vector shape — which is precisely what makes your e5-vs-gte comparison interpretable. (2) A **strong symmetric-similarity performer** in its own right for the story/retelling comparison, with no prefix bookkeeping. Note: not to be confused with the newer `Alibaba-NLP/gte-large-en-v1.5` (8192 tokens, CLS pooling, `trust_remote_code`).

---

## mixedbread-ai/mxbai-embed-large-v1

- **Source / ID:** `mixedbread-ai/mxbai-embed-large-v1`
- **Architecture / backbone:** BERT-large
- **Training / objective:** Contrastive training on **700M+ pairs**, then fine-tuning on **30M+ triplets with the AnglE loss**; no MTEB test-set overlap
- **Embedding dimension:** 1024 default, **Matryoshka-truncatable** (512/256/…); supports **binary quantization** (~32× storage, >96% perf retained)
- **Max sequence length:** 512 · **Params:** ~335M
- **Pooling:** CLS (default/recommended); mean also supported · **Normalization (default):** Yes
- **Prefix/prompt:** **Retrieval queries only** — `Represent this sentence for searching relevant passages: `. No prompt for documents or non-retrieval tasks.
- **Languages:** English · **Similarity:** Cosine · **License:** Apache-2.0
- **MTEB avg:** **64.68** across 56 datasets (SOTA for BERT-large-sized models at release; matched OpenAI text-embedding-3-large)

**Specialization.** A **top-tier general embedding model with a deliberate STS emphasis**. Its distinguishing ingredient is the **AnglE loss**, designed specifically to fix a known failure of plain cosine objectives: the gradient vanishes in the saturation zones near cosine = 0 and ±1. By optimizing angle differences in complex space, AnglE keeps the mid-range well-ordered, which **improves semantic-textual-similarity discrimination** — the ability to tell "quite similar" from "very similar." On top of that it ships practical efficiency levers (MRL dimension truncation, binary quantization) that none of the other encoder models here offer natively.

**Fit for this study.** The **strongest all-rounder**, and its AnglE-driven STS discrimination is directly on-point for measuring **how similar human and GPT emotional stories are** — you care about gradations of similarity, which is what AnglE sharpens. Use it **without** the retrieval prompt (your task is symmetric, not query-document). If you ever need smaller vectors for the 2,254-row matrix, MRL lets you truncate without re-embedding — but hold the dimension fixed across the comparison. One consistency note: it's **CLS-pooled** while e5/gte/mpnet are mean-pooled, so treat pooling as a controlled variable, not an accident.

---

## BAAI/bge-m3

- **Source / ID:** `BAAI/bge-m3`
- **Architecture / backbone:** XLM-RoBERTa-large, position-extended to 8192; trained with self-knowledge distillation
- **Training / objective:** Large multilingual corpus (170+ languages seen); unified objective emitting dense + sparse + multi-vector representations
- **Embedding dimension:** 1024 (dense); also **sparse lexical weights** (BM25-like) and **ColBERT multi-vector** token embeddings from one forward pass
- **Max sequence length:** **8192** · **Params:** ~568M
- **Pooling:** CLS (dense) · **Normalization (default):** normalize dense vectors for cosine
- **Prefix/prompt:** None · **Languages:** 100+ · **Similarity:** Cosine (dense) or hybrid · **License:** MIT
- **Benchmarks:** ~63 English range; **SOTA multilingual (MIRACL) / cross-lingual (MKQA) / long-doc (MLDR)** at release

**Specialization.** The **multi-everything model**, defined by three axes its name encodes: **Multi-linguality** (100+ languages, strong cross-lingual alignment), **Multi-granularity** (up to **8192 tokens** — full documents without chunking), and **Multi-functionality** (dense, sparse/lexical, and ColBERT multi-vector retrieval in a single pass, enabling hybrid search). Where the others are English single-vector specialists, bge-m3 is built for **long-document and cross-lingual retrieval** and for hybrid pipelines. On pure English STS it's competitive but not the category leader — its edge is length and languages, not squeezing out the last STS point.

**Fit for this study.** Two concrete advantages. (1) It's the **only model here that won't truncate** your longer stories/retellings (8192 vs 512/384/256), so it's the safe choice when text length would clip the others — worth reporting as a robustness check on length effects. (2) It's the natural **bridge to the lab's planned multilingual/multicultural extension**; validating it now on the English data de-risks that direction. For the current study, use the **dense** vector only to stay apples-to-apples; note the sparse/ColBERT modes as available capability.

---

## OpenAI embeddings (meeting-mentioned: Ada / Curie)

The meeting named OpenAI **Ada** and **Curie** and Shadi offered an API key. Status and specialization:

- **`text-embedding-ada-002`** — 1536-dim, 8191-token, multilingual, normalized. General-purpose second-gen endpoint; solid all-rounder, no task specialization, closed weights.
- **`text-embedding-3-small`** (1536, shorten-able) / **`text-embedding-3-large`** (up to 3072, shorten-able) — current generation; 3-large reports ~64.6 legacy MTEB and is the one to benchmark if you use OpenAI. General-purpose, strong on both retrieval and STS, multilingual, with built-in dimension shortening.
- **Curie embeddings** (first-gen `text-similarity-curie-001` etc.) were **deprecated by OpenAI (first-gen embedding shutdown, early 2024)** — treat "Curie" in the notes as superseded by the text-embedding-3 family; don't use for new work.

**Specialization note for a paper:** OpenAI models are convenient general-purpose baselines but are **closed and non-inspectable**, so their training data and pooling can't be reported, and API behavior can change under you — a reproducibility caveat worth stating if you include one. *(Pricing/availability change; confirm on OpenAI's current models page.)*

---

## References

Specs and specialization drawn from each model's Hugging Face card / official docs (intfloat/e5-large-v2, thenlper/gte-large, mixedbread-ai/mxbai-embed-large-v1, BAAI/bge-m3, sentence-transformers/all-mpnet-base-v2 and all-MiniLM-L6-v2; Stanford GloVe; Google/gensim word2vec; OpenAI embeddings docs) and MTEB per-task category tables. Legacy MTEB figures are from the original 56-task English leaderboard and are not directly comparable to MTEB v2 / MMTEB (2026); per-task shape illustrated with legacy e5-base-v2 category scores.
