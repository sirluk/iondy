---
title: "KVpop: learning which tokens to forget"
date: "2026-12-21"
description: "KVpop holds the KV cache at a fixed size with small per-head scorers trained on future attention, and keeps Qwen3-8B's full math accuracy at 4× and 8× compression."
category: "Research"
tags: ["kv-cache", "sparse-attention", "kv-cache-eviction", "mlstm", "reasoning"]
draft: false
---

## TL;DR

- Reasoning models write answers that are thousands of tokens long, and the KV cache grows with every one of them. [KVpop](https://arxiv.org/abs/2607.05061), our paper at the ICLR 2027 main conference, holds the cache at a fixed size: every key-value head keeps a few sink tokens, a window of recent tokens, and a learned selection of older ones.
- Small scorers, one per key-value head, decide which older tokens stay. We train them on a direct question: will this token still get attention after it leaves the recent window? The answer comes from the model's own attention weights, computed with one extra kernel call that never builds the full matrix.
- The scorer can be a two-layer MLP. It can also be a small recurrent memory (an mLSTM) that waits until a token is about to leave the window, so it judges the token with context that arrived later.
- With a cache of 4,096 or 2,048 entries per head, a quarter or an eighth of a 16K-token answer, KVpop keeps the full accuracy of Qwen3-8B on AIME and HMMT, and 94% to 100% of Qwen3-4B's. With a fixed cache, decoding speed and memory stay constant up to 128K tokens.

## Why the KV cache needs a budget

A transformer keeps the key and the value of every past token, in every attention layer. For Qwen3-8B that is 144 KiB per token, so one 16K-token reasoning trace holds about 2.2 GiB of cache, and each new token reads all of it. Serve a few such requests at once and the cache, not the model, fills the GPU and decides how fast you can decode.

Sparse attention cuts this cost in one of two ways. **Selection** methods, such as [Quest](https://arxiv.org/abs/2406.10774), [Native Sparse Attention](https://arxiv.org/abs/2502.11089) or the sparse attention of [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), keep the full cache and let each new token read only the most relevant part of it. That saves reading, but not storing: memory still grows with every token. **Eviction** methods, such as [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048), [TOVA](https://arxiv.org/abs/2401.06104) or [DMS](https://arxiv.org/abs/2506.05345), drop tokens for good. Some keep a fixed fraction of the tokens, so the cache still grows, only more slowly. Others, like StreamingLLM and KVpop, keep a fixed number, so it stops growing altogether.

<div class="slop-figure" data-slop-grade="clean">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies-slop-max.svg)

</div>

The catch with eviction is that a dropped token cannot come back. The decision has to anticipate what later tokens will need, and in a long derivation that is hard: an intermediate result may matter for two lines and never again, while the question itself, or a variable defined early, matters until the end. Heuristics such as H2O and TOVA rank tokens by the attention they have received so far, which reflects the past rather than the future. Learned methods train a policy instead: DMS learns eviction gates while it fine-tunes the model, and [KVzap](https://arxiv.org/abs/2601.07891) trains a small network to predict scores from the model's hidden states.

KVpop also learns its policy, but trains it on the question eviction has to answer: will later tokens still attend to a token after it leaves the recent window? And instead of fitting every score, it trains only the one comparison that decides whether a token stays.

## A fixed cache per head

Every key-value head in KVpop gets the same budget. It always keeps the first few tokens of the sequence, the attention sinks that StreamingLLM showed models rely on, and a window of the most recent tokens. The rest of the budget, k entries, is a long-range cache for older tokens, filled by a learned score. In our models that is 4 sinks, a 256-token window and a total of 4,096 or 2,048 entries per head.

<div class="slop-figure" data-slop-grade="clean">

![Animation of the cache of one key-value head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of the cache of one key-value head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of the cache of one key-value head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache-slop-max.svg)

</div>

At each step, one token leaves the recent window and becomes a candidate. If its score beats the weakest entry of the long-range cache, the weakest entry is evicted and the candidate takes its place. Otherwise the candidate itself is dropped. Scores also decay by a small fixed amount at each step, so an entry that was important a long time ago eventually makes room for newer ones.

Because every head has the same fixed budget, memory per sequence is known in advance and stays constant however long the answer gets. The equal shapes also keep the decoding kernels simple.

### A stateless scorer

The simplest scorer is a two-layer MLP per key-value head. It reads a token's key and value as soon as the token enters the cache and outputs one number. It is cheap, it scores a whole sequence in parallel during training, and its inputs are detached from the model, so the scorer's loss never reaches the model's weights.

Its limitation is that it judges each token on its own, at the moment the token arrives. Whether an intermediate result will be needed often depends on what comes after it, and an MLP cannot see that.

### A scorer with memory

A token inside the recent window cannot be evicted anyway, so we do not need its score until the moment it leaves. A scorer can wait 255 more tokens before judging it. To use that extra context, we give each key-value head a small recurrent memory: an [mLSTM](https://arxiv.org/abs/2405.04517) with a matrix state.

<div class="slop-figure" data-slop-grade="clean">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring-slop-max.svg)

</div>

Every new token is written into the state from its key and value. When a token reaches the end of the window, its key and value query the state, and a small output layer turns the result into its score. By then the state has absorbed all the later tokens in the window, so the score can reflect how the reasoning continued.

The score is computed one step before it is needed and reused afterwards, so decoding never waits for it. The state is a 128 × 128 matrix per head, small next to a cache of thousands of entries, and we shrink the cache budget of the mLSTM models to make room for it. During training, the mLSTM runs over the whole sequence in parallel with chunkwise kernels.

In our experiments, the two scorers end up close. The mLSTM is slightly ahead in some settings and slightly behind in others, and none of the differences is statistically significant. Most of the gain comes from what both scorers are trained on, which we turn to next. We still like the stateful version because it shows that a recurrent scorer with delayed decisions can be trained in parallel and run with a small constant state, which leaves room for richer eviction policies.

## What should a score predict?

A token is worth keeping if later queries will attend to it. So the target for token t is the attention it receives once it has left the window, averaged over all those queries:

$$
m_t = \frac{1}{N_t} \sum_{d \ge t + w} p_{d \to t}, \qquad r_t = \log\left(m_t + \epsilon\right)
$$

Here p is the attention probability from query position d to token t, w is the window size, N_t counts the queries in the sum, and the small constant ε keeps the log finite. The window is left out on purpose: those queries see token t anyway, so they say nothing about whether it is worth keeping afterwards. Under grouped-query attention, several query heads share one key-value head, and we take the maximum over them, so a token is kept if any of those heads needs it.

Computing this target is the tricky part. It is a sum down one column of the attention matrix, and fused attention kernels such as FlashAttention never build that matrix. They only return per-query statistics, the output and the logsumexp of each row.

<div class="slop-figure" data-slop-grade="clean">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target-slop-max.svg)

</div>

The fix is to swap the roles of queries and keys, which turns the column sum into a row reduction that attention kernels already compute. In this second attention call, the keys become the queries and the queries become the keys, so the dot products stay the same but the matrix is transposed. Two changes make each row's logsumexp equal to the log of the column sum: we subtract each original query's normalizer, LSE_d in the formula below, which turns the logits into log-probabilities, and we mask out every query before d = t + w.

$$
\log \sum_{d \ge t + w} p_{d \to t} = \operatorname{logsumexp}_{d \ge t + w} \left( \frac{q_d^\top k_t}{\sqrt{d_k}} - \operatorname{LSE}_d \right)
$$

With [FlexAttention](https://arxiv.org/abs/2412.05496), this is one extra kernel call per layer, with a score modification and a block mask. It only runs in training and needs memory linear in the sequence length. On Qwen3-4B at our 16K training length it takes 7.8 ms and 264 MiB per layer, about 30 times faster than an explicit computation in chunks, which needs 6.3 GiB. For the normalizers, we reuse the ones the model's sparse attention already returns during training instead of running a dense pass. In our ablation, this worked as well as dense normalizers.

## Train the decision, not the ranking

With a target in hand, the obvious loss would be to regress every score onto it. But most of that effort goes into ordering tokens that are nowhere near being evicted. At each step, only one comparison changes what the cache holds: does the token that just left the window beat the cutoff, the weakest of the k tokens that the target ranking keeps?

<div class="slop-figure" data-slop-grade="clean">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss-slop-max.svg)

</div>

The target ranking gives the label, y = +1 if the new token should be kept and y = −1 if not. The loss is a logistic loss, with a temperature τ, on the difference between the scorer's predictions for the new token and the cutoff:

$$
\mathcal{L} = \operatorname{softplus}\left( -y \, \frac{\hat r_{\text{new}} - \hat r_{\text{cutoff}}}{\tau} \right)
$$

<div class="slop-figure" data-slop-grade="clean">

![Line chart of the boundary loss against the scorer's margin, the new token's score minus the cutoff's score, divided by τ. Left of zero the scorer would drop the new token, right of zero it would keep it. The teal curve, for tokens the target keeps, is high on the left and near zero on the right; the amber curve, for tokens the target drops, is its mirror image. A teal point on the left, labelled "target keeps, scorer drops", and an amber point on the right, labelled "target drops, scorer keeps", sit high on their curves and slide down to the other side of zero, where two points labelled "both keep" and "both drop" already sit near zero loss.](images/fig_loss_curve.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Line chart of the boundary loss against the scorer's margin, the new token's score minus the cutoff's score, divided by τ. Left of zero the scorer would drop the new token, right of zero it would keep it. The teal curve, for tokens the target keeps, is high on the left and near zero on the right; the amber curve, for tokens the target drops, is its mirror image. A teal point on the left, labelled "target keeps, scorer drops", and an amber point on the right, labelled "target drops, scorer keeps", sit high on their curves and slide down to the other side of zero, where two points labelled "both keep" and "both drop" already sit near zero loss.](images/fig_loss_curve-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Line chart of the boundary loss against the scorer's margin, the new token's score minus the cutoff's score, divided by τ. Left of zero the scorer would drop the new token, right of zero it would keep it. The teal curve, for tokens the target keeps, is high on the left and near zero on the right; the amber curve, for tokens the target drops, is its mirror image. A teal point on the left, labelled "target keeps, scorer drops", and an amber point on the right, labelled "target drops, scorer keeps", sit high on their curves and slide down to the other side of zero, where two points labelled "both keep" and "both drop" already sit near zero loss.](images/fig_loss_curve-slop-max.svg)

</div>

The loss is close to zero when the scorer already puts the pair in the same order as the target, and it grows almost linearly the further the scorer is on the wrong side, by keeping a token the target would drop or dropping one the target would keep. That is one pair per step and head, so the loss costs almost nothing once the cutoffs are known. The cutoff comes from the target ranking rather than from the scorer itself, which gives a stable training signal from the first step, when the scorer's own ranking is still arbitrary. We also down-weight near-ties and balance keep and drop decisions per head.

We retrofit [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) with KVpop on 4.2 billion tokens of math reasoning from [Nemotron-Math](https://arxiv.org/abs/2512.15489), in sequences of 16K tokens. The model learns to work with the sparse cache by distillation from its original dense version, the teacher, while the scorers learn from the boundary loss.

Running this sparse model in parallel over a whole training sequence needs one more ingredient: an attention mask that reproduces step-by-step eviction at every query position at once. Because the decay lowers every score by the same amount per step, the relative order of earlier tokens never changes with the query position, and once a token falls out of the top-k, no later token can bring it back. Each query's cache is then the sinks, the window and the top-k of all earlier eligible tokens. A Triton kernel finds each query's cutoff with a running top-k over a Fenwick tree, and FlexAttention evaluates the mask on the fly. A unit test checks that this parallel mask matches online eviction token for token.

## Results

We evaluate on AIME 2024 and 2025 and on HMMT February and November 2025, 120 problems in total, with 16 answers per problem. The two budgets, 4,096 and 2,048 entries per head, correspond to 75% and 88% compression of a 16K-token answer. The chart shows accuracy relative to the teacher. Differences in the text are in percentage points of absolute accuracy.

<div class="slop-figure" data-slop-grade="clean">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results-slop-max.svg)

</div>

- **KVpop keeps the teacher's accuracy on Qwen3-8B at both budgets.** On Qwen3-4B it keeps 100% and 94% with the mLSTM scorer and 97% at both budgets with the MLP. With either scorer, it is the only method that stays above 90% in all four settings.
- **The learned selection is what matters.** StreamingLLM+, a sliding window trained with the same data and budget as KVpop, reaches 67% to 91%. The gap to KVpop is 4 to 15 points, and significant in all four settings.
- **[ForesightKV](https://arxiv.org/abs/2602.03203)**, the closest related method, also trains on future attention, but pools it over blocks of tokens and evicts in chunks. We reimplemented its supervised stage and trained it with the same data and budget. It is the strongest method on Qwen3-4B, but drops to 82% on Qwen3-8B at 88% compression, where both KVpop variants beat it by 7 to 8 points.
- **The fine-tuning itself does not inflate the scores.** The teacher is the original model. With eviction switched off, the fine-tuned checkpoints stay within 1.6 points of it, and MMLU, GSM8K and IFEval change by at most 2 points.

What does the policy keep? In the reasoning traces we looked at, it drops plain numbers early, once they have been used, and holds on to the tokens that structure a derivation, such as "Thus", "=" and operation words.

<div class="slop-figure" data-slop-grade="clean">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput-slop-max.svg)

</div>

A fixed budget pays off at decoding time. At batch size 8, KVpop decodes about 450 tokens/s from 16K to 128K generated tokens with 19 GiB of peak memory, 2.6 times as fast as DMS at 128K with half its memory. DMS keeps a fixed fraction of the tokens, so its cache still grows with the answer: at 128K, each sequence needs about 2.8 GiB with DMS against 0.4 GiB with KVpop, so an 80 GB GPU fits roughly 23 sequences with DMS instead of 150 with KVpop.

There are two limitations. First, giving every head the same budget keeps memory and speed predictable, but it makes retrieving arbitrary strings harder at high compression. In single-needle retrieval at 88% compression, KVpop finds most needles but misses many random UUIDs, while DMS, which can keep a few heads at full attention, finds them all.

Second, we trained and evaluated accuracy at up to 16K tokens. The 128K numbers above measure speed only, and how far the learned policy generalizes in length is still open.

## More

- Paper: [KVpop: Key-Value Cache Compression with Predictive Online Pruning](https://arxiv.org/abs/2607.05061), with all ablations, the statistical tests and the implementation details.
- Model: [Qwen3-8B-KVpop-4x](https://huggingface.co/sirluk/Qwen3-8B-KVpop-4x) on Hugging Face, Qwen3-8B with a budget of 4,096 entries per head.

This is joint work with Niklas Schmidinger, Anamaria-Roberta Hartl, David Stap, Thomas Schmied, Sebastian Böck, Günter Klambauer and Sepp Hochreiter.

## Acknowledgements

We acknowledge EuroHPC Joint Undertaking for awarding us access to Leonardo at CINECA, Italy, Deucalion at MACC, Portugal, and Discoverer at SofiaTech, Bulgaria.
