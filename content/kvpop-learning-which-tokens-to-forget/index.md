---
title: "KVpop: learning which tokens to forget"
date: "2026-12-21"
description: "KVpop holds the KV cache at a fixed size with small per-head scorers trained on future attention, and keeps Qwen3-8B's full math accuracy at 4× and 8× compression."
category: "Research"
tags: ["kv-cache", "sparse-attention", "kv-cache-eviction", "mlstm", "reasoning"]
draft: false
---

![Retro pixel-art illustration of a K-pop survival show stage called KV-pop. Five token trainees stand on glowing podiums numbered 1 to 5 and labelled KEPT beneath a neon KV-pop sign and crown, while four evicted trainees walk offstage through an EVICTED doorway on the right. On the left, an ATTENTION SCORES scoreboard lists the top-k kept tokens (<bos>, Thus, =, the, data) and the evicted tokens (42, of, an, 17, <pad>). Five judges sit in the foreground holding glowing diamond lightsticks.](images/kvpop-8bit.png)

## TL;DR

- Reasoning models often write answers that are thousands of tokens long, which leads to a very large KV cache. In our paper [KVpop](https://arxiv.org/abs/2607.05061), which was accepted to ICLR 2027, we propose a method that keeps the cache at a fixed size. Every attention head keeps a few sink tokens, a window of recent tokens, and a learned selection of older ones.
- The learned selection is made by a small scorer (in each attention head) that decides which older tokens stay in the cache. These scorers are trained to predict how much attention a particular token will receive in the future. For this, we focus on the "tail" of the attention mass and exclude a short recency window during which the attention received is generally very high. The training targets come directly from the model itself. We simply perform one full attention pass to compute the accumulated attention a token receives in the future. This future attention mass can be computed in a smart way using existing efficient attention kernels.
- For the scorer architecture, we test a simple two-layer MLP as well as a small recurrent memory (an [mLSTM](https://arxiv.org/abs/2405.04517)). The mLSTM waits until a token is about to leave the window before scoring it, so it can also take into account the context that arrived after the token.
- With a cache budget of 4,096 or 2,048 entries per head (a quarter or an eighth of a 16K-token answer), KVpop keeps the full accuracy of Qwen3-8B on AIME and HMMT and retains 94% to 100% of Qwen3-4B's accuracy. Because the cache size is fixed, both decoding speed and memory usage stay constant up to 128K tokens.

## Why the KV cache needs a budget

A transformer stores the key and value of every past token in every attention layer. For Qwen3-8B that comes out to 144 KiB per token, so a single 16K-token reasoning trace already takes up about 2.2 GiB of cache, and every new token has to read all of it. Once you serve a few requests like this at the same time, the KV cache quickly becomes the main bottleneck for both GPU memory and decoding speed, rather than the model itself. Sparse attention methods usually try to solve this in one of two ways. 

**Selection** methods, such as [Quest](https://arxiv.org/abs/2406.10774), [Native Sparse Attention](https://arxiv.org/abs/2502.11089), or the sparse attention in [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556), still keep the entire cache in memory and only read the most relevant parts for each new token. This speeds up attention, but it doesn't solve the memory problem because the cache still grows with every token.

**Eviction** methods, such as [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048), [TOVA](https://arxiv.org/abs/2401.06104), or [DMS](https://arxiv.org/abs/2506.05345), permanently remove tokens from the cache. Some of them keep a fixed fraction of all tokens, which slows down memory growth without stopping it. Others, like StreamingLLM and KVpop, cap the cache at a fixed number of entries so memory stops growing altogether.

<div class="slop-figure" data-slop-grade="clean">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of three rows of KV cache entries, one row per method, growing as a model generates tokens. Full attention stores every token and reads all of them; its row fills up to the GPU memory limit and turns red with "out of memory". Sparse attention with selection also stores every token but reads only a changing top-k subset, shown in teal among gray entries; it runs out of memory at the same moment. Sparse attention with eviction keeps a fixed budget of eight entries: each new token comes in, one stored token is dropped, and it keeps generating.](images/fig_cache_policies-slop-max.svg)

</div>

The tricky part about eviction is that once a token is dropped, you cannot get it back. You have to decide early on what later steps will still need, which is hard during a long math derivation. An intermediate calculation might only matter for the next couple of lines, while the original problem statement or a variable defined at the start stays relevant until the very end. Heuristic methods like H2O and TOVA rank tokens by the attention they have received so far, which tells you about the past rather than the future. Learned methods instead train an eviction policy directly. For example, DMS learns eviction gates while fine-tuning the model, and [KVzap](https://arxiv.org/abs/2601.07891) trains a small network to predict token scores from the model's hidden states.

KVpop also learns an eviction policy, but we train it to directly predict how much attention a token will still receive after it leaves the recent window. And instead of trying to predict the exact score for every token, we focus the training loss on the single boundary comparison that actually decides whether a token stays in the cache or gets dropped.

## A fixed cache per head

In KVpop, every attention head gets the same fixed cache budget. Each head always keeps the first few tokens of the sequence (the attention sinks that StreamingLLM showed models rely on) along with a sliding window of the most recent tokens. The remaining k slots are used as a long-range cache for older tokens, managed by our learned scorer. In our experiments, we use 4 sink tokens, a 256-token recent window, and a total budget of 4,096 or 2,048 entries per head.

<div class="slop-figure" data-slop-grade="clean">

![Animation of the cache of one attention head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of the cache of one attention head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of the cache of one attention head. On the left two dark sink tokens, then a long-range cache of seven teal entries, then a recent window of five light teal entries; every entry except the sinks has a bar above it showing its score. A new token arrives on the right and gets its score bar immediately. The window moves one step, and its oldest token, now amber, becomes a candidate next to the long-range cache. The weakest long-range entry is outlined in red, with a dashed line at the height of its bar. If the candidate's bar is higher, the weakest entry is evicted and the candidate joins the long-range cache; otherwise the candidate is dropped. All bars shrink a little with every step.](images/fig_kvpop_cache-slop-max.svg)

</div>

At each generation step, one token leaves the recent window and becomes a candidate for the long-range cache. If its score is higher than the lowest-scoring entry currently in that cache, we evict the weakest entry and put the candidate in its place. Otherwise, the candidate is dropped. All scores also decay by a small constant amount at every step so that tokens which were only important a long time ago eventually make room for newer ones.

Since every head shares the same fixed budget, we know the memory usage per sequence ahead of time and it stays constant no matter how long the answer becomes. Having uniform shapes across heads also keeps the decoding kernels much simpler.

### A stateless scorer

The simplest option for the scorer would be a linear projection that takes a token's hidden state as input and outputs a scalar. We extend this slightly to a two-layer MLP in each attention head, which takes a token's key and value as soon as it enters the cache and outputs its score. This is cheap to run and easy to parallelize across an entire sequence during training. We also detach the inputs to the scorer so gradients from the scorer loss never flow back into the base model's weights.

The main drawback of an MLP is that it has to judge each token on its own right when it is generated. Whether an intermediate step will still matter later often depends on what the model writes next, which a stateless scorer cannot see.

### A scorer with memory

Because tokens inside the recent window are never evicted anyway, we don't actually need a token's score until it is about to leave the window. That gives the scorer 255 extra tokens of lookahead before it has to make a decision. To take advantage of that later context, we give each attention head a small recurrent memory using an [mLSTM](https://arxiv.org/abs/2405.04517) with a matrix state.

<div class="slop-figure" data-slop-grade="clean">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of the same cache as in the previous figure, now with a stateful scorer and a box labelled "mLSTM state" under the recent window. A new token arrives on the right with a question mark instead of a score bar, labelled "new token, no score yet", and an arrow writes it into the state. The window moves one step, and its oldest token, now amber, competes with the weakest long-range entry exactly as before. Then the token at the old end of the window, labelled "scored here, from the state", reads from the state with an arrow and gets its score bar, while a bracket marks the later tokens in the window as already written to the state.](images/fig_delayed_scoring-slop-max.svg)

</div>

Whenever a new token arrives, we write its key and value into this recurrent state. Once an older token reaches the end of the recent window, we query the state with that token's key and value and pass the result through a small output layer to get its score. By that point, the state has already seen all the tokens that came after it in the window, so the score can take the next steps of the reasoning into account.

We compute this score one step before it is needed and reuse it afterwards, so it doesn't stall decoding. Each head keeps a 128 × 128 matrix state, which is quite small compared to a cache with thousands of entries, and we reduce the mLSTM models' cache budget slightly so total memory stays the same as for the MLP models. During training, chunkwise kernels let us run the mLSTM in parallel across the entire sequence.

## What should a score predict?

A token is only worth keeping if future queries will still attend to it. So for a given token t, we define its training target as the average attention it receives from all queries after it leaves the recent window.

$$
m_t = \frac{1}{N_t} \sum_{d \ge t + w} p_{d \to t}, \qquad r_t = \log\left(m_t + \epsilon\right)
$$

Here p is the attention probability from query position d to token t, w is the window size, N_t is the number of queries in the sum, and ε is a small constant so the logarithm stays finite. We leave out queries inside the recent window on purpose, since attention to nearby tokens is usually high and those queries can see token t anyway. What we care about is the tail of the attention mass after the window. Under grouped-query attention, multiple query heads share a single key-value head (and therefore a single cache and scorer), so we take the maximum target across those query heads to make sure a token is kept if any of them needs it.

Actually computing this target efficiently is a bit tricky. It requires summing down each column of the attention matrix, whereas fused kernels like FlashAttention never build that matrix in memory. Instead, they only give you the attention output and the logsumexp for each row.

<div class="slop-figure" data-slop-grade="clean">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation of a causal attention matrix with queries as rows and keys as columns. Cells near the diagonal, inside the recent window, are light teal; the rest of the lower triangle is gray. In the column of key t, the cells of queries after the window turn dark teal, and an arrow below the column says that the sum down the column is the attention key t receives after it left the window. Then every cell moves to its mirrored position across the diagonal while the axis words "keys" and "queries" trade places, and a caption reads "second attention call: keys and queries swapped". The dark teal column has become a row, with an arrow saying its logsumexp comes from the attention kernel. The matrix then flips back.](images/fig_transposed_target-slop-max.svg)

</div>

We can get around this by swapping the roles of queries and keys, which turns the column sum into a row reduction that standard attention kernels already know how to do. In this second attention call, the keys act as queries and the queries act as keys, keeping the same dot products while transposing the matrix. We just need two small adjustments so that each row's logsumexp matches the log of the column sum. First, we subtract each original query's normalizer (LSE_d below) to turn the raw logits into log-probabilities. Second, we mask out all queries before d = t + w.

$$
\log \sum_{d \ge t + w} p_{d \to t} = \operatorname{logsumexp}_{d \ge t + w} \left( \frac{q_d^\top k_t}{\sqrt{d_k}} - \operatorname{LSE}_d \right)
$$

Using [FlexAttention](https://arxiv.org/abs/2412.05496), this comes down to a single extra kernel call per layer with a custom score modification and block mask. It only runs during training and uses memory linear in the sequence length. On Qwen3-4B with our 16K training sequences, it takes 7.8 ms and 264 MiB per layer, which is roughly 30 times faster than an explicit chunked computation that needs 6.3 GiB. Rather than running an extra dense pass for the normalizers, we simply reuse the ones already returned by the model's sparse attention during training. In our ablations, this worked just as well as using dense normalizers.

Assuming we already have `lse` from the sparse attention pass (and batch size 1 for simplicity), the whole target computation takes only a few lines of PyTorch.

```python
import torch
from torch.nn.attention.flex_attention import (
    AuxRequest,
    create_block_mask,
    flex_attention,
)

flex_attn = torch.compile(flex_attention)

@torch.no_grad()
def future_attention_target(q, k, lse, window_size):
    """Compute log average future attention outside the recent window.

    Args:
        q: Query states of shape (1, n_q_heads, seq_len, head_dim).
        k: Key states of shape (1, n_kv_heads, seq_len, head_dim).
        lse: Rowwise logsumexp of shape (1, n_q_heads, seq_len) from the
            sparse attention pass.
        window_size: Number of recent tokens excluded from the target.
    """
    _, n_q_heads, seq_len, _ = q.shape
    n_kv_heads = k.shape[1]
    n_groups = n_q_heads // n_kv_heads

    # In swapped coordinates, q_idx is token t and kv_idx is future query d
    def future_mask(b, h, q_idx, kv_idx):
        return kv_idx >= q_idx + window_size

    def score_mod(score, b, h, q_idx, kv_idx):
        return score - lse[b, h, kv_idx]

    # Build the block-sparse mask (shared across heads and cacheable across steps)
    block_mask = create_block_mask(
        future_mask, B=None, H=None,
        Q_LEN=seq_len, KV_LEN=seq_len, device=q.device,
    )

    # Swap Q and K so the column sum becomes a row logsumexp
    _, aux = flex_attn(
        query=k.repeat_interleave(n_groups, dim=1),
        key=q,
        value=q,  # dummy tensor, we only need the LSE
        score_mod=score_mod,
        block_mask=block_mask,
        return_aux=AuxRequest(lse=True),
    )

    # Drop the last window_size tokens (no queries exist after the window)
    future_lse = aux.lse[..., :-window_size].float()

    # Subtract log(N_t) to turn the sum over future queries into a mean
    n_future = torch.arange(
        seq_len - window_size, 0, -1, device=q.device, dtype=torch.float32
    )
    target = future_lse - n_future.log()

    # Take the max across query heads sharing each key-value head
    return target.view(1, n_kv_heads, n_groups, -1).amax(dim=2)
```

## Training on the eviction decision

Once we have these targets, the most straightforward approach would be to train the scorer with a regression loss on every token. The problem is that the scorer then spends most of its capacity trying to order tokens that are nowhere near being evicted. At any given step, only one comparison actually changes what stays in the cache, which is whether the token leaving the window beats the cutoff (the weakest of the k tokens kept by the target ranking).

<div class="slop-figure" data-slop-grade="clean">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Animation with two ranked lists of the same tokens, the target ranking on the left and the scorer ranking on the right, highest score at the top. In both lists one token is outlined and labelled "cutoff", with a dashed line under it: tokens above the line are kept. A new amber token is inserted into the target ranking above the cutoff, labelled "keep: y = +1". In the scorer ranking it starts below the cutoff, labelled "scorer: drop", and an arrow labelled "loss" moves it above the cutoff. In a second round the new token falls below the cutoff in the target ranking, labelled "drop: y = −1", starts above it in the scorer ranking and is moved below.](images/fig_boundary_loss-slop-max.svg)

</div>

The target ranking gives us a binary label for this comparison, with y = +1 if the new token should be kept and y = −1 if it should be dropped. We then apply a logistic loss with temperature τ to the difference between the scorer's predicted scores for the new token and the cutoff.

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

When the scorer already ranks the pair in the same order as the target, the loss stays close to zero. When it gets the decision wrong by keeping a token the target would drop or dropping one it would keep, the loss grows almost linearly with the margin. Because we only evaluate one pair per step and head, the loss is very cheap to compute once we have the cutoffs. We take the cutoff from the target ranking rather than from the scorer's own predictions, which gives us a stable training signal right from the start when the scorer's ranking is still essentially random. We also down-weight near-ties and balance the keep and drop decisions for each head.

### Parallel training

To train a KVpop model in parallel across an entire sequence, we also need an attention mask that matches step-by-step online eviction at every query position at once. Because score decay reduces every score by the same amount at each step, the relative ordering of earlier tokens never changes as the sequence progresses. Once a token drops out of the top-k, it can never come back later. That means each query's visible cache is simply the sink tokens, the recent window, and the top-k of all earlier eligible tokens. We use a Triton kernel with a running top-k over a Fenwick tree to find the cutoff for every query, and FlexAttention then evaluates the mask on the fly. We also verify with a unit test that this parallel mask matches online eviction token for token.

## Experiment setup

We retrofit [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) with KVpop on 4.2 billion tokens of math reasoning data from [Nemotron-Math](https://arxiv.org/abs/2512.15489) in 16K-token sequences. The model adapts to the sparse cache through distillation from its original dense teacher, while the scorers learn from the boundary loss.

We evaluate our models on AIME 2024 and 2025 as well as HMMT February and November 2025. That gives 120 problems in total, and we generate 16 answers per problem. Our two cache budgets of 4,096 and 2,048 entries per head correspond to 75% and 88% compression on a 16K-token answer.

## Results

The chart below shows accuracy relative to the dense teacher, while any differences mentioned in the text are in percentage points of absolute accuracy.

<div class="slop-figure" data-slop-grade="clean">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Dot plot of math accuracy relative to the full-attention teacher, in two panels for 75% and 88% compression, with an open dot for Qwen3-4B and a filled dot for Qwen3-8B. At 75%: KVpop with the mLSTM 100% and 104%, KVpop with the MLP 97% and 100%, ForesightKV 103% and 98%, DMS 95% and 95%, StreamingLLM+ 91% and 91%, KVzap 89% and 86%, StreamingLLM 76% and 72%. At 88%: KVpop with the mLSTM 94% and 101%, KVpop with the MLP 97% and 100%, ForesightKV 106% and 82%, DMS 90% and 83%, StreamingLLM+ 73% and 67%, KVzap 40% and 36%, StreamingLLM 47% and 37%.](images/fig_results-slop-max.svg)

</div>

- **KVpop keeps the teacher's accuracy on Qwen3-8B at both budgets.** On Qwen3-4B it retains 100% and 94% with the mLSTM scorer and 97% at both budgets with the MLP. With either scorer, KVpop is the only method that stays above 90% across all four settings.
- **Learned eviction makes a clear difference.** StreamingLLM+, which is a plain sliding window trained with the exact same data and cache budget as KVpop, only reaches 67% to 91%. That leaves a gap of 4 to 15 points to KVpop, which is statistically significant in all four settings.
- **[ForesightKV](https://arxiv.org/abs/2602.03203)** is the closest related approach. It also trains on future attention, though it pools scores over blocks of tokens and evicts in chunks. We reimplemented its supervised stage and trained it with the same data and budget. While it is the strongest method on Qwen3-4B, it drops to 82% on Qwen3-8B at 88% compression, where both KVpop variants beat it by 7 to 8 points.
- **Fine-tuning alone doesn't inflate the results.** All scores are measured against the original teacher model. If we turn eviction off, our fine-tuned checkpoints stay within 1.6 points of the teacher on math, and scores on MMLU, GSM8K, and IFEval change by at most 2 points.

When we looked at what the learned policy actually keeps in reasoning traces, an interesting pattern showed up. It tends to drop plain numbers fairly quickly once they have been used, while holding on to tokens that structure the derivation, like "Thus", "=", and operation words.

## Decoding speed and memory

Having a fixed cache budget really pays off during decoding. Below we benchmark Qwen3-8B at batch size 8 on a single H100 from 16K to 128K generated tokens.

<div class="slop-figure" data-slop-grade="clean">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput.svg)

</div>

<div class="slop-figure" data-slop-grade="medium">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput-slop-medium.svg)

</div>

<div class="slop-figure" data-slop-grade="max">

![Line chart of decoding throughput of Qwen3-8B at batch size 8 on one H100, against the number of generated tokens from 16K to 128K. KVpop, with a fixed 2,048 entries per head, stays at 445 to 451 tokens/s with 19 GiB of peak memory. DMS stays at 170 to 178 tokens/s with 20 to 38 GiB. Full attention falls from 113 to 61 tokens/s between 16K and 32K and runs out of memory at 64K.](images/fig_throughput-slop-max.svg)

</div>

KVpop decodes at roughly 450 tokens/s all the way from 16K to 128K generated tokens while keeping peak memory at 19 GiB. At 128K tokens, that is 2.6 times faster than DMS at half the memory. Because DMS keeps a fixed fraction of tokens, its cache still grows as the answer gets longer. By 128K tokens, each sequence needs about 2.8 GiB with DMS compared to 0.4 GiB with KVpop, so an 80 GB GPU can fit around 23 sequences with DMS versus 150 with KVpop.

## Limitations

There are two main limitations to keep in mind. First, giving every head the same budget keeps memory and speed predictable, but it makes exact retrieval of arbitrary strings harder at high compression. In single-needle retrieval at 88% compression, KVpop still finds most needles, though it misses many random UUIDs. DMS finds all of them because it can leave a few heads at full attention.

Second, we trained and evaluated accuracy up to 16K tokens. The 128K numbers above only measure decoding speed and memory, so how well the learned policy generalizes to much longer reasoning traces is still an open question.

We are already working on follow-up improvements to address both of these points, so stay tuned.

## More

- Read the full paper, [KVpop: Key-Value Cache Compression with Predictive Online Pruning](https://arxiv.org/abs/2607.05061), for all ablations, statistical tests, and implementation details.
- Try the model checkpoint [Qwen3-8B-KVpop-4x](https://huggingface.co/sirluk/Qwen3-8B-KVpop-4x) on Hugging Face (Qwen3-8B with a budget of 4,096 entries per head).

## Acknowledgements

We acknowledge EuroHPC Joint Undertaking for awarding us access to Leonardo at CINECA, Italy, Deucalion at MACC, Portugal, and Discoverer at SofiaTech, Bulgaria.
