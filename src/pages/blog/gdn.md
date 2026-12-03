---
layout: ../../layouts/Layout.astro
title: "Learning the GDN Pallas TPU kernel"
description: "An intuitive guide to the causal_conv1d_gated_delta_rule GDN Pallas TPU kernel in tokamax"
pubDate: 2026-12-01
---

# Learning the GDN Pallas TPU kernel

tokamax `causal_conv1d_gated_delta_rule`. Source: [vanbasten23/tokamax @ 42acbdc](https://github.com/vanbasten23/tokamax/tree/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule). All links below point to this commit.

> **Summary**
>
> 1. This one kernel does **Conv1D + SiLU + the gated delta rule**, i.e. Parts C–F of HF's `Qwen3_5MoeGatedDeltaNet.forward`.
> 2. It's built for **serving**: all requests are packed into one token array (a "ragged batch"), and the states live in a shared cache pool.
> 3. It runs **two Pallas kernels** one after the other: first all decode sequences (**recurrent** math), then all prefill sequences (**chunked** math).
> 4. The **reference implementation** is plain JAX and uses only the recurrent math, one token at a time. It's the ground truth the kernel is tested against.

**Sections**

1. [Inputs, outputs, and the ragged batch](#1-inputs-outputs-and-the-ragged-batch)
2. [The reference implementation](#2-the-reference-implementation)
3. [Recurrent vs chunked inside the kernel](#3-recurrent-vs-chunked-inside-the-kernel)
4. [Overall execution flow](#4-overall-execution-flow)
5. [File map and reading order](#5-file-map-and-reading-order)
6. [Glossary](#6-glossary)

## 1. Inputs, outputs, and the ragged batch

HF uses padded tensors like `[B, T, ...]`. A serving engine (vLLM-style) instead **packs every request's new tokens into one long array**, with no padding between requests. A few small integer arrays describe where each request starts and where its state lives.

### An example batch

Let's say there are 5 requests in this step:

- **A, B, C** are decoding: 1 new token each.
- **D** is a brand-new prompt of 5 tokens (no history).
- **E** is the second part of a long prompt (chunked prefill): 3 new tokens, and 10 tokens were already processed earlier.

<img
  src="/images/gdn/ragged_batch.svg"
  width="860"
/>

*All numbers are made up for illustration. D has no history, so it starts from a zero state even though it owns slot 2.*

### The arguments of [`fused_conv1d_gdn`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/wrapper.py#L343)

| Argument | Shape | Meaning | In HF |
|---|---|---|---|
| `qkv` | [num_tokens, dim]; dim = 2·n_kq·d_k + n_v·d_v | Packed Q, K, V **before** conv1d | `mixed_qkv` (Part B output) |
| `b`, `a` | [num_tokens, n_v] | Raw gate logits | `b`, `a` |
| `states` | (conv [slots, K−1, dim], recurrent [slots, n_v, d_k, d_v]); or one unified pool | The cache pool. Updated in place (donated) | `conv_state`, `recurrent_state` |
| `conv_weight`, `conv_bias` | [dim, 1, K], [dim] | Depthwise conv weights (K = 4) | `self.conv1d` |
| `a_log`, `dt_bias` | [n_v] | For computing $g$ | `A_log`, `dt_bias` |
| `query_start_loc` | [num_seqs + 1] | Where each request's tokens start | — (padding instead) |
| `seq_lens` | [num_seqs] | Total length incl. history | — |
| `state_indices` | [num_seqs] | Which slot holds each request's state | — (one state per batch row) |
| `distribution` | [3] | `[decode_end, prefill_end, mixed_end]`. The kernel only uses `[0]` and `[2]` | — |

**Outputs:** the updated `states`, and `out` of shape [num_tokens, n_v·d_v]. That's HF's `core_attn_out`, before the gated RMSNorm (Part G).

> Optional arguments for **speculative decoding** and **prefix caching** (`num_spec_tokens`, `read_offsets`, `read_state_indices`, `ckpt_indices`) can be ignored for now. With their defaults, every request reads and writes the single slot `state_indices[i]`.

## 2. The reference implementation

Source: [`reference.py`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py). It's plain JAX, short, and has no TPU-specific tricks, so **read it first**. The tests compare the kernel against it.

<img
  src="/images/gdn/reference_call_tree.svg"
  width="820"
/>

### How it lines up with HF

| HF `Qwen3_5MoeGatedDeltaNet.forward` | Reference |
|---|---|
| Part A–B: input mask, linear projections | **Not included.** The caller passes `qkv`, `b`, `a` |
| Part C: causal Conv1D, cache update | `ragged_conv1d_jax`. Each request's conv window starts from its own `conv_state` slot (or zeros) |
| SiLU (inside HF's `causal_conv1d_fn`) | `jax.nn.silu(mixed_qkv)` at the top of `ragged_gated_delta_rule_ref` |
| Part D: split Q, K, V | Slice `[:key_dim]`, `[key_dim:2·key_dim]`, `[2·key_dim:]` |
| Part E: $\beta$ = sigmoid(b), $g = -e^{A\_{log}}\cdot$softplus$(a + dt\_{bias})$ | Same formulas, inside `scan_fn` |
| Part F: `torch_recurrent_gated_delta_rule` (decode) / `torch_chunk_gated_delta_rule` (prefill) | **Always recurrent**: `lax.scan` of `_recurrent_gated_delta_rule_step`, one token at a time, even for prefill |
| GQA head repeat, l2norm, $q \cdot 1/\sqrt{d\_k}$ | `jnp.repeat`, `l2_normalize_ref`, `q * scale` |
| Part G: gated RMSNorm, out_proj | **Not included** |

### Conv1D in the reference: `ragged_conv1d_jax`

Symbols used for shapes below:

| Symbol | Meaning |
|---|---|
| `N` | number of tokens in the packed batch (`x.shape[0]`) |
| `D` | channels = 2·n_kq·d_k + n_v·d_v (12288 for Qwen3.5) |
| `K` | conv kernel size (4), so K−1 = 3 past inputs are cached |
| `S` | number of request entries (`state_indices.shape[0]`) |
| `P` | number of slots in the cache pool (`conv_state.shape[0]`) |

Input shapes: `x [N, D]`, `conv_state [P, K−1, D]`, `conv_weight [D, 1, K]`, `conv_bias [D]`, `query_start_loc [S+1]`, `state_indices [S]`, `has_initial_state [S]`, `distribution [3]`.

> **How the weights line up.** All three functions use the same convention. Weight index $k = K-1$ multiplies the *current* token, and $k = 0$ multiplies the oldest one: $$\text{out}[t] = \text{bias} + \sum\_{k=0}^{K-1} w[:, k]\\\, x[t - (K-1) + k]$$ None of these functions applies SiLU. That happens later, in `ragged_gated_delta_rule_ref`.

### [`ragged_conv1d_jax`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py#L443-L486): the dispatcher

```
is_decode_only = distribution[0] == distribution[2]   # scalar bool
# distribution = [decode_end, prefill_end, mixed_end]
# decode_end == mixed_end means every valid request is a 1-token decode

return jax.lax.cond(is_decode_only, decode_only_branch, mixed_prefill_branch, operand=None)
```

- `decode_only` is a **fast special case** for "every request has exactly 1 token".
- `mixed_prefill` is the **general case**. It also handles decode requests, since those are just sequences of length 1.

Both return `(out [N, D], updated_conv_state [P, K−1, D])`.


### Q: Why do we need a complicated "ragged_conv1d_mixed_prefill" reference impl when there is already a simpler version reference impl "ragged_conv1d_decode_only"?

The short answer: `decode_only` can't handle prefill at all. The two functions aren't a simple and a complicated version of the same thing. `decode_only` is a special case, and `mixed_prefill` is the general case.

Why `decode_only` breaks for prefill

decode_only assumes two things:
1. Token i belongs to request i, so it can use `state_indices[token_idx]`.
2. A token's conv window = its K−1 cached inputs + itself.

Both fail once a request has more than 1 token. Take a prompt `[a, b, c, d, e]`:
- Token `c`'s window is `[s₋₁, a, b, c]`. Two of its inputs are earlier tokens in the same batch, not the cache.
- Only the very first token's window comes fully from `conv_state`.
- There's no single slot per token to read from.


### [`ragged_conv1d_decode_only`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py#L376-L440)

The idea: each token is its own request, so its conv window is just "the K−1 cached inputs + this token".

```
def ragged_conv1d_decode_only(
    x,
    conv_state,
    conv_weight,
    conv_bias,
    query_start_loc,
    state_indices,
    distribution,
    has_initial_state,
    *,
    kernel_size,
):
    num_tokens = x.shape[0]                                   # N

    token_idx = jnp.arange(num_tokens)                        # [N]
    req_state_indices = state_indices[token_idx]              # [N]  slot of each token's request
    # Assumes token i belongs to request i (query_start_loc = [0,1,2,...]).

    raw_state = conv_state[req_state_indices]                 # [N, K-1, D]  gather cached inputs
    # N.B. `has_initial_state[token_idx]` has shape [N] 
    # The manual added `None, None` in `has_initial_state[token_idx, None, None]-->[token_idx, 1, 1]` is needed
    # so that `has_initial_state[token_idx, None, None]` can be broadcast to the same shape as
    # other operands (e.g. `raw_state`) in jnp.where. Without it,
    # `has_initial_state` will be treated as `[      N]`   → treated as `[1, 1, N]` hence may fail to
    # broadcast to the same shape as `raw_state`.
    gathered_state = jnp.where(
        has_initial_state[token_idx, None, None],             # [N, 1, 1]
        raw_state, jnp.zeros_like(raw_state))                 # [N, K-1, D]  zeros if no history

    lhs = jnp.concatenate([
        gathered_state.astype(f32),                           # [N, K-1, D]  x[t-3], x[t-2], x[t-1]
        x[:, jnp.newaxis, :].astype(f32),                     # [N, 1,   D]  x[t]
    ], axis=1)                                                # [N, K, D]    full conv window, oldest first

    out = jnp.einsum("nkd,dk->nd", lhs,
                     conv_weight[:, 0, :].astype(f32),        # [D, K]
                     precision=HIGHEST)                       # [N, D]
    # out[n, d] = Σ_k lhs[n, k, d] * w[d, k]  → depthwise: each channel d has its own K weights

    if conv_bias is not None:
        out = out + conv_bias.astype(f32)                     # [N, D] + [D]

    num_valid_seqs = distribution[2]                          # scalar

    new_state_extracted = jnp.concatenate([
        gathered_state[:, 1:, :],                             # [N, K-2, D]  drop the oldest input
        x[:, jnp.newaxis, :].astype(conv_state.dtype),        # [N, 1,   D]  append the current token
    ], axis=1)                                                # [N, K-1, D]  window slides by one

    valid_mask = token_idx < num_valid_seqs                   # [N]  padding tokens are False
    states_to_set = jnp.where(valid_mask[:, None, None],
                              new_state_extracted,            # valid: new window
                              raw_state)                      # padding: write back unchanged
                                                              # [N, K-1, D]

    updated_conv_state = conv_state.at[req_state_indices].set(states_to_set)   # [P, K-1, D]  scatter

    out = jnp.where(valid_mask[:, None], out, 0.0)            # [N, D]  zero padding rows
```

Small example with K = 4: old state `[x₋₃, x₋₂, x₋₁]` + current `x₀` → output uses `[x₋₃, x₋₂, x₋₁, x₀]`, new state `[x₋₂, x₋₁, x₀]`.

### [`ragged_conv1d_mixed_prefill`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py#L294-L373)

The idea, in 3 steps:

1. **Convolve everything as if it were one long sequence.** This gives the right answer for every token *except* the first K−1 tokens of each request. Those would wrongly see the previous request's tokens, or zero padding, instead of their own cached state.
2. **Fix up those first K−1 tokens** of each request using its `conv_state`.
3. **Build the new conv_state**: the last K−1 inputs of each request.

The function `ragged_conv1d_mixed_prefill` has the same signature as `ragged_conv1d_decode_only`.

```
num_tokens = x.shape[0]                                   # N
max_blocks = state_indices.shape[0]                       # S
num_valid_seqs = distribution[2]                          # scalar

# ---- Step 1: naive conv over the whole packed array ----
out = _depthwise_conv1d_loop_and_bias(x, conv_weight, conv_bias)    # [N, D] f32
```

Inside [`_depthwise_conv1d_loop_and_bias`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py#L268-L291):

```
padded_x = jnp.pad(x, ((K-1, 0), (0, 0)))                 # [N+K-1, D]  K-1 zero rows in front
for k in range(K):
    x_slice = padded_x[k : k + N, :]                      # [N, D]  x_slice[t] = x[t-(K-1)+k]
    weight_slice = conv_weight[:, 0, k]                   # [D]
    out += x_slice * weight_slice                         # [N, D]  (bias added on k=0)
```

```
# ---- Step 2: fix the first K-1 outputs of every request ----
query_start_loc = _fix_query_start_loc(query_start_loc, num_valid_seqs)   # [S+1]
# entries after num_valid_seqs are set to the last valid end → invalid requests get length 0

starts  = query_start_loc[:-1]                            # [S]
lengths = query_start_loc[1:] - query_start_loc[:-1]      # [S]

gather_indices, scatter_indices = _get_boundary_indices(starts, lengths, K, num_valid_seqs)
#   gather_indices  [S, K-1] = starts + min(k, lengths-1)
#     → positions of each request's first K-1 tokens (clamped to its last token if it is shorter)
#   scatter_indices [S, K-1] = starts + k   if k < length and request valid,  else -1
#     → which rows of `out` to overwrite; -1 means "don't write"

x_first = x[gather_indices]                               # [S, K-1, D]  first K-1 inputs per request

gathered_state = conv_state[state_indices]                # [S, K-1, D]  cached inputs per request
gathered_state = jnp.where(has_initial_state[:, None, None],
                           gathered_state, 0)             # [S, K-1, D]  zeros for fresh prompts

combined_tokens = jnp.concatenate(
    [gathered_state.astype(f32), x_first.astype(f32)], axis=1)   # [S, 2(K-1), D]
# per request: [cached x₋₃ x₋₂ x₋₁ | new x₀ x₁ x₂]

b_out = lax.conv_general_dilated(
    combined_tokens,                                      # NWC: [S, 2(K-1), D]
    conv_weight.astype(f32),                              # OIW: [D, 1, K]
    window_strides=(1,), padding="VALID",
    dimension_numbers=("NWC", "OIW", "NWC"),
    feature_group_count=x.shape[-1],                      # = D → depthwise
    precision=HIGHEST,
).reshape(-1, x.shape[-1])                                # [S, K-1, D] → [S·(K-1), D]
# VALID output length = 2(K-1) - K + 1 = K-1.
# output j uses combined[j : j+K] = the correct window for new token j

if conv_bias is not None:
    b_out += conv_bias.astype(f32)[jnp.newaxis, :]        # [S·(K-1), D]

out = out.at[scatter_indices.flatten()].set(              # overwrite the wrong boundary rows
    b_out, mode="drop", wrap_negative_indices=False)      # -1 is out of range → dropped
                                                          # out: [N, D]

total_valid_tokens = query_start_loc[num_valid_seqs]      # scalar
valid_token_mask = jnp.arange(num_tokens) < total_valid_tokens   # [N]
out = jnp.where(valid_token_mask[:, None], out, 0.0)      # [N, D]  zero padding rows

# ---- Step 3: new conv_state = the last K-1 inputs of each request ----
true_valid_seq_mask = jnp.arange(max_blocks) < num_valid_seqs    # [S]

safe_idx_x, is_from_old_state, idx_g = _get_state_update_indices(query_start_loc, K, num_tokens)
#   safe_idx_x        [S, K-1] = end - [K-1, ..., 1], clipped to [0, N-1]
#     → positions of each request's last K-1 tokens
#   is_from_old_state [S, K-1] = k < (K-1 - length)
#     → if the request has fewer than K-1 new tokens, the first slots must come from the OLD state
#   idx_g             [S, K-1] = clip(k + length, 0, K-2)
#     → which old-state row to use: the old state shifted left by `length`

x_tokens = x[safe_idx_x].astype(conv_state.dtype)         # [S, K-1, D]
r_grid = jnp.arange(max_blocks)[:, None]                  # [S, 1]
state_tokens = gathered_state[r_grid, idx_g]              # [S, K-1, D]  shifted old state

new_state_extracted = jnp.where(is_from_old_state[..., None],
                                state_tokens, x_tokens)   # [S, K-1, D]

updated_conv_state = conv_state.at[state_indices].set(    # [P, K-1, D]
    jnp.where(true_valid_seq_mask[:, None, None],
              new_state_extracted,                        # valid: new state
              conv_state[state_indices]))                 # invalid: unchanged
```

### A worked example, with easy numbers

To keep it tiny, this example uses **K = 3** (each token looks at itself + 2 tokens back), **1 channel**, **all weights = 1**, and **no bias**. Then each output is just **the sum of its 3-token window**. The code works the same with K = 4.

<img
  src="/images/gdn/conv1d_mixed_prefill_example.svg"
  width="860"
/>

*The whole example in one picture. The steps below go through it slowly.*

#### The setup

Two requests are packed into one array `x`:

```
Request P: history (from an earlier step) = [10, 20]   new tokens = 1, 2, 3
Request Q: history (from an earlier step) = [30, 40]   new tokens = 4, 5

x (packed new tokens):   row:  0   1   2   3   4
                               1   2   3   4   5
                               └─ P ───┘   └ Q ┘
query_start_loc = [0, 3, 5]
conv_state      = P: [10, 20],  Q: [30, 40]      ← the "history"
```

**The correct answers.** Each token sums its own request's last 3 inputs, reaching into the history when needed:

```
row 0 (P's 1):  10 + 20 + 1 = 31
row 1 (P's 2):  20 +  1 + 2 = 23
row 2 (P's 3):   1 +  2 + 3 =  6
row 3 (Q's 4):  30 + 40 + 4 = 74
row 4 (Q's 5):  40 +  4 + 5 = 49
```

The goal is to get `[31, 23, 6, 74, 49]`.

#### Step 1: `_depthwise_conv1d_loop_and_bias`, the "naive" conv

This step **pretends `x` is one long sequence**. It ignores where requests start and ignores the history. It puts K−1 = 2 zeros in front and slides a window of 3:

```
padded:   0   0   1   2   3   4   5
         [─────────]                    row 0:  0+0+1 = 1
             [─────────]                row 1:  0+1+2 = 3
                 [─────────]            row 2:  1+2+3 = 6
                     [─────────]        row 3:  2+3+4 = 9
                         [─────────]    row 4:  3+4+5 = 12
```

The loop computes exactly this, in a sneaky way. Instead of sliding one window, it shifts the whole column and adds:

```
k=0: padded[0:5] = [0, 0, 1, 2, 3]   (each row's input from 2 back)
k=1: padded[1:6] = [0, 1, 2, 3, 4]   (1 back)
k=2: padded[2:7] = [1, 2, 3, 4, 5]   (itself)
                   ─────────────────
sum (weights=1)  = [1, 3, 6, 9, 12]
```

Same result. Each column of the 3 shifted copies is one row's window.

#### Which rows came out wrong?

```
row:        0    1    2    3    4
naive:      1    3    6    9   12
correct:   31   23    6   74   49
            ✗    ✗    ✓    ✗    ✗
```

- **Row 2 is right.** Its window `[1, 2, 3]` lies entirely inside P's new tokens.
- **Rows 0 and 1 (P's first 2 tokens) are wrong.** Their windows should reach back into P's history `[10, 20]`, but they got padding zeros instead.
- **Rows 3 and 4 (Q's first 2 tokens) are wrong.** Their windows should reach into Q's history `[30, 40]`, but they got P's tokens `2, 3` instead.

**Rule:** only the **first K−1 rows of each request** can be wrong, because only they reach back past the start of their request. Everything else is already correct.

#### Step 2: fix the first K−1 rows of each request

For each request, **glue its history in front of its first K−1 new tokens**, then slide the window again:

```
P:  [10, 20 | 1, 2]
    [──────────]          10+20+1 = 31  → write to row 0
        [──────────]      20+1+2  = 23  → write to row 1

Q:  [30, 40 | 4, 5]
    [──────────]          30+40+4 = 74  → write to row 3
        [──────────]      40+4+5  = 49  → write to row 4
```

Overwrite those rows:

```
row:        0    1    2    3    4
before:     1    3    6    9   12
after:     31   23    6   74   49   ✓ all correct
```

For a **brand-new prompt** (no history), the history is replaced by zeros, `[0, 0 | ...]`, and the same fix-up runs.

#### Step 3: save the new history for next time

Each request's new `conv_state` is **its last K−1 inputs**, so that next step can reach back into them:

```
P: last 2 of [10, 20, 1, 2, 3] → [2, 3]
Q: last 2 of [30, 40, 4, 5]    → [4, 5]
```

**Edge case: a request with fewer than K−1 new tokens.** Say request R has history `[50, 60]` and only 1 new token `7`:

```
R: last 2 of [50, 60, 7] → [60, 7]
                            ↑    ↑
                     from old    from new
                     history     tokens
```

That's what `is_from_old_state` is for: it says which slots come from the old history and which from the new tokens.

#### Where each piece lives in the code

| Picture above | Code |
|---|---|
| Step 1 naive conv | `out = _depthwise_conv1d_loop_and_bias(x, ...)` |
| P's first rows = 0, 1; Q's = 3, 4 | `gather_indices` = `[[0, 1], [3, 4]]` (which rows to read from `x`) |
| Write them back to rows 0, 1 and 3, 4 | `scatter_indices` = `[[0, 1], [3, 4]]` (which rows to overwrite) |
| P's first new tokens `[1, 2]`, Q's `[4, 5]` | `x_first = x[gather_indices]` |
| P's history `[10, 20]`, Q's `[30, 40]` (or zeros) | `gathered_state` |
| `[10, 20 \| 1, 2]` and `[30, 40 \| 4, 5]` | `combined_tokens = concat(gathered_state, x_first)` |
| Slide the window again: `[31, 23]`, `[74, 49]` | `b_out = lax.conv_general_dilated(...)` |
| Overwrite rows 0, 1, 3, 4 | `out.at[scatter_indices].set(b_out)` |
| Last K−1 inputs: `[2, 3]`, `[4, 5]` | `x_tokens = x[safe_idx_x]` |
| `[60, 7]` mixing old and new | `jnp.where(is_from_old_state, state_tokens, x_tokens)` |

**One more edge case,** for `scatter_indices = -1`. If R has only 1 new token, there's only 1 row to fix, but the code always builds K−1 = 2 windows per request. The second window is garbage, so its scatter index is set to `-1`, which means "don't write this one".


### The 5 steps inside [`_recurrent_gated_delta_rule_step`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py#L43-L97)

The code computes the same 5 steps (Forget, Guess, Error, Write, Read) but rearranged a little: it never builds $\widetilde S$ as its own variable. It multiplies by $e^{g}$ where it's needed instead. Here `state` is the old memory $S\_{t-1}$:

| Code | Math | Which step |
|---|---|---|
| `k_state = einsum(k, state)` | $S\_{t-1}^\top k\_t$ |  |
| `v_diff = v - exp(g) * k_state` | $v\_t - e^{g\_t} S\_{t-1}^\top k\_t = v\_t - \widetilde S\_t^\top k\_t = v\_t - \hat v\_t$ | 1 Forget + 2 Guess |
| `v_new = beta * v_diff` | $\delta\_t = \beta\_t (v\_t - \hat v\_t)$ | 3 Error |
| `out = exp(g) * (q·state) + (q·k) * v_new` | $\widetilde S\_t^\top q\_t + (k\_t^\top q\_t)\\\,\delta\_t = (\widetilde S\_t + k\_t\delta\_t^\top)^\top q\_t = S\_t^\top q\_t$ | 5 Read |
| `new_state = state * exp(g) + outer(k, v_new)` | $S\_t = \widetilde S\_t + k\_t \delta\_t^\top$ | 4 Write |

> The output line is the only one that looks different. It reads the *updated* memory without building it first: reading $S\_t = \widetilde S\_t + k\_t\delta\_t^\top$ with $q\_t$ is the same as reading the old memory, plus the new write seen through $q\_t^\top k\_t$. The kernel's `recurrent_gdn` uses the same trick.

## 3. Recurrent vs chunked inside the kernel

The reference always loops token by token. The kernel has two paths, chosen by [`GDNConfig.use_recurrent`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/config.py#L126-L132):

```
return self.chunk_size == 1 or self.window_size > 1
```

|  | Decode pass (`GDNMode.BATCHED`) | Prefill pass (`GDNMode.PER_SEQ`) |
|---|---|---|
| Which requests | `[0, distribution[0])` | `[distribution[0], distribution[2])` |
| chunk_size | 1 (= window_size) | tile size, e.g. 64 |
| GDN function | [`recurrent_gdn`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_gdn.py#L334) | [`chunked_gdn`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_gdn.py#L259) → [`chunked_gdn_per_seq`](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_gdn.py#L111) |
| HF equivalent | `torch_recurrent_gated_delta_rule` | `torch_chunk_gated_delta_rule` |

### `recurrent_gdn`: same as the reference step

For each token: `state_updated = state * gating` ($\widetilde S\_t$). Then `kq_proj = [k; q] @ state_updated` gives both $\hat v\_t$ and $\widetilde S\_t^\top q\_t$ **in one matmul**, by stacking $k$ and $q$. The rest matches the reference table above.

### `chunked_gdn_per_seq`: your section 1.x math, almost line by line

Each call handles one chunk of one request (one head group, all heads at once).

| Kernel variable | Math (blog section) | HF variable |
|---|---|---|
| `g_cum_sum_log` | $G\_i$ (1.3) | `cum_decay` |
| `gating_map` = exp(G_i − G_j) | $d\_{ij}$ (1.3) | `pairwise_decay` |
| `gating_forward` = exp(G_i) | $e^{G\_i}$ | `cum_decay.exp()` |
| `gating_backward` = exp(G_C − G_i) | $e^{G\_C - G\_i}$ (1.7) | `(cum_decay[..., -1:] - cum_decay).exp()` |
| `gating_last` = exp(G_C) | $e^{G\_C}$ (1.7) | `chunk_decay` |
| `t` (diagonal set to 1) | $I + L$ (1.4) | `ut_system` + `unitriangular=True` |
| `t_inv = invert_triangular_matrix(t)` | $(I+L)^{-1}$ (1.5) | inside `solve_triangular` |
| `merged_v_k` = [βV \| β·e^G·K] | $[\\\,BV \mid Z\\\,]$ (1.4) | `v_beta`, `decayed_k_beta` |
| `u, w = split(t_inv @ merged_v_k)` | $U, W$ (1.5) | `new_values`, `k_cumdecay` |
| `ws, out_updated = split([w; q·e^G] @ state_prev)` | $W S\_{\text{in}}$ and $Q\_{\text{scaled}} S\_{\text{in}}$ (1.5, 1.6) | `k_cumdecay @ S`, `query @ S` |
| `u_ws = u - ws` | $\Delta = U - W S\_{\text{in}}$ (1.5) | `v_new` |
| `out_qk` (lower incl. diagonal) | $A$ (1.6) | `intra_chunk_attn` |
| `out = out_updated + out_qk @ u_ws` | $O = Q\_{\text{scaled}} S\_{\text{in}} + A\Delta$ (1.6) | `core_attn_out` |
| `state = state_prev·gating_last + (k·gating_backward)ᵀ @ u_ws` | $S\_{\text{out}} = e^{G\_C} S\_{\text{in}} + K\_{\text{scaled}}^\top \Delta$ (1.7) | `last_recurrent_state` |

> **Three differences from HF worth knowing**
>
> - **Explicit inverse.** HF calls `solve_triangular`. The kernel builds $(I+L)^{-1}$ with `invert_triangular_matrix` (blocked forward substitution), then does one matmul. Same math, but friendlier to the TPU's matmul unit.
> - **Fused matmuls.** $[BV \mid Z]$ are concatenated so $U$ and $W$ come out of one matmul, and $[W; Q\_{\text{scaled}}]$ are stacked so both multiply $S\_{\text{in}}$ in one matmul. The code comments explain why (better MXU use).
> - **One chunk per grid step.** HF computes $U, W$ for all chunks first, then loops. Here each grid step (tile) computes everything for its one chunk, and the state is handed to the next tile of the same request (see section 4).

> **Masking partial chunks.** A chunk may have fewer real tokens than chunk_size (e.g. D has 5 tokens with chunk 4 → the second chunk has 1 real token). Rows past `real_sizes` get $\beta = 0$ and $g = 0$, just like the padding in HF's code, so they change nothing.

## 4. Overall execution flow

<img
  src="/images/gdn/execution_flow.svg"
  width="860"
/>

*Both passes run the same `outer_kernel` / `inner_kernel` code. Only the `GDNConfig` (mode, tile shape) and the metadata differ.*

### What a "tile" is in each pass

The Pallas grid is `(num_tiles,)`, and each grid step (`p_id`) processes one tile. The metadata arrays (in SMEM) tell each tile which request and which rows it owns: `p_id_to_s_idx`, `p_id_to_r_base`, `p_id_to_r_size`, `p_id_is_first_tile`, `p_id_is_last_tile`.

<img
  src="/images/gdn/tiles.svg"
  width="860"
/>

*Using the example batch from section 1. Real chunk sizes are bigger (e.g. 64); 4 just keeps the picture small.*

## 5. File map and reading order

All files are in [`tokamax/_src/ops/causal_conv1d_gated_delta_rule/`](https://github.com/vanbasten23/tokamax/tree/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule).

| # | File | What it does |  |
|---|---|---|---|
| 1 | [reference.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/reference.py) | Plain-JAX ground truth (section 2) | read now |
| 2 | [wrapper.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/wrapper.py#L343) `fused_conv1d_gdn` | Entry point: setup + the two `pallas_call`s. Skim the "Step 1…7" comments | read now |
| 3 | [config.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/config.py#L61) | `GDNMode`, `GDNConfig`: chunk_size, seq_tile_size, use_recurrent | read now |
| 4 | [metadata.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/metadata.py) | Maps tiles → requests and rows (the tile pictures above) | read now |
| 5 | [wrapper.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/wrapper.py#L32) `inner_kernel`, `outer_kernel` | Per-tile orchestration (steps a–e) | read now |
| 6 | [compute_gdn.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_gdn.py) | `recurrent_gdn`, `chunked_gdn`, `invert_triangular_matrix` (section 3) | read now |
| 7 | [compute_conv1d.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_conv1d.py) | Causal conv1d on one tile + new conv states | read now |
|  | [pallas_mosaic_tpu.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/pallas_mosaic_tpu.py), [api.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/api.py), [base.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/base.py) | tokamax Op wrappers: the Pallas one calls `fused_conv1d_gdn`, the base one calls the reference | skim |
|  | [vmem_ldst.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/vmem_ldst.py) | Loads data from VMEM in "compact" or "large" layout; picks the previous state | later |
|  | [memory_ref.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/memory_ref.py) | Buffers and DMA details (how state slots are fetched by index), metadata packing | later |
|  | [tiling.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/tiling.py) | Picks tile sizes so everything fits in VMEM | later |
|  | [compute_kda.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/compute_kda.py) | Kimi Delta Attention variant (per-channel gate) sharing this kernel | later |
|  | [gdn_attention_test.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/gdn_attention_test.py), [arg_specs.py](https://github.com/vanbasten23/tokamax/blob/42acbdcf6df99ab906fac2d096cb44df91673b7e/tokamax/_src/ops/causal_conv1d_gated_delta_rule/arg_specs.py) | Kernel-vs-reference tests and example input shapes | later |

> **Tip:** read `chunked_gdn_per_seq` with your blog's section 1.8 table open next to it. Most lines match a row in the section 3 table above.

## 6. Glossary

| Term | Meaning |
|---|---|
| tile / `p_id` | One step of the Pallas grid. `p_id` is its index. Each tile handles some rows of `qkv` |
| `BATCHED` / `PER_SEQ` | The two passes: many decode requests per tile vs. one chunk of one prefill request per tile |
| `seq_tile_size` / `chunk_size` | Requests per tile / tokens per request per tile. BATCHED: (many, 1). PER_SEQ: (1, tile) |
| `real_sizes` / `r_size` | How many rows in this tile are real tokens (the rest are masked) |
| first / last tile | A request's state is read from HBM on its first tile and written on its last |
| carry scratch | VMEM buffer passing conv and recurrent state from one tile to the next tile of the same request |
| HBM / VMEM / SMEM | HBM: big off-chip memory (inputs, outputs, state pool). VMEM: on-chip vector memory where compute happens. SMEM: small on-chip scalar memory (the metadata arrays) |
| compact vs large layout | Two ways to arrange data in registers. Compact keeps one token row per register (good for conv1d sliding and per-token recurrence). Large is the usual 2D layout for matmuls (used by the chunked path). See the comments in `inner_kernel` |
| unified pool (`is_shared`) | Conv and recurrent states stored together in one tensor, instead of a (conv, recurrent) tuple |
| window / `num_spec_tokens` | Speculative decoding: verify several draft tokens and keep the state after each one. Forces the recurrent path |
| KDA | Kimi Delta Attention, a variant with a per-channel gate. Selected with `attention_mode`; ignore it for Qwen 3.5 |
