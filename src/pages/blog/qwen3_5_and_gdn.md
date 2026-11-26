---
layout: ../../layouts/Layout.astro
title: "Qwen 3.5 and GDN explained"
description: "An intuitive explanation of the qwen 3.5 and GDN Pallas kernel"
pubDate: 2026-11-07
---

# Understand Qwen 3.5 and GDN (Gated DeltaNet)

- checkpoint [config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json?utm_source=chatgpt.com)
- [configuration_qwen3_5_moe.py](https://github.com/huggingface/transformers/blob/e20e0787c9863f4b78781e603adfe6648415a854/src/transformers/models/qwen3_5_moe/configuration_qwen3_5_moe.py)
- [modeling_qwen3_5_moe.py](https://github.com/huggingface/transformers/blob/e20e0787c9863f4b78781e603adfe6648415a854/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)

# Decoder layer

## Overall forward computation

Overall forward computation: [Qwen3_5MoeDecoderLayer](https://github.com/huggingface/transformers/blob/e20e0787c9863f4b78781e603adfe6648415a854/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L934-L992)

```
class Qwen3_5MoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen3_5MoeTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.block_type = config.layer_types[layer_idx]
        if self.block_type == "linear_attention":
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(config, layer_idx)
        elif self.block_type == "full_attention":
            self.self_attn = Qwen3_5MoeAttention(config, layer_idx)
        self.mlp = Qwen3_5MoeSparseMoeBlock(config)
        self.input_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3_5MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Token Mixer
        if self.block_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states=hidden_states,
                cache_params=past_key_values,
                attention_mask=attention_mask,
                **kwargs,
            )
        elif self.block_type == "full_attention":
            # Self Attention
            hidden_states, _ = self.self_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        # For the MoE layers, we need to unpack
        if isinstance(hidden_states, tuple):
            hidden_states, _ = hidden_states
        hidden_states = residual + hidden_states

        return hidden_states
```


## Q/K/V, Conv1D, recurrent state, gates

[Qwen3_5MoeGatedDeltaNet](https://github.com/huggingface/transformers/blob/e20e0787c9863f4b78781e603adfe6648415a854/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L491-L654)

Qwen3_5MoeGatedDeltaNet.forward with annotations. There are 5 stages:
1. Linear projections (Generate Q, K, V, output gate z, update gate b, decay gate a)
2. Causal Conv1D + SiLU (Mix neighboring tokens in QKV)
3. Gated Delta Rule (Read/write recurrent state with Q, K, V, β, g)
4. Gated RMSNorm (Normalize the GDN output and apply gate z)
5. Output projection ([B, T, 4096])
```
@force_accelerate_hooks("conv1d")
def forward(
    self,
    hidden_states: torch.Tensor,     # [B,T,H] = [B,T,4096]
    cache_params: Cache | None = None,
    attention_mask: torch.Tensor | None = None,  # typically [B,T] for GDN padding mask
    **kwargs: Unpack[TransformersKwargs],
):
    # Part A — Input and cache
    # Zero out padded tokens, if any; the shape is unchanged.
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)  # [B,T,4096]

    batch_size, seq_len, _ = hidden_states.shape  # B, T, H=4096

    # Load TWO kinds of persistent per-layer state, when available.
    if cache_params is not None:
        conv_state = cache_params.get_conv_state(self.layer_idx, state_idx=0)
        # conv_state: [B,C,W-1] = [B,12288,3], if already initialized
        recurrent_state = cache_params.get_recurrent_state(self.layer_idx, state_idx=0)
        # recurrent_state: [B,Nv,Dk,Dv] = [B,64,128,128], if initialized
    else:
        conv_state, recurrent_state = None, None

    # Part B — Four linear projections
    # Four independent projections from the same hidden_states.
    mixed_qkv = self.in_proj_qkv(hidden_states)  # [B,T,2*Kdim+Vdim] = [B,T,12288]
    mixed_qkv = mixed_qkv.transpose(1, 2)       # [B,12288,T] (Conv1D channel-first)

    z = self.in_proj_z(hidden_states)            # [B,T,Vdim] = [B,T,8192], produces the output gate.
    z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)  # [B,T,Nv,Dv]=[B,T,64,128]

    b = self.in_proj_b(hidden_states)            # [B,T,Nv] = [B,T,64] (write gate logits). Produces the delta-rule write gate.
    a = self.in_proj_a(hidden_states)            # [B,T,Nv] = [B,T,64] (decay gate logits). Produces the decay/forget gate.

    # Part C — Causal Conv1D
    # DECODE CONV PATH: one token, existing conv cache, not recording past.
    if conv_state is not None and seq_len == 1 and not cache_params.is_recording_past(self.layer_idx):
        mixed_qkv = causal_conv1d_update(
            mixed_qkv,                      # [B,12288,1]
            conv_state,                     # [B,12288,3]; mutated to hold newest history
            self.conv1d.weight.squeeze(1), # [C,W] = [12288,4]; depthwise weights
            self.conv1d.bias,              # None (bias=False)
            self.activation,               # 'silu'
        )  # [B,12288,1]
    else:
        # PREFILL / GENERAL CONV PATH: cache update may prepend W-1 past tokens.
        if cache_params is not None:
            mixed_qkv = cache_params.update_conv_state(
                mixed_qkv, self.layer_idx, conv_kernel_size=self.conv_kernel_size
            )  # typically [B,12288,T+3] when prior history is prepended;
               # confirm exact behavior in the cache implementation.

        mixed_qkv = causal_conv1d_fn(
            mixed_qkv,                      # [B,12288,L], L=T or possibly T+3
            self.conv1d.weight.squeeze(1), # [12288,4]
            self.conv1d.bias,              # None
            activation=self.activation,    # 'silu'
            **kwargs,
        )  # [B,12288,L] for causal Conv1D helper

        # Keep only the T outputs corresponding to current tokens.
        if cache_params is not None:
            mixed_qkv = mixed_qkv[:, :, -seq_len:]  # [B,12288,T]

    # Part D — Split Q, K, V
    mixed_qkv = mixed_qkv.transpose(1, 2)  # [B,T,12288]
    query, key, value = torch.split(
        mixed_qkv,               # [B,T,12288]
        [self.key_dim,           # 2048
         self.key_dim,           # 2048
         self.value_dim],        # 8192
        dim=-1,
    )  # query [B,T,2048], key [B,T,2048], value [B,T,8192]

    # Notice how this differs from standard GQA: Qwen's GDN uses fewer 
    # Q/K heads than value heads. The GDN helper expands the Q/K head
    # mapping logically to match the 64 V heads.
    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim) # [B,T,16,128], 16 is the num_q_heads
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)     # [B,T,16,128], 16 is the num_k_heads
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim) # [B,T,64,128], 64 is the num_v_heads

    # Part E — Compute update and decay gates.
    # - `beta` determines how strongly the state is updated.
    # - `g` determines forgetting.
    # Gate controlling write/correction amount for each V head.
    beta = b.sigmoid()  # [B,T,64], values in (0,1)

    # g is LOG decay; exp(g) is a per-head forget multiplier in (0,1].
    # A_log [64], dt_bias [64], a [B,T,64] -> broadcast result [B,T,64].
    g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)  # [B,T,64], float32

    # Part F — Execute the Gated Delta Rule
    # DECODE GDN: recurrent algorithm when past state exists and T=1.
    if recurrent_state is not None and seq_len == 1:
        core_attn_out, last_recurrent_state = torch_recurrent_gated_delta_rule(
            query,             # [B,1,16,128]
            key,               # [B,1,16,128]
            value,             # [B,1,64,128]
            g=g,               # [B,1,64]
            beta=beta,         # [B,1,64]
            initial_state=recurrent_state,  # [B,64,128,128]
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            **kwargs,
        )  # core_attn_out [B,1,64,128]; final state [B,64,128,128] (or None)
    else:
        # PREFILL GDN: chunk-wise algorithm, optionally with an initial state.
        core_attn_out, last_recurrent_state = torch_chunk_gated_delta_rule(
            query,             # [B,T,16,128]
            key,               # [B,T,16,128]
            value,             # [B,T,64,128]
            g=g,               # [B,T,64]
            beta=beta,         # [B,T,64]
            initial_state=recurrent_state,  # [B,64,128,128] or None
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            **kwargs,
        )  # core_attn_out [B,T,64,128]; final state [B,64,128,128] (or None)

    if cache_params is not None:
        cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)
        # Persist recurrent state for subsequent decode calls: [B,64,128,128]

    # Part G — Normalize, gate, and project
    # Gated RMSNorm is applied independently to each (token, V-head) vector.
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)  # [B*T*64,128]
    z = z.reshape(-1, self.head_v_dim)                          # [B*T*64,128]
    core_attn_out = self.norm(core_attn_out, z)                # [B*T*64,128]
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1) # [B,T,8192]

    output = self.out_proj(core_attn_out)  # [B,T,4096]
    return output                          # [B,T,4096]
```

Note:
1. Conv1D handles local context. Its cache only remembers the previous three inputs per channel.
2. GDN handles accumulated context. Its recurrent state has constant size regardless of sequence length.
3. Prefill and decode implement the same mathematics differently. Prefill exploits chunked matrix operations; decode updates the recurrent state token by token.


## torch_recurrent_gated_delta_rule

It is the decode algorithm. [Code](https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L423-L490)

### Math

#### 1.1 What is the recurrent state?

For each value head, Gated DeltaNet maintains a matrix:

$$
S_t \in \mathbb{R}^{D_k \times D_v}
$$

Where:
- $D_k$: Dimension of each key/query head.
- $D_v$: Dimension of each value head.

Therefore, the recurrent state for one sequence has shape:

$$
S_t \in \mathbb{R}^{\text{num\\_v\\_heads} \times D_k \times D_v}
$$

Think of this matrix as **memory that maps keys to values**.

Given a key $k$, the expression

$$
\hat{v} = S^\top k
$$

asks: Based on the memory accumulated so far, what value does this key predict?

Unlike a conventional KV cache, this memory has a fixed size independent of sequence length.

#### 1.2 The Five Equations

For one token and one head, let:

- $q_t, k_t \in \mathbb{R}^{D_k}$
- $v_t \in \mathbb{R}^{D_v}$
- $\beta_t \in (0,1)$: Update gate
- $g_t \leq 0$: Log-decay gate

##### Step 1: Forget old memory

<div>
$$
\widetilde{S}_t = e^{g_t} S_{t-1}
$$
</div>

Scale down the previous memory. A decay factor near 1 retains most of it; near 0 forgets most of it.

##### Step 2: Predict from memory

$$
\hat{v}_t = \widetilde{S}_t^\top k_t
$$

Look up what the existing memory associates with the current key.

##### Step 3: Compute prediction error

$$
\delta_t = \beta_t(v_t - \hat{v}_t)
$$

Write only the correction, scaled by the update gate.

##### Step 4: Update memory

$$
S_t = \widetilde{S}_t + k_t \delta_t^\top
$$

The outer product creates a rank-one matrix update.

##### Step 5: Read the output

$$
o_t = S_t^\top q_t
$$

Query the newly updated memory to produce the attention output.

**Note:** The implementation optionally L2-normalizes Q and K, and always scales Q by $1/\sqrt{D_k}$. The equations above assume these operations have already been applied.

#### 1.3 Three different states you need to distinguish

<img
  src="/images/qwen3_5_and_gdn/three_different_states.png"
  width="700"
/>

All three matrices have the same shape `[D_k,D_v]`, but different contents.

Only when `g_t=0`, meaning no decay, do we have:

$$
\widetilde S_t=S_{t-1}
$$

#### 1.4 Ordinary Linear Attention vs Delta Rule vs Gated Delta Rule

To understand the difference, temporarily ignore decay and assume `beta_t=1`.
Ordinary linear attention
$$
S_t = S_{t-1} + k_t v_t^\top
$$


Delta rule

$$
S_t=S_{t-1}+
k_t(v_t-S_{t-1}^\top k_t)^\top
$$

The delta rule first asks: What does my memory already know about this key? Then it updates the $S_t$ only the difference between what it knows and what it should know.

Now bring back the two gates. The full Gated Delta Rule is:
$$
S_t = \widetilde{S}_t +
\beta_t k_t(v_t - \widetilde{S}_t^\top k_t)^\top
$$

<img
  src="/images/qwen3_5_and_gdn/full_Gated_Delta_Rule_gates.png"
  width="700"
/>

#### 1.5 What about KV cache?

Gated DeltaNet stores the recurrent state instead of KV cache.

In conventional softmax attention, each new token's key and value are appended to the KV cache.

Gated DeltaNet compresses historical information into a fixed-size matrix:

<img
  src="/images/qwen3_5_and_gdn/gdn_historical_info.png"
  width="700"
/>

The recurrent state has shape: `[B, Nv, Dk, Dv]` and there is **no sequence-length dimension**.

### [Code](https://github.com/huggingface/transformers/blob/fc00b5b3c9f9306c55908bb546fa3b033a4bfb1d/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L423-L490)

```
@use_kernel_func_from_hub_with_fallback("fused_recurrent_gated_delta_rule", "fla")
def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,                   # [B, T, Nk, Dk] = [B, T, 16, 128]
    key: torch.Tensor,                     # [B, T, Nk, Dk] = [B, T, 16, 128]
    value: torch.Tensor,                   # [B, T, Nv, Dv] = [B, T, 64, 128]
    g: torch.Tensor,                       # [B, T, Nv]     = [B, T, 64] (log decay <= 0)
    beta: torch.Tensor,                    # [B, T, Nv]     = [B, T, 64] (write gate)
    initial_state: torch.Tensor | None = None, # [B, Nv, Dk, Dv] = [B, 64, 128, 128]
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes linear attention using the gated delta rule, by iterating over each token in the sequence dimension.
    Same args and return value as torch_chunk_gated_delta_rule, except for `chunk_size` because the sequence dim is not
    chunked."""
    initial_dtype = query.dtype               # Remember original dtype (e.g. BF16)
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape  # B, T, Nk=16, Dk=128
    num_v_heads, v_head_dim = value.shape[-2:]                      # Nv=64, Dv=128
    decay = g                                 # [B, T, Nv] log-decay, NOT exp(g) yet

    # One Q/K head is shared by 64/16=4 value heads in this checkpoint.
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)  # [B, T, Nv, Dk]
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)      # [B, T, Nv, Dk]

    # Move head before sequence; convert to FP32 for stable accumulation.
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # query/key: [B, Nv, T, Dk]; value: [B, Nv, T, Dv]
    # beta/decay: [B, Nv, T]; all five tensors are FP32.
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)  # [B, Nv, T, Dk], approximately unit-length
        key = l2norm(key, dim=-1, eps=1e-6)      # [B, Nv, T, Dk]

    query = query / (query.shape[-1] ** 0.5)     # [B, Nv, T, Dk], /sqrt(128)

    if initial_state is None:
        recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        # [B, Nv, Dk, Dv] = [B, 64, 128, 128]
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=value.dtype, device=value.device)
    else:
        last_recurrent_state = initial_state.to(value)  # [B, Nv, Dk, Dv], FP32
    core_attn_out = torch.zeros_like(value)             # [B, Nv, T, Dv], FP32

    for i in range(sequence_length):                    # Usually T=1 for decode
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        # q_t, k_t: [B, Nv, Dk]; v_t: [B, Nv, Dv]

        # Step 1: Forget old memory
        decay_t = decay[:, :, i].exp()[..., None, None]  # [B, Nv, 1, 1]
        last_recurrent_state = last_recurrent_state * decay_t  # [B, Nv, Dk, Dv]
        # S_bar = exp(g_t) * S_prev

        beta_t = beta[:, :, i].unsqueeze(-1)             # [B, Nv, 1]
        # Step 2: Predict from memory
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        # [B,Nv,Dk,Dv] * [B,Nv,Dk,1] -> sum over Dk -> [B,Nv,Dv]
        # kv_mem = S_bar^T @ k_t

        # Step 3: Compute prediction error
        delta = (v_t - kv_mem) * beta_t                  # [B, Nv, Dv]
        # delta = beta_t * (v_t - kv_mem)

        # Step 4: Update memory
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        # S = S_bar + outer(k_t, delta): [B,Nv,Dk,1] * [B,Nv,1,Dv]
        # resulting state: [B, Nv, Dk, Dv]

        # Step 5: Read the output
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
        # [B,Nv,Dk,Dv] * [B,Nv,Dk,1] -> sum Dk -> [B,Nv,Dv]
        # o_t = S_t^T @ q_t (after update, not before)

    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # [B, Nv, Dk, Dv] FP32, or None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    # [B, Nv, T, Dv] -> [B, T, Nv, Dv]; output dtype restored
    return core_attn_out, last_recurrent_state
    # return: ([B, T, 64, 128], [B, 64, 128, 128] or None)
```


## torch_chunk_gated_delta_rule

It is the prefill algorithm. [Code](https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L281-L422)

Key idea:
- The recurrent implementation processes tokens one by one.
- The chunked implementation processes groups of tokens (64 by default), using matrix multiplications.
- Both the recurrent implementation and the chunked implementation are mathematically equivalent.
- The tricky part is understanding how it replaces sequential updates with a triangular matrix solve.

### 1. The math

This section explains the math behind `torch_chunk_gated_delta_rule` in Qwen 3.5. It covers one head and one chunk at a time, because the batch and head dimensions are just extra copies of the same thing.

#### 1.1 The slow version: one token at a time

Think of $S$ (shape $D\_k \times D\_v$) as a **lookup table**. If you feed in a key $k$, it gives back a guessed value $S^\top k=\hat v$.

<figure style="text-align:center;margin:20px 0">
<img src="/images/qwen3_5_and_gdn/chunk_memory_lookup.svg" width="560" />
<figcaption style="color:#666;font-size:0.9em">The memory turns a key into a guessed value.</figcaption>
</figure>

For each token $t$, the model has $q\_t, k\_t, v\_t$, a **decay** $\alpha\_t = e^{g\_t} \in (0,1]$, and a **write strength** $\beta\_t \in (0,1)$. It runs 5 steps:

| Step | Math | In plain English |
|---|---|---|
| 1. Forget | $\widetilde S\_t = \alpha\_t S\_{t-1}$ | Shrink the old memory a little. |
| 2. Guess | $\hat v\_t = \widetilde S\_t^\top k\_t$ | Ask the memory what it thinks the value for $k\_t$ is. |
| 3. Error | $\delta\_t = \beta\_t (v\_t - \hat v\_t)$ | How wrong was the guess? Keep a fraction $\beta\_t$ of the error. |
| 4. Write | $S\_t = \widetilde S\_t + k\_t \delta\_t^\top$ | Fix the memory so that next time $k\_t$ gives a better answer. |
| 5. Read | $o\_t = S\_t^\top q\_t$ | Look up the query in the *updated* memory. That's the output. |

<div style="background:#f1f8ee;border-left:5px solid #5a9e4b;border-radius:8px;padding:12px 16px;margin:16px 0">The one thing to remember is that <b>$\delta_t$ is the thing we write</b>. It's not $v_t$, it's the <i>correction</i>: what the memory should say minus what it already says. Everything below is about computing all the $\delta$'s in a chunk at once.</div>

#### 1.2 Why the loop is slow

<figure style="text-align:center;margin:20px 0">
<img src="/images/qwen3_5_and_gdn/chunk_loop_vs_chunks.svg" width="700" />
<figcaption style="color:#666;font-size:0.9em">Same final answer. Far fewer sequential steps. With chunk size 64, a 4096-token prompt takes 64 steps instead of 4096.</figcaption>
</figure>

The question is **how to do 64 tokens' worth of the 5 steps without a loop**. It takes two ideas.

#### 1.3 Idea 1: "unroll" the memory

Let's say the memory going into the chunk is $S\_{\text{in}}$. To keep the numbers simple, assume every token has decay $\alpha = 0.5$. After 3 tokens, the memory is:

$$
S\_3 = \underbrace{0.5^3\\\, S\_{\text{in}}}\_{\text{old memory, shrunk 3 times}} + \underbrace{0.5^2\\\, k\_1\delta\_1^\top}\_{\text{token 1's write, shrunk 2 times}} + \underbrace{0.5\\\, k\_2\delta\_2^\top}\_{\text{token 2's write, shrunk once}} + \underbrace{k\_3\delta\_3^\top}\_{\text{token 3's write, fresh}}
$$

<figure style="text-align:center;margin:20px 0">
<img src="/images/qwen3_5_and_gdn/chunk_fading_writes.svg" width="520" />
</figure>

In general the decay differs per token, so we add up the logs. Let

$$G\_i = g\_1 + g\_2 + \dots + g\_i \qquad (\text{code: } \texttt{cum\\\_decay})$$

Then:

- $e^{G\_i}$ is how much the old memory $S\_{\text{in}}$ has faded by token $i$. In the example that's $0.5^i$.
- $d\_{ij} = e^{G\_i - G\_j}$ is how much token $j$'s write has faded by token $i$. In the example that's $0.5^{i-j}$. (Code: `pairwise_decay`, with the upper triangle set to 0 because future tokens can't affect the past.)

$$
\boxed{S\_i = e^{G\_i} S\_{\text{in}} + \sum\_{j \le i} d\_{ij}\\\, k\_j \delta\_j^\top}
$$

<div style="background:#f1f8ee;border-left:5px solid #5a9e4b;border-radius:8px;padding:12px 16px;margin:16px 0"><b>Memory at token $i$</b> = faded old memory + the sum of faded writes from this chunk.<br/>
This is great because nothing in it is a loop anymore. There's one problem: <b>we don't know the $\delta$'s yet.</b></div>

#### 1.4 Idea 2: the δ's are a lower-triangular system

Recall $\delta\_i = \beta\_i (v\_i - \widetilde S\_i^\top k\_i)$, where $\widetilde S\_i$ is the memory *just before* token $i$ writes. That's the same formula with $j \lt i$ instead of $j \le i$:

$$\widetilde S\_i = e^{G\_i} S\_{\text{in}} + \sum\_{j \lt i} d\_{ij}\\\, k\_j \delta\_j^\top$$

Plug it in:

$$
\delta\_i \\\;=\\\; \underbrace{\beta\_i v\_i}\_{\text{what I want}}
\\\;-\\\; \underbrace{\beta\_i e^{G\_i} S\_{\text{in}}^\top k\_i}\_{\text{what the old memory already says}}
\\\;-\\\; \sum\_{j \lt i} \underbrace{\beta\_i\\\, d\_{ij}\\\, (k\_i^\top k\_j)}\_{l\_{ij}}\\\, \delta\_j
$$

<div style="background:#f1f8ee;border-left:5px solid #5a9e4b;border-radius:8px;padding:12px 16px;margin:16px 0">In words: <b>my correction</b> = what I want − what the old memory already says − what the <b>earlier tokens in this chunk</b> already wrote.<br/>
$l_{ij}$ measures <b>how much token $j$'s write gets in token $i$'s way</b>. It's large if their keys point the same direction ($k_i^\top k_j$ big) and token $j$ was recent ($d_{ij}$ near 1).</div>

Call the first two terms $r\_i$ (they're known) (So, $R = BV - Z S_{\text{in}}$). For a chunk of 3 tokens:

$$
\begin{aligned}
\delta\_1 &= r\_1 \\\\
\delta\_2 &= r\_2 - l\_{21}\delta\_1 \\\\
\delta\_3 &= r\_3 - l\_{31}\delta\_1 - l\_{32}\delta\_2
\end{aligned}
$$

Solve from the top down: $\delta\_1$ first, then $\delta\_2$ (which needs $\delta\_1$), then $\delta\_3$. That's called **forward substitution**. Move the $\delta$'s to the left and write it as a matrix:

<figure style="text-align:center;margin:20px 0">
<img src="/images/qwen3_5_and_gdn/chunk_triangular_matrix.svg" width="458" />
</figure>

<p style="text-align:center;color:#666;font-size:.9em">Shown with chunk size 4. Blue = identity $I$, orange = $L$ (strictly lower triangular), grey = 0 (a token is never affected by future tokens).</p>

$$\boxed{(I + L)\\\,\Delta = R = BV - ZS_{\text{in}}}$$

Here $\Delta$ stacks the $\delta\_i^\top$ as rows ($C \times D\_v$). Solving a lower-triangular system is exactly what `torch.linalg.solve_triangular(..., upper=False, unitriangular=True)` does. `unitriangular=True` means "assume the diagonal is 1", which is the $I$.


#### 1.5 The bonus trick: split off the part that needs memory

Multiply both sides by $(I+L)^{-1}$:

$$
\Delta = \underbrace{(I+L)^{-1} BV}\_{U} \\\;-\\\; \underbrace{(I+L)^{-1} Z}\_{W}\\\; S\_{\text{in}}
\qquad\Longrightarrow\qquad
\boxed{\Delta = U - W S\_{\text{in}}}
$$

Now look at what $L$, $B$, $V$, $Z$ depend on: only this chunk's own $k, v, \beta, g$. **None of them depend on $S\_{\text{in}}$.**

<div style="background:#f1f8ee;border-left:5px solid #5a9e4b;border-radius:8px;padding:12px 16px;margin:16px 0">So $U$ and $W$ can be computed <b>for all chunks at the same time, before the loop</b>. The expensive triangular solve happens once, in parallel. The sequential loop only has to compute $\Delta = U - W S_{\text{in}}$, which is a single matrix multiply.</div>

<figure style="text-align:center;margin:20px 0">
<img src="/images/qwen3_5_and_gdn/chunk_two_phases.svg" width="720" />
<figcaption style="color:#666;font-size:0.9em">Steps C–E of the code are Phase 1. Step H (the <code>for i in range(num_chunks)</code> loop) is Phase 2.</figcaption>
</figure>

<div style="background:#fff6e6;border-left:5px solid #e0a030;border-radius:8px;padding:12px 16px;margin:16px 0">
<code>new_values = solve_triangular(ut_system, v_beta)</code> → $U = (I+L)^{-1} BV$<br/>
<code>k_cumdecay = solve_triangular(ut_system, decayed_k_beta)</code> → $W = (I+L)^{-1} Z$<br/>
<code>v_new = new_values[:,:,i] - k_cumdecay[:,:,i] @ last_recurrent_state</code> → $\Delta = U - W S_{\text{in}}$
</div>

#### 1.6 Outputs of the chunk

The output is $o\_i = S\_i^\top q\_i$. Plug in the unrolled memory from section 1.3. This uses $j \le i$ because a token reads *after* its own write:

$$
o\_i = \underbrace{e^{G\_i}\\\, S\_{\text{in}}^\top q\_i}\_{\text{read the old memory}}
\\\;+\\\; \underbrace{\sum\_{j \le i} d\_{ij}\\\,(q\_i^\top k\_j)\\\, \delta\_j}\_{\text{read this chunk's fresh writes}}
$$

Stack all tokens as rows and it becomes two matrix multiplies:

$$
\boxed{O = Q\_{\text{scaled}}\\\, S\_{\text{in}} + A\\\,\Delta}
\qquad
(Q\_{\text{scaled}})\_i = e^{G\_i} q\_i^\top,\quad
A\_{ij} = \begin{cases} (q\_i^\top k\_j)\\\, d\_{ij} & j \le i \\\\ 0 & j \gt i \end{cases}
$$

$A$ is like a causal attention matrix, minus the softmax, plus decay. It's lower triangular *including* the diagonal.

<div style="background:#fff6e6;border-left:5px solid #e0a030;border-radius:8px;padding:12px 16px;margin:16px 0">
<code>query = query * cum_decay.exp()</code> → $Q_{\text{scaled}}$<br/>
<code>intra_chunk_attn = (query @ key.T) * pairwise_decay</code> → $A$ (computed before $Q$ is scaled)<br/>
<code>core_attn_out = query @ S + intra_chunk_attn @ v_new</code> → $O = Q_{\text{scaled}} S_{\text{in}} + A\Delta$
</div>

#### 1.7 Memory to hand to the next chunk

This is the unrolled formula from section 1.3 at the last token $C$ of the chunk:

$$
S\_{\text{out}} = e^{G\_C} S\_{\text{in}} + \sum\_{j=1}^{C} e^{G\_C - G\_j}\\\, k\_j \delta\_j^\top
\\\;=\\\; \boxed{e^{G\_C} S\_{\text{in}} + K\_{\text{scaled}}^\top \Delta}
\qquad (K\_{\text{scaled}})\_j = e^{G\_C - G\_j} k\_j^\top
$$

<div style="background:#fff6e6;border-left:5px solid #e0a030;border-radius:8px;padding:12px 16px;margin:16px 0">
<code>chunk_decay = cum_decay[..., -1].exp()</code> → $e^{G_C}$<br/>
<code>key = key * (cum_decay[..., -1:] - cum_decay).exp()</code> → $K_{\text{scaled}}$<br/>
<code>S = S * chunk_decay + key.T @ v_new</code> → $S_{\text{out}}$
</div>

#### 1.8 The whole algorithm on one screen

```
For every chunk, IN PARALLEL (doesn't need memory):
    G      = cumsum(g)                              # how much decay so far
    d_ij   = exp(G_i - G_j) for j ≤ i, else 0       # fading between tokens
    L_ij   = β_i (k_i·k_j) d_ij   for j < i         # "token j gets in token i's way"
    A_ij   = (q_i·k_j) d_ij       for j ≤ i         # causal attention-ish matrix
    U      = solve (I+L) U = β·V                    # corrections if memory were empty
    W      = solve (I+L) W = β·e^G·K                # how the memory changes the corrections

S = initial_state (or zeros)
For each chunk, IN ORDER:
    Δ   = U - W @ S                                 # the real corrections δ
    O   = (e^G · Q) @ S + A @ Δ                     # outputs: old memory + fresh writes
    S   = e^{G_C} · S + (e^{G_C - G} · K)ᵀ @ Δ      # memory for the next chunk
```

| Math | Code variable | Shape (one head, one chunk) | Meaning |
|---|---|---|---|
| $G\_i$ | `cum_decay` | $C$ | total log-decay up to token $i$ |
| $d\_{ij}$ | `pairwise_decay` | $C\times C$ | how much $j$'s write faded by $i$ |
| $BV$ | `v_beta` | $C\times D\_v$ | rows $\beta\_i v\_i$ |
| $L$ | `ut_system` | $C\times C$ | overlap between writes (only the strictly lower part is used) |
| $A$ | `intra_chunk_attn` | $C\times C$ | causal $q$–$k$ scores with decay |
| $Z$ | `decayed_k_beta` | $C\times D\_k$ | rows $\beta\_i e^{G\_i} k\_i$ |
| $U$ | `new_values` | $C\times D\_v$ | corrections, ignoring the old memory |
| $W$ | `k_cumdecay` | $C\times D\_k$ | how the old memory adjusts the corrections |
| $\Delta$ | `v_new` | $C\times D\_v$ | the real corrections $\delta\_i$ (what gets written) |
| $S\_{\text{in}}, S\_{\text{out}}$ | `last_recurrent_state` | $D\_k\times D\_v$ | the memory |



### The code.

On a high level, it does a few steps:

- A. Prepare heads, precision, and padding
- B. Build chunks
- C. Build the causal decay matrix
- D. Construct the two key matrices
- E. Solve the triangular system
- F. Initialize the incoming recurrent state
- G. Prepare the three decay-scaled tensors
- H. Sequential scan over chunks
- I. Restore the original output layout

```
def torch_chunk_gated_delta_rule(
    query: torch.Tensor,               # [B, T, Nk, Dk]
    key: torch.Tensor,                 # [B, T, Nk, Dk]
    value: torch.Tensor,               # [B, T, Nv, Dv]
    g: torch.Tensor,                   # [B, T, Nv] log decay, g<=0
    beta: torch.Tensor,                # [B, T, Nv] update gate
    chunk_size: int = 64,             # C
    initial_state: torch.Tensor | None = None,  # [B, Nv, Dk, Dv] or None
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Computes the gated delta rule, by chunking along the sequence dimension.
    Args:
        query: Query tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        key: Key tensor of shape [batch_size, sequence_length, num_k_heads, k_head_dim]
        value: Value tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]. num_v_heads can be equal
            to num_k_heads, same for v_head_dim and k_head_dim.
        g: Decay (in log space) tensor of shape [batch_size, sequence_length, num_v_heads]: the recurrent state is
            multiplied by exp(g) at each step, so entries must be <= 0.
        beta: Beta tensor of shape [batch_size, sequence_length, num_v_heads]
        chunk_size: Size of the chunks along the sequence dimension.
        initial_state: The recurrent state, an optional tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
        output_final_state: Whether to output the new recurrent state along with the output.
        use_qk_l2norm_in_kernel: If this flag is set to True, query and key vectors are L2-normalized.
    Returns:
        - The output tensor of shape [batch_size, sequence_length, num_v_heads, v_head_dim]
        - Either None or the new recurrent state tensor of shape [batch_size, num_v_heads, k_head_dim, v_head_dim]
    """
    # Step A: Prepare heads, precision, and padding
    initial_dtype = query.dtype
    batch_size, sequence_length, num_k_heads, k_head_dim = key.shape  # B,T,16,128
    num_v_heads, v_head_dim = value.shape[-2:]  # 64,128
    recurrent_state_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)  # [B,Nv,Dk,Dv]
    padded_output_shape = (batch_size, num_v_heads, -1, v_head_dim)  # [B,Nv,P,Dv]
    decay = g  # [B,T,Nv], log space; name required by FLA API

    # Since there are 16 Q/K heads and 64 V heads, each Q/K head is repeated four times.
    # Expand Nk Q/K heads to Nv logical heads: Nv/Nk copies per Q/K head.
    if num_k_heads != num_v_heads:
        query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)  # [B,T,Nv,Dv]
        key = key.repeat_interleave(num_v_heads // num_k_heads, dim=2)      # [B,T,Nv,Dv]

    # Permute token/head axes and cast to FP32 (including beta and decay).
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, decay)
    ]
    # query,key,value: [B,Nv,T,Dv]; beta,decay: [B,Nv,T]
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)  # [B,Nv,T,Dv]
        key = l2norm(key, dim=-1, eps=1e-6)      # [B,Nv,T,Dv]
    scaling = query.shape[-1] ** -0.5            # scalar = 1 / sqrt(Dk)
    query = query * scaling                      # [B,Nv,T,Dv]

    # Zero-pad only the token dimension to an integer number of chunks.
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size  # P - T
    query, key, value = (F.pad(x, (0, 0, 0, pad_size)) for x in (query, key, value))
    # query,key: [B,Nv,P,Dk]; value: [B,Nv,P,Dv]
    beta, decay = (F.pad(x, (0, pad_size)) for x in (beta, decay))
    # beta,decay: [B,Nv,P]; padded beta=0, padded log-decay=0

    total_sequence_length = sequence_length + pad_size  # P
    num_chunks = total_sequence_length // chunk_size    # N

    # Step B: Build chunks
    v_beta = value * beta.unsqueeze(-1)  # [B,Nv,P,Dv]; row i = beta_i * v_i
    k_beta = key * beta.unsqueeze(-1)    # [B,Nv,P,Dv]; row i = beta_i * k_i
    # Both v_beta and k_beta are needed in the triangular system.

    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, k_beta, v_beta)
    ]
    # query,key,k_beta: [B,Nv,N,C,Dk]; v_beta: [B,Nv,N,C,Dv]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    # decay: [B,Nv,N,C]
    # where C is the chunk_size.
    # Now the tensor has a separate dimension for chunk index and token index inside the chunk.

    # Step C: Build the causal decay matrix
    strictly_upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    # [C,C], True when column j > row i (future tokens)

    cum_decay = decay.cumsum(dim=3)  # [B,Nv,N,C], G_i = sum_{r<=i} g_r

    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    # [B,Nv,N,C,C]; (i,j) = G_i - G_j
    pairwise_decay = pairwise_decay.masked_fill(strictly_upper_mask, float("-inf"))
    # Future positions j>i become -inf before exp.
    pairwise_decay = pairwise_decay.exp()
    # [B,Nv,N,C,C]; lower-triangular exp(G_i-G_j), upper=0
    # Entry (i, j) becomes: exp(G_i - G_j) for j <= i and zero otherwise.


    # Step D: Construct the two key matrices
    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    # [B,Nv,N,C,C]; L_ij = beta_i*(k_i dot k_j)*exp(G_i-G_j), j<=i
    # solve_triangular(..., unitriangular=True) treats the diagonal as exactly 1.
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    # [B,Nv,N,C,C]; A_ij = (q_i dot k_j)*exp(G_i-G_j), j<=i
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    # [B,Nv,N,C,Dk]; row i = beta_i*exp(G_i)*k_i
    # These three statements are the heart of the first phase.
    # - `ut_system` means: Coefficients for solving the dependencies between delta updates.
    # - `intra_chunk_attn` means: Causal QK interaction matrix inside the chunk.
    # - `decayed_k_beta` means: Coefficients describing how the incoming state affects the delta updates.


    # Step E: Solve the triangular system
    if not is_torchdynamo_exporting():
        new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
        # [B,Nv,N,C,Dv]; U = (I+strict_lower(L))^{-1} (beta V)
        k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
        # [B,Nv,N,C,Dk]; Z = (I+strict_lower(L))^{-1} (beta*exp(G)*K)
    else:
        # The else branch manually builds the triangular inverse using forward
        # substitution for export environments where the solver is unsupported.
        # It computes the same algebraic transformation as the `if` branch.
        ut_system = -ut_system.tril(-1)  # [B,Nv,N,C,C], strictly lower, negated
        for i in range(1, chunk_size):
            row = ut_system[..., i, :i].clone()  # [B,Nv,N,i]
            sub = ut_system[..., :i, :i].clone()  # [B,Nv,N,i,i]
            ut_system[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
            # Construct the strictly lower portion of inverse(I+L) via forward substitution.
        ut_system = ut_system + torch.eye(chunk_size, dtype=ut_system.dtype, device=ut_system.device)
        # [B,Nv,N,C,C] now represents inverse(I+strict_lower(L)).
        new_values, k_cumdecay = ut_system @ v_beta, ut_system @ decayed_k_beta
        # new_values: [B,Nv,N,C,Dv]; k_cumdecay: [B,Nv,N,C,Dk]
    # At this point, the expensive within-chunk dependency analysis has already
    # been performed.


    # Step F: Initialize the incoming recurrent state
    if initial_state is None:
        last_recurrent_state = torch.zeros(recurrent_state_shape, dtype=new_values.dtype, device=new_values.device)
    else:
        last_recurrent_state = initial_state.to(new_values)
    # The recurrent state is either initialized to zeros or loaded from the 
    # caller's previous state.
    # last_recurrent_state: [B,Nv,Dk,Dv], FP32
    core_attn_out = torch.zeros_like(new_values)
    # [B,Nv,N,C,Dv], FP32
    # core_attn_out holds every token's output, grouped into chunks.


    # Step G: Prepare the three decay-scaled tensors.
    query = query * cum_decay.exp().unsqueeze(-1)
    # [B,Nv,N,C,Dk]; row i: q_i*exp(G_i), for reading S_in
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    # [B,Nv,N,C,Dk]; row i: k_i*exp(G_C-G_i), for updating S_out
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    # [B,Nv,N,1,1], exp(G_C) decay of the entire chunk
    # Each of query, key, and chunk_decay has a different scaling and purpose:
    # - query, scaled by exp(G_i), is intended to read the incoming state.
    # - key, scaled by exp(G_C-G_i), is intended to update the outgoing state.
    # - chunk-decay, scaled by exp(G_C), is intended to decay the incoming state across the entire chunk.
    # Why different scalings? 
    # The incoming state is older than all tokens in the chunk, but each
    # token's update needs to be decayed only over the remaining tokens
    # before the chunk ends.

    # Step H: Sequential scan over chunks
    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ last_recurrent_state
        # [B,Nv,C,Dv] - ([B,Nv,C,Dk] @ [B,Nv,Dk,Dv]) -> [B,Nv,C,Dv]
        # Corrected token values account for prior state and earlier tokens in the chunk.
        inter_chunk_attn = query[:, :, i] @ last_recurrent_state
        # [B,Nv,C,Dk] @ [B,Nv,Dk,Dv] -> [B,Nv,C,Dv]
        core_attn_out[:, :, i] = inter_chunk_attn + intra_chunk_attn[:, :, i] @ v_new
        # [B,Nv,C,Dv] + ([B,Nv,C,C] @ [B,Nv,C,Dv]) -> [B,Nv,C,Dv]
        last_recurrent_state = last_recurrent_state * chunk_decay[:, :, i] + key[:, :, i].transpose(-1, -2) @ v_new
        # [B,Nv,Dk,Dv] * [B,Nv,1,1] + ([B,Nv,Dk,C] @ [B,Nv,C,Dv])
        # -> [B,Nv,Dk,Dv], state after chunk i
    # Each iteration does four things:
    # 1. v_new: Calculate all corrected value updates for this chunk, accounting for the incoming state.
    # 2. inter_chunk_attn: Read information from before the chunk.
    # 3. core_attn_out: Add within-chunk and previous-state contributions to produce the outputs.
    # 4. last_recurrent_state: Update the state once for the entire chunk.
    # The loop is sequential across chunks, but its matrix operations process many tokens together.


    # Step I. Restore the original output layout
    # The final steps flatten the chunk dimension, remove padding, restore the
    # original tensor layout and dtype, and optionally return the recurrent
    # state for subsequent calls.
    last_recurrent_state = None if not output_final_state else last_recurrent_state
    # [B,Nv,Dk,Dv] or None
    core_attn_out = core_attn_out.reshape(padded_output_shape)
    # [B,Nv,P,Dv]; flatten N and C
    core_attn_out = core_attn_out[:, :, :sequence_length]
    # [B,Nv,T,Dv]; remove padding
    core_attn_out = core_attn_out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    # [B,T,Nv,Dv], original input dtype
    return core_attn_out, last_recurrent_state
```

### Why do we need torch.linalg.solve_triangular

Remember we have

$$
\boxed{
\delta_i=
\beta_i v_i
-\beta_i e^{G_i}S_{\mathrm{in}}^\top k_i
-\sum_{j<i}\beta_i d_{ij}(k_i^\top k_j)\delta_j
}
$$

Consider a chunk with just three tokens. Define:

$$l_{ij} = \beta_i d_{ij} (k_i^\top k_j)$$

and

$$r_i = \beta_i(v_i - e^{G_i} S_{\text{in}}^\top k_i)$$

Then our equation becomes:

$$\delta_i = r_i - \sum_{j<i} l_{ij} \delta_j$$

Expand it for the three tokens:

$$\begin{aligned}
\delta_1 &= r_1 \\\\
\delta_2 &= r_2 - l_{21}\delta_1 \\\\
\delta_3 &= r_3 - l_{31}\delta_1 - l_{32}\delta_2
\end{aligned}$$

Move all the unknown $\delta$ terms to the left:

$$\begin{aligned}
\delta_1 &= r_1 \\\\
l_{21}\delta_1 + \delta_2 &= r_2 \\\\
l_{31}\delta_1 + l_{32}\delta_2 + \delta_3 &= r_3
\end{aligned}$$

Now write it as a matrix equation:

$$
\underbrace{\begin{bmatrix} 1 & 0 & 0 \\\\ l_{21} & 1 & 0 \\\\ l_{31} & l_{32} & 1 \end{bmatrix}}\_{I + L} \underbrace{\begin{bmatrix} \delta_1^\top \\\\ \delta_2^\top \\\\ \delta_3^\top \end{bmatrix}}\_{\Delta} = \underbrace{\begin{bmatrix} r_1^\top \\\\ r_2^\top \\\\ r_3^\top \end{bmatrix}}\_{R}
$$

Or simply:

$$(I + L)\Delta = R$$

Therefore:

$$\boxed{\Delta = (I + L)^{-1}R}$$

This is precisely why the chunked implementation uses:

```
torch.linalg.solve_triangular(
    ut_system,
    ...,
    upper=False,
    unitriangular=True,
)
```

## Qwen3_5MoeSparseMoeBlock

The routing and expert computation. [Code](https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L832-L912)

```
Symbol	Meaning
M       Number of tokens, with batch and sequence flattened
H       Hidden dimension
E       Total number of routed experts
top-k   Number of selected experts per token
I       Intermediate dimension of each expert
Ne      Number of tokens assigned to the current expert
```

```
class Qwen3_5MoeExperts(nn.Module):
    """Collection of expert weights stored as 3D tensors."""

    def __init__(self, config):
        ...

    def forward(
        self,
        hidden_states: torch.Tensor,  # [M, H]
        top_k_index: torch.Tensor,  # [M, top_k]
        top_k_weights: torch.Tensor,  # [M, top_k]
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)  # [M, H]
        with torch.no_grad():
            # top_k_index: [M, top_k]
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            # expert_mask: [M, top_k, E+1]
            # Here in `expert_mask[t]` (shape: [top_k, E+1]),
            # every row contains exactly one nonzero.
            expert_mask = expert_mask.permute(2, 1, 0) # [E+1, top_k, M]
            # expert_mask[e]  # [K, M] tell us which tokens selected expert `e`,
            # and in which `top-K` slot.
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
            # `expert_mask.sum(dim=(-1, -2))` can be `[2, 1, 2, 1, 0]`, meaning 
            # Expert 0 was selected twice, Expert 1 was selected once...
            # `expert_hit` will then be `[[0], [1], [2], [3]]`
            # Why do this? So the function skips experts that no token selected.

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts: # Skips the sentinel ID E, which is not a real expert.
                continue
            # expert_mask[expert_idx]  # [top_k, M]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            # top_k_pos: [Ne], token_idx: [Ne]
            current_state = hidden_states[token_idx]  # [Ne, H]
            gate, up = nn.functional.linear(current_state, self.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up  # [Ne, I]
            current_hidden_states = nn.functional.linear(current_hidden_states, self.down_proj[expert_idx])  # [Ne, H]
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            # pytorch's index_add_(dim, index, source,)
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states
```

## Qwen3_5MoeTextModel.forward

The layer loop, masks, cache management. [Code](https://github.com/huggingface/transformers/blob/109a7d19bf667168837f32929e00b791e195d14d/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py#L1310-L1380)

| Symbol  | Meaning                                      |
|---------|----------------------------------------------|
| `B`     | Batch size                                   |
| `T`     | Number of tokens in the current forward call |
| `H`     | Hidden dimension                             |
| `L`     | Number of decoder layers                     |
| `V`     | Vocabulary size                              |
| `Tpast` | Number of previously processed tokens        |
| `Drope` | Rotary embedding dimension                   |

```
class Qwen3_5MoeTextModel(Qwen3_5MoePreTrainedModel):
    config: Qwen3_5MoeTextConfig

    def __init__(self, config: Qwen3_5MoeTextConfig):
        ...

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # For multimodal inference, the caller may already have constructed
        # inputs_embeds containing text and visual representations. If so,
        # this lookup is skipped.
        if inputs_embeds is None:
            # self.embed_tokens.weight  # [V, H]
            # input_ids: [B, T]
            inputs_embeds = self.embed_tokens(input_ids)  # [B, T, H]

        # This is especially important for decode:
        # - Full-attention layers cache historical keys and values.
        # - Gated DeltaNet layers cache recurrent states and convolution states.
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        # the hard coded `4` is for text, temporal, height and width.
        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.view(1, 1, -1).expand(4, inputs_embeds.shape[0], -1)  # [4, B, T]
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(4, position_ids.shape[0], -1)  # [4, B, T]

        if position_ids.ndim == 3 and position_ids.shape[0] == 4:
            text_position_ids = position_ids[0]
            position_ids = position_ids[1:]
        else:
            text_position_ids = None

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            # Prepare mask arguments
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": text_position_ids,
            }
            # Create the masks
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attention_mask(**mask_kwargs),
            }

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        # Conceptually, position_embeddings has (cos, sin)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states = decoder_layer(
                hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_ids=text_position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)

        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states, # Final token representations, shape [B,T,H]
            past_key_values=past_key_values, # Cache containing the updated per-layer state, if caching is enabled
        )
```
