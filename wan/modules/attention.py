# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import os
import warnings

import torch

try:
    import xformers.ops as xops
    XFORMERS_AVAILABLE = True
except Exception:
    XFORMERS_AVAILABLE = False

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    import sageattention  # noqa: F401
    SAGE_ATTN_AVAILABLE = True
except Exception:
    SAGE_ATTN_AVAILABLE = False

__all__ = [
    'flash_attention',
    'attention',
]

_ATTENTION_BACKENDS = {'auto', 'flash', 'xformers', 'math', 'sage'}
_WARNED_MESSAGES = set()


def _warn_once(msg):
    if msg in _WARNED_MESSAGES:
        return
    _WARNED_MESSAGES.add(msg)
    warnings.warn(msg)


def _resolve_attention_backend():
    backend = os.getenv('WAN_ATTENTION_BACKEND', 'auto').lower()
    if backend not in _ATTENTION_BACKENDS:
        warnings.warn(
            f'Unknown WAN_ATTENTION_BACKEND={backend!r}. Falling back to "auto".'
        )
        backend = 'auto'
    return backend


def _sdpa_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    dtype=torch.bfloat16,
):
    out_dtype = q.dtype
    b, lq, lk = q.size(0), q.size(1), k.size(1)

    if q_scale is not None:
        q = q * q_scale

    q = q.transpose(1, 2).to(dtype)
    k = k.transpose(1, 2).to(dtype)
    v = v.transpose(1, 2).to(dtype)

    attn_mask = None
    if k_lens is not None:
        k_lens = k_lens.to(device=q.device)
        valid_k = torch.arange(lk, device=q.device).unsqueeze(0) < k_lens.unsqueeze(1)
        attn_mask = torch.zeros((b, 1, 1, lk), dtype=q.dtype, device=q.device)
        attn_mask.masked_fill_(~valid_k[:, None, None, :], float('-inf'))

    sdpa_kwargs = {}
    if softmax_scale is not None:
        sdpa_kwargs['scale'] = softmax_scale

    out = torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        attn_mask=attn_mask,
        is_causal=causal,
        dropout_p=dropout_p,
        **sdpa_kwargs,
    )
    out = out.transpose(1, 2).contiguous()

    if q_lens is not None:
        q_lens = q_lens.to(device=out.device)
        valid_q = torch.arange(lq, device=out.device).unsqueeze(0) < q_lens.unsqueeze(1)
        out = out * valid_q[:, :, None, None].to(out.dtype)

    return out.type(out_dtype)


def _xformers_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    dtype=torch.bfloat16,
):
    if not XFORMERS_AVAILABLE:
        raise RuntimeError('xformers is unavailable')
    if q.device.type != 'cuda':
        raise RuntimeError('xformers requires CUDA tensors')
    if causal:
        raise RuntimeError('xformers backend currently only supports non-causal attention in Wan')

    out_dtype = q.dtype
    lq, lk = q.size(1), k.size(1)

    if q_scale is not None:
        q = q * q_scale

    q = q if q.dtype in (torch.float16, torch.bfloat16) else q.to(dtype)
    k = k if k.dtype in (torch.float16, torch.bfloat16) else k.to(dtype)
    v = v if v.dtype in (torch.float16, torch.bfloat16) else v.to(dtype)

    if q_lens is not None:
        q_lens = q_lens.to(device=q.device)
        if not torch.all(q_lens == lq):
            raise RuntimeError('variable q_lens are not supported by xformers path')
    if k_lens is not None:
        k_lens = k_lens.to(device=q.device)
        if not torch.all(k_lens == lk):
            raise RuntimeError('variable k_lens are not supported by xformers path')

    out = xops.memory_efficient_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        p=dropout_p,
        scale=softmax_scale,
    )

    return out.type(out_dtype)


def _xformers_or_sdpa_attention(**kwargs):
    try:
        return _xformers_attention(**kwargs)
    except Exception as err:
        _warn_once(
            f'xformers attention path failed ({type(err).__name__}: {err}). Falling back to math attention.'
        )
        return _sdpa_attention(**kwargs)


def flash_attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    version=None,
):
    """
    q:              [B, Lq, Nq, C1].
    k:              [B, Lk, Nk, C1].
    v:              [B, Lk, Nk, C2]. Nq must be divisible by Nk.
    q_lens:         [B].
    k_lens:         [B].
    dropout_p:      float. Dropout probability.
    softmax_scale:  float. The scaling of QK^T before applying softmax.
    causal:         bool. Whether to apply causal attention mask.
    window_size:    (left right). If not (-1, -1), apply sliding window local attention.
    deterministic:  bool. If True, slightly slower and uses more memory.
    dtype:          torch.dtype. Apply when dtype of q/k/v is not float16/bfloat16.
    """
    half_dtypes = (torch.float16, torch.bfloat16)
    assert dtype in half_dtypes
    backend = _resolve_attention_backend()

    if backend == 'math':
        return _sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )
    if backend == 'xformers':
        if not XFORMERS_AVAILABLE:
            _warn_once(
                'WAN_ATTENTION_BACKEND="xformers" requested, but xformers is unavailable. Falling back to math attention.'
            )
            return _sdpa_attention(
                q=q,
                k=k,
                v=v,
                q_lens=q_lens,
                k_lens=k_lens,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                q_scale=q_scale,
                causal=causal,
                dtype=dtype,
            )
        return _xformers_or_sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )
    if backend == 'sage' and not SAGE_ATTN_AVAILABLE:
        warnings.warn(
            'WAN_ATTENTION_BACKEND="sage" requested, but SageAttention is not usable. Falling back to math attention.'
        )
        return _sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )

    use_flash = FLASH_ATTN_2_AVAILABLE or FLASH_ATTN_3_AVAILABLE
    if backend == 'flash' and not use_flash:
        warnings.warn(
            'WAN_ATTENTION_BACKEND="flash" requested, but flash-attn is unavailable. Falling back to math attention.'
        )
    if not use_flash:
        if XFORMERS_AVAILABLE:
            return _xformers_or_sdpa_attention(
                q=q,
                k=k,
                v=v,
                q_lens=q_lens,
                k_lens=k_lens,
                dropout_p=dropout_p,
                softmax_scale=softmax_scale,
                q_scale=q_scale,
                causal=causal,
                dtype=dtype,
            )
        return _sdpa_attention(
            q=q,
            k=k,
            v=v,
            q_lens=q_lens,
            k_lens=k_lens,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            q_scale=q_scale,
            causal=causal,
            dtype=dtype,
        )

    assert q.device.type == 'cuda' and q.size(-1) <= 256

    # params
    b, lq, lk, out_dtype = q.size(0), q.size(1), k.size(1), q.dtype

    def half(x):
        return x if x.dtype in half_dtypes else x.to(dtype)

    # preprocess query
    if q_lens is None:
        q = half(q.flatten(0, 1))
        q_lens = torch.tensor(
            [lq] * b, dtype=torch.int32).to(
                device=q.device, non_blocking=True)
    else:
        q = half(torch.cat([u[:v] for u, v in zip(q, q_lens)]))

    # preprocess key, value
    if k_lens is None:
        k = half(k.flatten(0, 1))
        v = half(v.flatten(0, 1))
        k_lens = torch.tensor(
            [lk] * b, dtype=torch.int32).to(
                device=k.device, non_blocking=True)
    else:
        k = half(torch.cat([u[:v] for u, v in zip(k, k_lens)]))
        v = half(torch.cat([u[:v] for u, v in zip(v, k_lens)]))

    q = q.to(v.dtype)
    k = k.to(v.dtype)

    if q_scale is not None:
        q = q * q_scale

    if version is not None and version == 3 and not FLASH_ATTN_3_AVAILABLE:
        warnings.warn(
            'Flash attention 3 is not available, use flash attention 2 instead.'
        )

    # apply attention
    if (version is None or version == 3) and FLASH_ATTN_3_AVAILABLE:
        # Note: dropout_p, window_size are not supported in FA3 now.
        x = flash_attn_interface.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            seqused_q=None,
            seqused_k=None,
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            softmax_scale=softmax_scale,
            causal=causal,
            deterministic=deterministic)[0].unflatten(0, (b, lq))
    else:
        assert FLASH_ATTN_2_AVAILABLE
        x = flash_attn.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=torch.cat([q_lens.new_zeros([1]), q_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            cu_seqlens_k=torch.cat([k_lens.new_zeros([1]), k_lens]).cumsum(
                0, dtype=torch.int32).to(q.device, non_blocking=True),
            max_seqlen_q=lq,
            max_seqlen_k=lk,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            deterministic=deterministic).unflatten(0, (b, lq))

    # output
    return x.type(out_dtype)


def attention(
    q,
    k,
    v,
    q_lens=None,
    k_lens=None,
    dropout_p=0.,
    softmax_scale=None,
    q_scale=None,
    causal=False,
    window_size=(-1, -1),
    deterministic=False,
    dtype=torch.bfloat16,
    fa_version=None,
):
    return flash_attention(
        q=q,
        k=k,
        v=v,
        q_lens=q_lens,
        k_lens=k_lens,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        q_scale=q_scale,
        causal=causal,
        window_size=window_size,
        deterministic=deterministic,
        dtype=dtype,
        version=fa_version,
    )
