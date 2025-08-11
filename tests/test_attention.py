# tests/test_attention.py
import os

import pytest
import torch

from attention import attention, attention_ref


def _req_cuda():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")


@pytest.fixture(autouse=True)
def _seed():
    # Determinism helps make failures reproducible
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def _ids(name):
    """Readable param IDs that also work with `-k` filtering."""
    return lambda v: f"{name}_{v}"


# ---------- Forward parity vs reference ----------
@pytest.mark.parametrize("batch_size", [1, 2], ids=_ids("batch_size"))
@pytest.mark.parametrize(
    "num_queries", [1, 64, 128, 129], ids=_ids("num_queries")
)  # 129 hits padding (BLOCK_M=64)
@pytest.mark.parametrize(
    "num_keys", [32, 64, 128, 193], ids=_ids("num_keys")
)  # 193 hits padding (BLOCK_N=64)
@pytest.mark.parametrize("num_key_value_heads", [2, 8], ids=_ids("num_kv_heads"))
@pytest.mark.parametrize("num_key_value_groups", [2, 8], ids=_ids("num_kv_groups"))
@pytest.mark.parametrize("head_dim", [64], ids=_ids("head_dim"))
@pytest.mark.parametrize("sm_scale", [0.125], ids=_ids("sm_scale"))
@pytest.mark.parametrize("sliding_window", [None, 32, 128], ids=_ids("sliding_window"))
@pytest.mark.parametrize("start_q", [0, 5, 63], ids=_ids("start_q"))
def test_forward_matches_reference(
    batch_size,
    num_queries,
    num_keys,
    num_key_value_heads,
    num_key_value_groups,
    head_dim,
    sm_scale,
    sliding_window,
    start_q,
):
    _req_cuda()
    if num_queries > num_keys:
        pytest.skip("causal; too many queries")

    device = "cuda"
    q = torch.randn(
        batch_size,
        num_queries,
        num_key_value_heads,
        num_key_value_groups,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    k = torch.randn(
        batch_size,
        num_keys,
        num_key_value_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    v = torch.randn(
        batch_size,
        num_keys,
        num_key_value_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )

    sinks = torch.randn(
        num_key_value_heads * num_key_value_groups, device=device, dtype=torch.bfloat16
    )
    if sinks.numel() >= 3:
        # Stress the logaddexp+sinks math a bit
        sinks[0], sinks[1], sinks[2] = 0.0, 10.0, -10.0

    start_q_t = torch.tensor([start_q], dtype=torch.int32, device=device)

    out_kernel = attention(q, k, v, sinks, sm_scale, sliding_window, start_q_t)
    out_ref = attention_ref(q, k, v, sinks, sm_scale, sliding_window, start_q_t)

    assert torch.isfinite(out_kernel).all()
    assert torch.isfinite(out_ref).all()
    torch.testing.assert_close(out_kernel, out_ref, rtol=1e-2, atol=2e-2)


# ---------- Backward gradient parity ----------
@pytest.mark.parametrize("batch_size", [1], ids=_ids("batch_size"))
@pytest.mark.parametrize(
    "num_queries", [64, 129], ids=_ids("num_queries")
)  # include padded case
@pytest.mark.parametrize(
    "num_keys", [128, 193], ids=_ids("num_keys")
)  # include padded case
@pytest.mark.parametrize("num_key_value_heads", [4], ids=_ids("num_kv_heads"))
@pytest.mark.parametrize(
    "num_key_value_groups", [4], ids=_ids("num_kv_groups")
)  # repeat_kv path
@pytest.mark.parametrize("head_dim", [64], ids=_ids("head_dim"))
@pytest.mark.parametrize("sm_scale", [0.125], ids=_ids("sm_scale"))
@pytest.mark.parametrize("sliding_window", [None, 128], ids=_ids("sliding_window"))
@pytest.mark.parametrize("start_q", [0, 7, 63], ids=_ids("start_q"))
def test_backward_grads_match_reference(
    batch_size,
    num_queries,
    num_keys,
    num_key_value_heads,
    num_key_value_groups,
    head_dim,
    sm_scale,
    sliding_window,
    start_q,
):
    _req_cuda()
    if num_queries > num_keys:
        pytest.skip("causal")

    device = torch.device("cuda")
    dtype = torch.float32  # cleaner grads

    q = torch.randn(
        batch_size,
        num_queries,
        num_key_value_heads,
        num_key_value_groups,
        head_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    k = torch.randn(
        batch_size,
        num_keys,
        num_key_value_heads,
        head_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    v = torch.randn(
        batch_size,
        num_keys,
        num_key_value_heads,
        head_dim,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    sinks = torch.randn(
        num_key_value_heads * num_key_value_groups,
        device=device,
        dtype=dtype,
        requires_grad=True,
    )

    start_q_t = torch.tensor([start_q], dtype=torch.int32, device=device)

    out_k = attention(q, k, v, sinks, sm_scale, sliding_window, start_q_t)
    loss_k = out_k.sum()
    grads_k = torch.autograd.grad(loss_k, [q, k, v, sinks], retain_graph=False)

    q_r = q.detach().clone().requires_grad_(True)
    k_r = k.detach().clone().requires_grad_(True)
    v_r = v.detach().clone().requires_grad_(True)
    s_r = sinks.detach().clone().requires_grad_(True)

    out_r = attention_ref(q_r, k_r, v_r, s_r, sm_scale, sliding_window, start_q_t)
    loss_r = out_r.sum()
    grads_r = torch.autograd.grad(loss_r, [q_r, k_r, v_r, s_r], retain_graph=False)

    names = ["dq", "dk", "dv", "dsinks"]
    for name, gk, gr in zip(names, grads_k, grads_r):
        print(name, "max_abs", (gk - gr).abs().max().item())
        assert torch.isfinite(gk).all() and torch.isfinite(gr).all()
        torch.testing.assert_close(gk, gr, rtol=1e-2, atol=1e-2)
