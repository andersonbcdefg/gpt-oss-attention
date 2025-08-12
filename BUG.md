# Backward Kernel Gradient Mismatch Bug

## Overview

The triton attention kernel has a backward pass implementation that fails specific test cases with significant gradient mismatches (~91% of elements differ by >1e-2). The forward pass works correctly for all tested configurations.

## Failing Test Case

```bash
modal run modal_tests.py -k "test_backward_grads_match_reference and num_queries_129 and num_keys_193 and sliding_window_128 and start_q_63"
```

**Parameters:**
- batch_size=1
- num_queries=129 (padded case)  
- num_keys=193 (padded case)
- num_key_value_heads=4
- num_key_value_groups=4
- head_dim=64
- sm_scale=0.125
- sliding_window=128
- start_q=63

**Error:**
- Mismatched elements: 120267 / 132096 (91.0%)
- Greatest absolute difference: 1.0111629962921143
- Greatest relative difference: 44319.83984375

## Root Cause Analysis

### What Works ✅
- Simple cases without padding: ~1e-6 error
- Key padding alone: works fine
- Forward pass: correct for all tested configurations including the failing case
- Cases with query padding but no sliding window/start_q: reduced error (~46% mismatch)

### What Fails ❌
- Query padding combined with sliding window and/or start_q offset
- The error pattern is consistent and reproducible

### Investigation Results

The issue appears to be a complex interaction between:
1. Query padding (num_queries=129 → padded to 192)
2. Sliding window attention (window=128)  
3. Query offset (start_q=63)

## Fixes Attempted

### 1. M Tensor Indexing Consistency ✅
**Issue:** Forward and backward kernels used inconsistent stride patterns for the M tensor (logsumexp storage).

**Fix:** 
- Added `N_Q_VALID` parameter to forward kernel
- Made M tensor access consistent with `N_Q_CTX_PAD` stride
- Added proper masking: `mask=offs_m < N_Q_VALID`

```triton
# Forward kernel
tl.store(M + off_hz * N_Q_CTX + offs_m, m_i, mask=offs_m < N_Q_VALID)

# Backward kernel  
M_rows = tl.load(M + off_hz * N_Q_CTX_PAD + offs_m, mask=offs_m < N_Q_VALID, other=0.0)
```

### 2. Query Padding Handling ✅
**Issue:** Padded query rows could access uninitialized memory or produce incorrect gradients.

**Fix:**
- Added masking in M tensor loads/stores
- Ensured padded rows are zeroed in output: `out_dq = dq_acc * valid_m[:, None]`

### 3. Matrix Multiplication Verification ✅
**Verified:** The dQ computation `dq_acc = tl.dot(dS, k.T, dq_acc, allow_tf32=False) * sm_scale` is mathematically correct:
- `dS`: [BLOCK_M, BLOCK_N]
- `k`: [HEAD_DIM, BLOCK_N] (loaded transposed)
- `k.T`: [BLOCK_N, HEAD_DIM] 
- Result: [BLOCK_M, HEAD_DIM] ✓

## Current Status

Despite the fixes above, the specific failing test case continues to exhibit the same gradient mismatch pattern. The backward kernel implementation follows the standard Flash Attention backward pass algorithm correctly, but there appears to be a subtle bug in how the interaction between query padding, sliding window, and start_q offset is handled during gradient computation.

## Next Steps for Investigation

1. **Isolate the bug further:** Test with only sliding window (no start_q) and only start_q (no sliding window) with padding
2. **Compare attention matrices:** Debug by comparing intermediate attention score matrices between kernel and reference
3. **Verify window boundary conditions:** Check if the sliding window mask is correctly applied in backward pass
4. **Examine sink gradient computation:** The sink attention mechanism may interact incorrectly with windowed attention

## Technical Details

- Forward kernel: `_attn_fwd` - Working correctly
- Backward kernel: `_attn_bwd` - Has gradient mismatch for specific padding+windowing cases  
- Reference implementation: `attention_ref` - Used for ground truth comparison
- Test framework: Modal + pytest on CUDA