"""
NVFP4 Tests using Transformer Engine
Tests matmul, forward pass, and backward pass with NVFP4 precision
Requires bfloat16 input for RHT (Random Hadamard Transform)
"""

import torch
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, NVFP4BlockScaling

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# NVFP4 Recipe Setup
# E2M1 format: 1 sign bit, 2 exponent bits, 1 mantissa bit
fp4_format = Format.E2M1
fp4_recipe = NVFP4BlockScaling(fp4_format=fp4_format)

print("=" * 60)
print("NVFP4 Configuration")
print("=" * 60)
print(f"FP4 Format: {fp4_format}")
print(f"Recipe: NVFP4BlockScaling (2-level block scaling)")
print(f"Input dtype: bfloat16 (required for RHT)")
print()


def test_matmul_forward():
    """Test 1: Matrix Multiplication Forward Pass with NVFP4"""
    print("=" * 60)
    print("TEST 1: NVFP4 Matrix Multiplication - Forward Pass")
    print("=" * 60)
    
    torch.manual_seed(42)
    
    # Create input tensors in bfloat16
    batch_size, seq_len, hidden_dim = 4, 128, 768
    x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16).cuda()
    
    # Create Linear layer with Transformer Engine
    linear = te.Linear(hidden_dim, hidden_dim, bias=True, params_dtype=torch.bfloat16).cuda()
    
    print(f"Input shape: {x.shape}")
    print(f"Input dtype: {x.dtype}")
    print(f"Linear weight shape: {linear.weight.shape}")
    print(f"Linear weight dtype: {linear.weight.dtype}")
    
    # BF16 forward pass (baseline)
    with torch.no_grad():
        out_bf16 = linear(x)
    
    # NVFP4 forward pass
    with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
        out_fp4 = linear(x)
    
    print(f"Output shape: {out_fp4.shape}")
    print(f"Output dtype: {out_fp4.dtype}")
    print(f"BF16 output sample: {out_bf16[0, 0, :5]}")
    print(f"FP4 output sample:  {out_fp4[0, 0, :5]}")
    
    # Calculate relative error
    rel_error = torch.abs(out_bf16 - out_fp4) / (torch.abs(out_bf16) + 1e-5)
    print(f"\nMean relative error: {rel_error.mean().item():.6f}")
    print(f"Max relative error: {rel_error.max().item():.6f}")
    print("✓ Forward pass test completed\n")
    
    return x, linear, out_fp4


def test_backward_pass(x, linear, out_fp4):
    """Test 2: Backward Pass with NVFP4"""
    print("=" * 60)
    print("TEST 2: NVFP4 Backward Pass")
    print("=" * 60)
    
    # Compute loss and backward
    loss = out_fp4.mean()
    print(f"Loss: {loss.item():.6f}")
    print(f"Loss dtype: {loss.dtype}")
    
    # Backward pass (happens outside fp8_autocast as per TE docs)
    loss.backward()
    
    # Check gradients
    print(f"\nWeight gradient shape: {linear.weight.grad.shape}")
    print(f"Weight gradient dtype: {linear.weight.grad.dtype}")
    print(f"Weight gradient norm: {linear.weight.grad.norm().item():.6f}")
    print(f"Weight gradient sample:\n{linear.weight.grad[:3, :5]}")
    
    if linear.bias is not None:
        print(f"\nBias gradient shape: {linear.bias.grad.shape}")
        print(f"Bias gradient dtype: {linear.bias.grad.dtype}")
        print(f"Bias gradient norm: {linear.bias.grad.norm().item():.6f}")
    
    print("✓ Backward pass test completed\n")


def test_multi_layer_network():
    """Test 3: Multi-layer Network with NVFP4"""
    print("=" * 60)
    print("TEST 3: Multi-Layer Network Forward & Backward")
    print("=" * 60)
    
    torch.manual_seed(123)
    
    # Network parameters
    batch_size, seq_len = 2, 64
    hidden_dim = 512
    
    # Create multi-layer network with bfloat16
    layer1 = te.Linear(hidden_dim, hidden_dim * 2, bias=True, params_dtype=torch.bfloat16).cuda()
    layer2 = te.Linear(hidden_dim * 2, hidden_dim, bias=True, params_dtype=torch.bfloat16).cuda()
    
    # Input in bfloat16
    x = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16).cuda()
    target = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.bfloat16).cuda()
    
    print(f"Input shape: {x.shape}, dtype: {x.dtype}")
    print(f"Target shape: {target.shape}, dtype: {target.dtype}")
    
    # Forward pass with NVFP4
    with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
        h = layer1(x)
        h = torch.relu(h)
        out = layer2(h)
    
    print(f"Hidden layer shape: {h.shape}, dtype: {h.dtype}")
    print(f"Output shape: {out.shape}, dtype: {out.dtype}")
    
    # Compute loss
    loss = torch.nn.functional.mse_loss(out, target)
    print(f"\nMSE Loss: {loss.item():.6f}")
    
    # Backward pass
    loss.backward()
    
    # Check all gradients
    print(f"\nLayer 1 weight gradient norm: {layer1.weight.grad.norm().item():.6f}")
    print(f"Layer 2 weight gradient norm: {layer2.weight.grad.norm().item():.6f}")
    
    print("✓ Multi-layer network test completed\n")


def test_attention_layer():
    """Test 4: Attention Layer with NVFP4"""
    print("=" * 60)
    print("TEST 4: Attention Layer with NVFP4")
    print("=" * 60)
    
    torch.manual_seed(456)
    
    # Attention parameters
    batch_size, seq_len = 2, 32
    hidden_dim = 256
    num_heads = 8
    
    # Create MultiheadAttention layer with bfloat16
    attn = te.MultiheadAttention(
        hidden_dim,
        num_heads,
        attention_dropout=0.0,
        bias=True,
        params_dtype=torch.bfloat16
    ).cuda()
    
    # Input in bfloat16
    x = torch.randn(seq_len, batch_size, hidden_dim, dtype=torch.bfloat16).cuda()
    
    print(f"Input shape: {x.shape} (seq_len, batch, hidden_dim)")
    print(f"Input dtype: {x.dtype}")
    print(f"Num heads: {num_heads}")
    print(f"Head dim: {hidden_dim // num_heads}")
    
    # Forward pass with NVFP4
    with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
        out, _ = attn(x, x, x)
    
    print(f"Output shape: {out.shape}")
    print(f"Output dtype: {out.dtype}")
    print(f"Output sample:\n{out[:2, 0, :5]}")
    
    # Backward pass
    loss = out.mean()
    loss.backward()
    
    print(f"\nLoss: {loss.item():.6f}")
    print("✓ Attention layer test completed\n")


def test_gradient_accumulation():
    """Test 5: Gradient Accumulation with NVFP4"""
    print("=" * 60)
    print("TEST 5: Gradient Accumulation")
    print("=" * 60)
    
    torch.manual_seed(789)
    
    linear = te.Linear(256, 256, bias=True, params_dtype=torch.bfloat16).cuda()
    optimizer = torch.optim.SGD(linear.parameters(), lr=0.01)
    
    accumulation_steps = 4
    batch_size, hidden_dim = 2, 256
    
    print(f"Accumulation steps: {accumulation_steps}")
    
    for step in range(accumulation_steps):
        x = torch.randn(batch_size, hidden_dim, dtype=torch.bfloat16).cuda()
        
        with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
            out = linear(x)
        
        loss = out.mean() / accumulation_steps
        loss.backward()
        
        print(f"Step {step+1}: Loss = {loss.item():.6f}")
    
    # Optimizer step
    grad_norm = torch.nn.utils.clip_grad_norm_(linear.parameters(), max_norm=1.0)
    optimizer.step()
    optimizer.zero_grad()
    
    print(f"\nGradient norm before clipping: {grad_norm.item():.6f}")
    print("✓ Gradient accumulation test completed\n")


def test_mixed_precision_comparison():
    """Test 6: Compare BF16 vs NVFP4 precision"""
    print("=" * 60)
    print("TEST 6: Mixed Precision Comparison")
    print("=" * 60)
    
    torch.manual_seed(999)
    
    batch_size, hidden_dim = 4, 512
    x = torch.randn(batch_size, hidden_dim, dtype=torch.bfloat16).cuda()
    
    # Create two identical linear layers
    linear_bf16 = te.Linear(hidden_dim, hidden_dim, bias=True, params_dtype=torch.bfloat16).cuda()
    linear_fp4 = te.Linear(hidden_dim, hidden_dim, bias=True, params_dtype=torch.bfloat16).cuda()
    
    # Copy weights to ensure same initialization
    linear_fp4.weight.data.copy_(linear_bf16.weight.data)
    linear_fp4.bias.data.copy_(linear_bf16.bias.data)
    
    # BF16 forward
    out_bf16 = linear_bf16(x)
    
    # FP4 forward
    with te.fp8_autocast(enabled=True, fp8_recipe=fp4_recipe):
        out_fp4 = linear_fp4(x)
    
    # Compare outputs
    abs_diff = torch.abs(out_bf16 - out_fp4)
    rel_diff = abs_diff / (torch.abs(out_bf16) + 1e-5)
    
    print(f"BF16 output mean: {out_bf16.mean().item():.6f}")
    print(f"FP4 output mean: {out_fp4.mean().item():.6f}")
    print(f"\nAbsolute difference - mean: {abs_diff.mean().item():.6f}, max: {abs_diff.max().item():.6f}")
    print(f"Relative difference - mean: {rel_diff.mean().item():.6f}, max: {rel_diff.max().item():.6f}")
    
    print("✓ Precision comparison test completed\n")


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available. NVFP4 requires NVIDIA Blackwell GPU.")
        print("Tests will not run correctly without proper hardware.")
        exit(1)
    
    try:
        # Run all tests
        x, linear, out_fp4 = test_matmul_forward()
        test_backward_pass(x, linear, out_fp4)
        test_multi_layer_network()
        test_attention_layer()
        test_gradient_accumulation()
        test_mixed_precision_comparison()
        
        print("=" * 60)
        print("ALL NVFP4 TESTS COMPLETED! ✓")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        print("\nNote: NVFP4 requires:")
        print("  - NVIDIA Blackwell GPU architecture")
        print("  - Transformer Engine 2.8.0 or later")
        print("  - Proper CUDA environment")
        print("  - bfloat16 input tensors (for RHT support)")
        raise