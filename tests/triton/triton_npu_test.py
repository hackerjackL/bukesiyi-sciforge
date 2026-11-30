import torch, torch_npu
import triton, triton.language as tl


@triton.jit
def add_kernel(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(o_ptr + offs, x + y, mask=mask)


x = torch.randn(1024, device='npu:0', dtype=torch.float32)
y = torch.randn(1024, device='npu:0', dtype=torch.float32)
o = torch.empty_like(x)
add_kernel[(1,)](x, y, o, 1024, BLOCK=1024)
torch.npu.synchronize()
print('triton npu kernel ok, max_err =', (o - x - y).abs().max().item())
