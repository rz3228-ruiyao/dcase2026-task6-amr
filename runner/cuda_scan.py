"""Fused FP32 S6 recurrence for the released KAIST Mamba fallback on Windows CUDA."""
from types import MethodType

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _forward(X, DT, A, B, C, Y, H, length, D:tl.constexpr, N:tl.constexpr,
             BLOCK:tl.constexpr, SAVE:tl.constexpr):
    batch = tl.program_id(1)
    channels = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    states = tl.arange(0, N)
    a = tl.load(A + channels[:, None] * N + states[None, :])
    h = tl.full((BLOCK, N), 0, tl.float32)
    for t in range(length):
        frame = batch * length + t
        offset = frame * D + channels
        x = tl.load(X + offset)
        dt = tl.load(DT + offset)
        b = tl.load(B + frame * N + states)
        c = tl.load(C + frame * N + states)
        h = tl.exp(dt[:, None] * a) * h + (dt[:, None] * b[None, :]) * x[:, None]
        if SAVE:
            tl.store(H + offset[:, None] * N + states[None, :], h)
        tl.store(Y + offset, tl.sum(h * c[None, :], 1))


@triton.jit
def _backward(X, DT, A, B, C, H, DY, DX, DDT, DA, DB, DC, length,
              D:tl.constexpr, N:tl.constexpr, BLOCK:tl.constexpr):
    batch = tl.program_id(1)
    block = tl.program_id(0)
    channels = block * BLOCK + tl.arange(0, BLOCK)
    states = tl.arange(0, N)
    a_offset = channels[:, None] * N + states[None, :]
    a = tl.load(A + a_offset)
    dh = tl.full((BLOCK, N), 0, tl.float32)
    da = tl.full((BLOCK, N), 0, tl.float32)
    for step in range(length):
        t = length - 1 - step
        frame = batch * length + t
        offset = frame * D + channels
        x = tl.load(X + offset)
        dt = tl.load(DT + offset)
        h_offset = offset[:, None] * N + states[None, :]
        h = tl.load(H + h_offset)
        prev = tl.load(H + h_offset - D * N, mask=t > 0, other=0.)
        b = tl.load(B + frame * N + states)
        c = tl.load(C + frame * N + states)
        dy = tl.load(DY + offset)
        alpha = tl.exp(dt[:, None] * a)
        dh += dy[:, None] * c[None, :]
        dh_alpha_prev = dh * alpha * prev
        da += dh_alpha_prev * dt[:, None]
        tl.store(DDT + offset, tl.sum(dh_alpha_prev * a + dh * b[None, :] * x[:, None], 1))
        tl.store(DX + offset, tl.sum(dh * dt[:, None] * b[None, :], 1))
        partial_offset = (frame * (D // BLOCK) + block) * N + states
        tl.store(DB + partial_offset, tl.sum(dh * (dt * x)[:, None], 0))
        tl.store(DC + partial_offset, tl.sum(h * dy[:, None], 0))
        dh *= alpha
    tl.store(DA + batch * D * N + a_offset, da)


class SelectiveScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, a, b, c, save):
        batch, length, dim = x.shape
        n, block = a.shape[1], 16
        if dim % block or n != 16 or x.dtype != torch.float32 or not x.is_cuda:
            raise ValueError("The accelerated path supports the FP32 KAIST CUDA configuration")
        x, dt, a, b, c = (v.contiguous() for v in (x, dt, a, b, c))
        h = x.new_empty((batch, length, dim, n)) if save else x
        y = torch.empty_like(x)
        _forward[(dim // block, batch)](x, dt, a, b, c, y, h, length, dim, n, block, save,
                                        enable_fp_fusion=False)
        if save:
            ctx.save_for_backward(x, dt, a, b, c, h)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, dt, a, b, c, h = ctx.saved_tensors
        batch, length, dim = x.shape
        n, block = a.shape[1], 16
        dx, ddt = torch.empty_like(x), torch.empty_like(dt)
        da = x.new_empty((batch, dim, n))
        db = x.new_empty((batch, length, dim // block, n))
        dc = torch.empty_like(db)
        _backward[(dim // block, batch)](x, dt, a, b, c, h, grad.contiguous(), dx, ddt,
                                         da, db, dc, length, dim, n, block, enable_fp_fusion=False)
        return dx, ddt, da.sum(0), db.sum(2), dc.sum(2), None


def mamba_forward(self, x):
    x_path, gate = self.in_proj(x).chunk(2, -1)
    u = F.silu(self.conv1d(x_path.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))
    low_rank, b, c = self.x_proj(u).split((self.dt_rank, self.d_state, self.d_state), -1)
    dt = F.softplus(self.dt_proj(low_rank))
    y = SelectiveScan.apply(u.float(), dt.float(), -self.A_log.exp(), b.float(), c.float(), torch.is_grad_enabled())
    return self.out_proj((y + u * self.D) * F.silu(gate))


def install(model):
    from mamba_encoder import _PurePyTorchMamba
    layers = [module for module in model.modules() if isinstance(module, _PurePyTorchMamba)]
    if not layers:
        raise ValueError("No KAIST fallback Mamba modules in this model")
    for layer in layers:
        layer.forward = MethodType(mamba_forward, layer)
