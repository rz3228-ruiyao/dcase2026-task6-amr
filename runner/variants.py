"""Optional one-factor experiments for the controlled KAIST detector."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class DifferenceProjection(nn.Module):
    def __init__(self, original, audio_dim, hidden, zero_control):
        super().__init__()
        self.original = original
        self.extra = nn.Linear(audio_dim, hidden, bias=False)
        nn.init.zeros_(self.extra.weight)
        self.zero_control = zero_control

    def forward(self, features):
        x = features[..., :-2]
        delta = torch.zeros_like(x)
        if not self.zero_control:
            # TEF cells have positive width on valid frames; zero padding has width zero.
            valid = features[..., -1] > features[..., -2]
            delta[:, 1:] = (x[:, 1:] - x[:, :-1]) * (valid[:, 1:] & valid[:, :-1])[..., None]
        return self.original(features) + self.extra(delta)


class KimFusion(nn.Module):
    def __init__(self, encoder, dim):
        super().__init__()
        self.encoder = encoder
        self.projection = nn.Linear(dim, dim, bias=False)
        nn.init.zeros_(self.projection.weight)

    def forward(self, src, src_key_padding_mask, **kwargs):
        memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask, **kwargs)
        audio = memory[1:].transpose(0, 1)
        valid = ~src_key_padding_mask[:, 1:]
        _, length, dim = audio.shape
        pos = torch.arange(length, device=src.device, dtype=src.dtype).expand_as(valid)
        if length % 2:
            audio_for_pool = nn.functional.pad(audio, (0, 0, 0, 1))
            pool_mask = nn.functional.pad(valid, (0, 1))
            pool_pos = nn.functional.pad(pos, (0, 1))
        else:
            audio_for_pool, pool_mask, pool_pos = audio, valid, pos
        weights = pool_mask.unflatten(1, (-1, 2)).to(src.dtype)
        count = weights.sum(-1)
        coarse = (audio_for_pool.unflatten(1, (-1, 2)) * weights[..., None]).sum(2)
        coarse = self.projection(coarse / count.clamp_min(1)[..., None])
        # An unpaired last frame uses its actual position as the final coarse center.
        centers = (pool_pos.unflatten(1, (-1, 2)) * weights).sum(-1) / count.clamp_min(1)
        centers = centers.masked_fill(count == 0, float("inf")).contiguous()
        end = (count > 0).sum(1, keepdim=True).sub(1).clamp_min(0)
        right = torch.searchsorted(centers, pos.contiguous()).minimum(end)
        left = (right - 1).clamp_min(0)
        lo, hi = centers.gather(1, left), centers.gather(1, right)
        fraction = ((pos - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1)
        a = coarse.gather(1, left[..., None].expand(-1, -1, dim))
        b = coarse.gather(1, right[..., None].expand(-1, -1, dim))
        merged = (audio + torch.lerp(a, b, fraction[..., None])).masked_fill(~valid[..., None], 0)
        return torch.cat((memory[:1], merged.transpose(0, 1)), 0)


class GRUMemory(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gru = nn.GRU(dim, dim // 2, bidirectional=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, src, src_key_padding_mask, **kwargs):
        lengths = (~src_key_padding_mask).sum(1).cpu()
        packed = pack_padded_sequence(src, lengths, enforce_sorted=False)
        encoded, _ = self.gru(packed)
        output, _ = pad_packed_sequence(encoded, total_length=src.size(0))
        return self.norm(src + output).masked_fill(src_key_padding_mask.T[..., None], 0)


def apply_variant(model, name):
    """Apply after loading a common parent, before constructing optimizer or loading a resume state."""
    if name in ("D1", "D0"):
        model.input_aud_proj = DifferenceProjection(model.input_aud_proj, model.aud_dim,
                                                    model.hidden_dim, zero_control=name == "D0")
    elif name == "K1":
        model.transformer.encoder = KimFusion(model.transformer.encoder, model.hidden_dim)
    elif name == "R1":
        model.transformer.encoder = GRUMemory(model.hidden_dim)
    else:
        raise ValueError(f"Unexpected variant: {name}")
    return model
