"""Export the GLiNER2 Base DeBERTa encoder with dynamic batch and sequence axes."""

import argparse
import math
from pathlib import Path

import torch
from gliner2 import AutoExtractor
from torch import nn


class Layer(nn.Module):
    def __init__(self, layer, relative_embeddings):
        super().__init__()
        attention = layer.attention.self
        assert attention.share_att_key and set(attention.pos_att_type) == {"c2p", "p2c"}
        self.heads = attention.num_attention_heads
        self.width = attention.attention_head_size
        projections = (attention.query_proj, attention.key_proj, attention.value_proj)
        self.qkv = nn.Linear(projections[0].in_features, 3 * projections[0].out_features)
        self.qkv.weight = nn.Parameter(torch.cat([proj.weight for proj in projections]))
        self.qkv.bias = nn.Parameter(torch.cat([proj.bias for proj in projections]))
        for name, proj in zip(("relative_queries", "relative_keys"), projections[:2], strict=True):
            values = proj(relative_embeddings).reshape(-1, self.heads, self.width)
            self.register_buffer(name, values.permute(1, 2, 0).contiguous())
        self.attention_output = layer.attention.output
        self.intermediate = layer.intermediate
        self.output = layer.output

    def forward(self, hidden, masked, positive, negative, lo, hi):
        batch, length, _ = hidden.shape
        qkv = self.qkv(hidden).reshape(batch, length, 3, self.heads, self.width)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        content = q @ k.transpose(-2, -1)
        c2p = torch.gather(q @ self.relative_keys[:, :, lo:hi], -1, positive)
        p2c = torch.gather(k @ self.relative_queries[:, :, lo:hi], -1, negative).transpose(-2, -1)
        scores = (content + c2p + p2c) / math.sqrt(3 * self.width)
        probs = scores.masked_fill(masked, torch.finfo(hidden.dtype).min).softmax(dim=-1)
        values = (probs @ v).transpose(1, 2).reshape(batch, length, -1)
        attended = self.attention_output(values, hidden)
        return self.output(self.intermediate(attended), attended)


class Encoder(nn.Module):
    def __init__(self, original):
        super().__init__()
        from transformers.models.deberta_v2.modeling_deberta_v2 import make_log_bucket_position

        config = original.config
        self.embeddings = original.embeddings
        self.heads = config.num_attention_heads
        self.center = config.position_buckets
        positions = torch.arange(config.max_position_embeddings)
        distances = positions[:, None] - positions[None, :]
        buckets = make_log_bucket_position(
            distances, self.center, config.max_position_embeddings
        ).long()
        self.register_buffer("buckets", buckets)
        relative = original.encoder.get_rel_embedding()
        self.layers = nn.ModuleList(Layer(layer, relative) for layer in original.encoder.layer)

    def forward(self, input_ids, attention_mask):
        b, n = input_ids.shape
        hidden = self.embeddings(input_ids=input_ids, mask=attention_mask)
        relative = self.buckets[:n, :n]
        upper = 2 * self.center - 1
        pos = (self.center + relative).clamp(0, upper).expand(b, self.heads, n, n)
        neg = (self.center - relative).clamp(0, upper).expand_as(pos)
        lo = torch.clamp(self.center - torch._shape_as_tensor(input_ids)[1], min=0)
        hi = torch.clamp(self.center + torch._shape_as_tensor(input_ids)[1] + 1, max=upper + 1)
        pos, neg = pos - lo, neg - lo
        active = attention_mask.bool()
        masked = ~(active[:, None, :, None] & active[:, None, None, :])
        for layer in self.layers:
            hidden = layer(hidden, masked, pos, neg, lo, hi)
        return hidden.float()


def export(checkpoint, destination):
    original = AutoExtractor.from_pretrained(
        str(checkpoint), map_location="cpu", local_files_only=True
    ).eval()
    with torch.no_grad():
        encoder = Encoder(original.encoder).half().eval()
        sample = torch.ones(2, 32, dtype=torch.long)
        torch.onnx.export(
            encoder,
            (sample, sample),
            destination,
            dynamo=False,
            opset_version=17,
            input_names=["input_ids", "attention_mask"],
            output_names=["hidden"],
            dynamic_axes={
                key: {0: "batch", 1: "tokens"} for key in ("input_ids", "attention_mask", "hidden")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
