"""Export GLiNER2 count and span projections for the Vulkan scoring kernel."""

import argparse
from pathlib import Path

import torch
from gliner2 import AutoExtractor
from torch.nn import functional as F


def split_heads(value, heads):
    batch, labels, width = value.shape
    return value.reshape(batch, labels, heads, width // heads).transpose(1, 2)


class EntityHeads(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.count = model.count_pred
        self.query = model.count_embed
        self.span = model.span_rep.span_rep_layer

    def queries(self, fields):
        flat_fields = fields.flatten(0, 1)
        pos = self.query.pos_embedding.weight[:1].expand(flat_fields.shape[0], -1)
        recurrent = self.query.gru(pos.unsqueeze(0), flat_fields)[0].reshape_as(fields)
        if hasattr(self.query, "projector"):
            return self.query.projector(torch.cat([recurrent, fields], dim=-1))
        seq = recurrent + fields
        return self.attend_labels(seq)

    def attend_labels(self, seq):
        transform = self.query.transformer
        state = transform.in_projector(seq)
        for layer in transform.transformer.layers:
            attn = layer.self_attn
            b, labels, width = state.shape
            q, k, v = F.linear(state, attn.in_proj_weight, attn.in_proj_bias).chunk(
                3, dim=-1
            )
            q, k, v = (split_heads(value, attn.num_heads) for value in (q, k, v))
            probs = ((q @ k.transpose(-1, -2)) * (attn.head_dim**-0.5)).softmax(dim=-1)
            context = (probs @ v).transpose(1, 2).reshape(b, labels, width)
            state = layer.norm1(state + attn.out_proj(context))
            state = layer.norm2(
                state + layer.linear2(layer.activation(layer.linear1(state)))
            )
        return transform.out_projector(torch.cat([state, seq], dim=-1))

    def forward(self, hidden, words, schema):
        flat = hidden.reshape(-1, hidden.shape[-1])
        h = flat[words]
        embeddings = flat[schema]
        counts = self.count(embeddings[:, 0])
        # Entity decoding uses the first recurrent step for every positive count.
        q = self.queries(embeddings[:, 1:])
        first, last = self.span.out_project[0], self.span.out_project[3]
        width = h.shape[-1]
        start = F.linear(
            self.span.project_start(h).relu(), first.weight[:, :width], first.bias
        )
        end = F.linear(self.span.project_end(h).relu(), first.weight[:, width:])
        return counts, start, end, q @ last.weight, q @ last.bias


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    model = AutoExtractor.from_pretrained(
        str(args.checkpoint), map_location="cpu", local_files_only=True
    ).eval()
    if model.config.max_width != 8 or model.config.counting_layer not in {
        "count_lstm",
        "count_lstm_v2",
    }:
        raise ValueError(
            "The span shader expects the GLiNER2 count head and eight span widths"
        )
    head = EntityHeads(model).eval()
    sample = torch.rand(2, 32, model.encoder.config.hidden_size)
    inputs = (
        sample,
        torch.ones(2, 10, dtype=torch.long),
        torch.ones(2, 4, dtype=torch.long),
    )
    torch.onnx.export(
        head,
        inputs,
        args.destination,
        input_names=["hidden", "words", "schema"],
        output_names=["counts", "starts", "ends", "queries", "bias"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "hidden": {0: "batch", 1: "sequence"},
            "words": {0: "batch", 1: "words_n"},
            "schema": {0: "batch", 1: "schema_n"},
        },
    )
