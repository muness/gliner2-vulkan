"""Export the GLiNER2 Base encoder weights used by the Vulkan kernels."""

import argparse
import json
from pathlib import Path

import torch
from export_encoder import Encoder
from gliner2 import AutoExtractor


@torch.inference_mode()
def export(checkpoint, destination):
    source = AutoExtractor.from_pretrained(
        str(checkpoint), map_location="cpu", local_files_only=True
    ).eval()
    model = Encoder(source.encoder).half().eval()
    config = source.encoder.config
    if (
        len(model.layers) != 12
        or config.hidden_size != 768
        or config.intermediate_size != 3072
        or model.heads != 12
        or model.center != 256
        or model.buckets.shape != (512, 512)
        or config.hidden_act != "gelu"
        or abs(config.layer_norm_eps - 1e-7) > 1e-12
        or model.embeddings.position_biased_input
        or model.embeddings.token_type_embeddings is not None
    ):
        raise ValueError("The Vulkan encoder requires the GLiNER2 Base v1 architecture")
    destination.mkdir(parents=True, exist_ok=True)
    manifest = {}
    with (destination / "encoder-v1.bin").open("wb") as output:

        def write(name, tensor):
            data = tensor.contiguous().numpy()
            manifest[name] = [output.tell(), data.nbytes]
            output.write(data.tobytes())

        embeddings = model.embeddings
        write("embedding", embeddings.LayerNorm(embeddings.word_embeddings.weight))
        write("buckets", model.buckets.int())
        for index, layer in enumerate(model.layers):
            for name, linear in (
                ("qkv", layer.qkv),
                ("attention", layer.attention_output.dense),
                ("up", layer.intermediate.dense),
                ("down", layer.output.dense),
            ):
                write(f"{index}/{name}", linear.weight.T)
                write(f"{index}/{name}_bias", linear.bias)
            for name, norm in (
                ("post_att", layer.attention_output.LayerNorm),
                ("post_ff", layer.output.LayerNorm),
            ):
                write(f"{index}/{name}_scale", norm.weight)
                write(f"{index}/{name}_bias", norm.bias)
            write(f"{index}/rq", layer.relative_queries.transpose(1, 2))
            write(f"{index}/rk", layer.relative_keys.transpose(1, 2))
    (destination / "encoder-v1.json").write_text(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.checkpoint, args.destination)
