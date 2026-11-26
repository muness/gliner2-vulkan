"""GLiNER2 Base entity extraction on the M2 Max Vulkan GPU."""

import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import MethodType

import numpy as np
import torch
from gliner2 import AutoExtractor


@contextmanager
def open_engine(checkpoint, graphs, node="node", on_batch=None):
    """Yield the GLiNER2 API. The tokenizer supplies all tensor dimensions."""
    model = AutoExtractor.from_pretrained(
        str(checkpoint), map_location="cpu", local_files_only=True
    ).eval()
    original = model._extract_from_batch
    lock = Lock()
    worker = subprocess.Popen(
        [node, str(Path(__file__).with_name("worker.mjs")), str(graphs)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )

    def extract(
        self, batch, threshold, metadata_list, include_confidence, include_spans, hidden_states=None
    ):
        lengths = batch.text_word_counts
        positions = batch.schema_special_indices
        if (
            hidden_states is not None
            or any(t != ["entities"] for t in batch.task_types)
            or min(lengths) == 0
            or len({len(sample[0]) for sample in positions}) != 1
        ):
            return original(
                batch, threshold, metadata_list, include_confidence, include_spans, hidden_states
            )

        size, tokens = batch.input_ids.shape
        offsets = torch.arange(size)[:, None] * tokens
        words = batch.text_word_indices[:, : max(lengths)].clamp_min(0) + offsets
        schema = [
            [int(pos) + i * tokens for pos in sample[0]] for i, sample in enumerate(positions)
        ]
        request = dict(
            ids=batch.input_ids.flatten().tolist(),
            mask=batch.attention_mask.flatten().tolist(),
            shape=[size, tokens],
            words=words.tolist(),
            schema=schema,
        )
        with lock:
            worker.stdin.write(json.dumps(request).encode() + b"\n")
            worker.stdin.flush()
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError("Vulkan worker exited before returning span scores")
            header = json.loads(line)
            dims = header["dims"]
            if dims != [size, len(schema[0]) - 1, max(lengths), self.config.max_width]:
                raise ValueError(f"Unexpected span tensor dimensions {dims}")
            raw = worker.stdout.read(4 * int(np.prod(dims)))
        logits = torch.from_numpy(np.frombuffer(raw, dtype=np.float32).copy().reshape(dims))
        counts = np.array(header["counts"]).reshape(header["countDims"]).argmax(-1)
        results = []
        for i, length in enumerate(lengths):
            scores = logits[i : i + 1, :, :length]
            invalid = torch.arange(length)[:, None] + torch.arange(scores.shape[-1]) >= length
            scores.masked_fill_(invalid, -float("inf"))
            result = {}
            fields = batch.schema_tokens_list[i][0]
            self._extract_span_result(
                result,
                fields[2].split(" [DESCRIPTION] ")[0],
                "entities",
                scores,
                int(counts[i]),
                fields,
                batch.text_tokens[i],
                len(batch.start_mappings[i]),
                batch.original_texts[i],
                batch.start_mappings[i],
                batch.end_mappings[i],
                threshold,
                metadata_list[i],
                {},
                include_confidence,
                include_spans,
            )
            results.append(result)
        if on_batch:
            on_batch(size, tokens)
        return results

    model._extract_from_batch = MethodType(extract, model)
    try:
        yield model
    finally:
        model._extract_from_batch = original
        worker.stdin.close()
        try:
            worker.wait(timeout=15)
        except subprocess.TimeoutExpired:
            worker.kill()
            worker.wait()
        worker.stdout.close()
