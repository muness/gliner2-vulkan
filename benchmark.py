"""Time completed extractions and verify varying token lengths against PyTorch."""

import argparse
import ast
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch
from gliner2 import AutoExtractor

from engine import open_engine


def fixture(path):
    keys = {"texts_batch", "ents", "long_text"}
    return {
        node.targets[0].id: ast.literal_eval(node.value)
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id in keys
    }


def entities(rows, with_spans=False):
    def key(value):
        return (value["start"], value["end"], value["text"]) if with_spans else value

    return [
        {
            label: sorted(map(key, values))
            for label, values in row["entities"].items()
            if values
        }
        for row in rows
    ]


def benchmark(args):
    if not __debug__:
        raise RuntimeError("Parity checks require Python assertions")
    f = fixture(args.fixture)
    texts, labels = f["texts_batch"], f["ents"]
    edited = [s.replace("Apple", "Tesla").replace("Google", "Amazon") for s in texts]
    cases = [
        ("published", texts, labels, 8),
        ("short", ["Google hired Tim Cook."], ["company", "person"], 1),
        ("long", [f["long_text"] * 2], labels, 1),
        ("mixed", [texts[0], f["long_text"], texts[3]], labels[:3], 3),
        ("edited", edited, labels, 8),
        ("partial_batch", texts[:5], labels, 2),
    ]
    cpu = AutoExtractor.from_pretrained(
        str(args.checkpoint), map_location="cpu", local_files_only=True
    ).eval()
    with torch.inference_mode():
        expected = {
            name: entities(
                cpu.batch_extract_entities(
                    rows, keys, batch_size=size, include_spans=True
                ),
                True,
            )
            for name, rows, keys, size in cases
        }
        reference = entities(cpu.batch_extract_entities(texts, labels, batch_size=8))
    entity_count = sum(len(values) for row in reference for values in row.values())
    assert entity_count > 0
    if args.expected_entities is not None:
        assert entity_count == args.expected_entities, entity_count
    assert expected["edited"] != expected["published"]
    del cpu

    shapes = []
    checks = []
    samples = []
    cold = perf_counter()
    with open_engine(
        args.checkpoint, args.graphs, args.node, lambda b, n: shapes.append([b, n])
    ) as engine:
        for i in range(110):
            start = perf_counter()
            result = engine.batch_extract_entities(texts, labels, batch_size=8)
            elapsed = (perf_counter() - start) * 1000
            if i == 0:
                first_ms = (perf_counter() - cold) * 1000
            assert entities(result) == reference and shapes[-1] == [8, 36], i
            if i >= 10:
                samples.append(elapsed)
        assert len(shapes) == 110
        for name, rows, keys, size in cases:
            shapes.clear()
            result = engine.batch_extract_entities(
                rows, keys, batch_size=size, include_spans=True
            )
            actual = entities(result, True)
            assert actual == expected[name], (name, actual, expected[name])
            assert sum(b for b, n in shapes) == len(rows), (name, shapes)
            checks.append(
                dict(
                    case=name,
                    shapes=shapes.copy(),
                    spans=sum(len(v) for r in actual for v in r.values()),
                )
            )
    return dict(
        model=args.model,
        encoder="fused-vulkan"
        if (args.graphs / "encoder-v1.json").is_file()
        else "onnx-webgpu",
        target_ms=35,
        first_call_including_load_ms=first_ms,
        warmups=10,
        timed_calls=len(samples),
        entities_per_call=entity_count,
        mean_ms=statistics.mean(samples),
        median_ms=statistics.median(samples),
        calls_at_or_below_target=sum(ms <= 35 for ms in samples),
        checks=checks,
        samples_ms=samples,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "graphs", "fixture", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--node", default="node")
    parser.add_argument("--model", default="fastino/gliner2-base-v1")
    parser.add_argument("--expected-entities", type=int)
    args = parser.parse_args()
    data = benchmark(args)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print({k: v for k, v in data.items() if k != "samples_ms"})
