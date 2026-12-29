"""Command line interface for gguffit."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

from . import __version__
from .calc import (
    GIB,
    KV_BYTES_PER_ELEM,
    STANDARD_CONTEXTS,
    ModelShape,
    gib,
    kv_cache_bytes,
    max_context,
    parse_params,
    preset_shape,
    recommended_num_ctx,
    weights_bytes_from_params,
    FILE_TYPE_NAMES,
)
from .gguf import GGUFError, parse_gguf, split_shard_paths

DEFAULT_OVERHEAD_GIB = 0.5


def build_parser():
    parser = argparse.ArgumentParser(
        prog="gguffit",
        description="Estimate how much VRAM a GGUF/Ollama model needs, "
        "and what context length fits your GPU.",
    )
    parser.add_argument(
        "model",
        nargs="?",
        help="path to a .gguf file (omit to estimate from --params/--quant)",
    )
    parser.add_argument(
        "--params",
        help="parameter count without a file, e.g. 8b, 7.6b, 800m",
    )
    parser.add_argument(
        "--quant",
        default="q4_k_m",
        help="quantization for the --params estimate (default: q4_k_m)",
    )
    parser.add_argument(
        "--vram",
        type=float,
        metavar="GIB",
        help="VRAM budget in GiB, e.g. 12 for a 12 GB card",
    )
    parser.add_argument(
        "--kv-type",
        choices=sorted(KV_BYTES_PER_ELEM),
        default="f16",
        help="KV cache type used for the max-context recommendation "
        "(default: f16, Ollama's default; q8_0/q4_0 need "
        "OLLAMA_KV_CACHE_TYPE set)",
    )
    parser.add_argument(
        "--contexts",
        help="comma-separated context lengths for the table "
        "(default: 2048,4096,8192,16384,32768,65536,131072)",
    )
    parser.add_argument(
        "--overhead",
        type=float,
        default=DEFAULT_OVERHEAD_GIB,
        metavar="GIB",
        help="extra VRAM reserved for CUDA context and compute buffers "
        f"(default: {DEFAULT_OVERHEAD_GIB} GiB)",
    )
    parser.add_argument(
        "--reserve-gb",
        type=float,
        default=0.0,
        metavar="GIB",
        help="VRAM already used by the desktop / other apps, in GiB; "
        "subtracted from the --vram budget before the fit and "
        "max-context calculation (default: 0)",
    )
    parser.add_argument("--layers", type=int, help="override layer (block) count")
    parser.add_argument("--kv-heads", type=int, help="override KV head count")
    parser.add_argument("--head-dim", type=int, help="override head dimension")
    parser.add_argument("--json", action="store_true", help="print JSON instead")
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="print one key=value verdict line instead of the table",
    )
    parser.add_argument(
        "--version", action="version", version=f"gguffit {__version__}"
    )
    return parser


def shape_from_gguf(info, args):
    layers = args.layers or info.arch_value("block_count")
    # Some GGUFs omit head_count_kv when it equals head_count (plain
    # multi-head attention); fall back to that instead of erroring.
    kv_heads = (
        args.kv_heads
        or info.arch_value("attention.head_count_kv")
        or info.arch_value("attention.head_count")
    )
    head_count = info.arch_value("attention.head_count")
    embedding = info.arch_value("embedding_length")
    head_dim = args.head_dim or info.arch_value("attention.key_length")
    value_dim = info.arch_value("attention.value_length")
    if not head_dim and embedding and head_count:
        head_dim = embedding // head_count
    missing = []
    if not layers:
        missing.append("block_count (--layers)")
    if not kv_heads:
        missing.append("attention.head_count_kv (--kv-heads)")
    if not head_dim:
        missing.append("attention.key_length / embedding_length (--head-dim)")
    if missing:
        raise GGUFError(
            "metadata is missing what the KV cache estimate needs: "
            + ", ".join(missing)
            + ". Pass the overrides manually."
        )
    return ModelShape(
        layers=int(layers),
        kv_heads=int(kv_heads),
        head_dim=int(head_dim),
        value_dim=int(value_dim) if value_dim else None,
        source="GGUF metadata",
    )


def table_rows(shape, contexts, weights_bytes, overhead_bytes):
    """Context table rows, with the per-token KV cost computed once.

    KV bytes are linear in context, so the shape math
    (layers * kv_heads * kv_dims * bytes/elem) runs once per KV type
    instead of once per (context, KV type) cell.
    """
    elems_per_token = shape.layers * shape.kv_heads * shape.kv_dims
    per_token = {t: elems_per_token * KV_BYTES_PER_ELEM[t]
                 for t in ("f16", "q8_0", "q4_0")}
    base = weights_bytes + overhead_bytes
    rows = []
    for ctx in contexts:
        row = {"context": ctx}
        for kv_type, token_bytes in per_token.items():
            kv = token_bytes * ctx
            row[f"kv_{kv_type}_gib"] = round(gib(kv), 3)
            row[f"total_{kv_type}_gib"] = round(gib(base + kv), 3)
        rows.append(row)
    return rows


def collect(args):
    """Resolve model info into a plain dict used by both output formats."""
    if not math.isfinite(args.reserve_gb) or args.reserve_gb < 0:
        raise ValueError("--reserve-gb must be a non-negative number of GiB")
    if args.vram is not None and (not math.isfinite(args.vram) or args.vram <= 0):
        raise ValueError("--vram must be a positive number of GiB")
    if not math.isfinite(args.overhead) or args.overhead < 0:
        raise ValueError("--overhead must be a non-negative number of GiB")
    for flag, value in (("--layers", args.layers),
                        ("--kv-heads", args.kv_heads),
                        ("--head-dim", args.head_dim)):
        if value is not None and value <= 0:
            raise ValueError(f"{flag} must be a positive integer")
    if args.model and args.params:
        raise ValueError(
            "give either a .gguf file or --params, not both "
            "(the file would silently win and --params/--quant be ignored)")
    if args.json and args.quiet:
        raise ValueError("--json and --quiet cannot be combined")
    result = {
        "overhead_gib": args.overhead,
        "reserve_gib": args.reserve_gb,
        "kv_type": args.kv_type,
    }
    if args.model:
        # Split GGUF (model-00001-of-00003.gguf, ...): sum every shard,
        # whichever one was given. Only the first shard carries the
        # general metadata, so that is the one parsed. A missing shard
        # is an error, never a partial weights figure.
        shards = split_shard_paths(args.model)
        info = parse_gguf(shards[0] if shards else args.model)
        shape = shape_from_gguf(info, args)
        file_type = info.get("general.file_type")
        # File size is the practical weights figure: it includes the
        # tokenizer and metadata, which also end up in memory.
        weights_bytes = info.file_size
        weights_note = "file size (weights + tokenizer + metadata)"
        tensor_count = info.tensor_count
        if shards:
            declared = info.get("split.count")
            if isinstance(declared, int) and declared != len(shards):
                raise GGUFError(
                    f"split metadata in '{shards[0]}' says {declared} "
                    f"shards, but the file name says {len(shards)}; "
                    "the shards do not belong to the same set"
                )
            try:
                weights_bytes = sum(os.path.getsize(p) for p in shards)
            except OSError as exc:
                raise GGUFError(
                    f"cannot read a split shard: {exc.strerror or exc}"
                ) from exc
            weights_note = (
                "sum of all shards (weights + tokenizer + metadata)"
            )
            # The first shard's header counts only its own tensors; the
            # split metadata carries the total for the whole model.
            total_tensors = info.get("split.tensors.count")
            if isinstance(total_tensors, int) and total_tensors > 0:
                tensor_count = total_tensors
            result["split"] = {
                "shard_count": len(shards),
                "shards": shards,
                "total_bytes": weights_bytes,
            }
        result.update(
            source="file",
            path=args.model,
            name=info.get("general.name"),
            architecture=info.architecture,
            gguf_version=info.version,
            tensor_count=tensor_count,
            quant=FILE_TYPE_NAMES.get(file_type),
            context_length=info.arch_value("context_length"),
            embedding_length=info.arch_value("embedding_length"),
            head_count=info.arch_value("attention.head_count"),
            weights_bytes=weights_bytes,
            weights_note=weights_note,
        )
    elif args.params:
        params = parse_params(args.params)
        shape = preset_shape(params)
        if args.layers:
            shape.layers = args.layers
        if args.kv_heads:
            shape.kv_heads = args.kv_heads
        if args.head_dim:
            shape.head_dim = args.head_dim
        result.update(
            source="params",
            params=params,
            quant=args.quant.lower(),
            weights_bytes=weights_bytes_from_params(params, args.quant),
            weights_note=f"estimated from {args.params} params at "
            f"{args.quant.lower()}",
        )
    else:
        raise ValueError(
            "give a .gguf file, or estimate without one: "
            "gguffit --params 8b --quant q4_k_m --vram 12"
        )

    if args.contexts:
        try:
            contexts = [int(c) for c in args.contexts.split(",") if c.strip()]
        except ValueError:
            raise ValueError(
                f"cannot parse --contexts '{args.contexts}' "
                "(example: --contexts 4096,8192,32768)"
            ) from None
        if not contexts or any(c <= 0 for c in contexts):
            raise ValueError("--contexts values must be positive integers")
        contexts = sorted(set(contexts))
    else:
        contexts = [c for c in STANDARD_CONTEXTS if c <= 131072]

    overhead_bytes = args.overhead * GIB
    rows = table_rows(shape, contexts, result["weights_bytes"], overhead_bytes)

    result.update(
        shape={
            "layers": shape.layers,
            "kv_heads": shape.kv_heads,
            "head_dim": shape.head_dim,
            "value_dim": shape.value_dim,
            "source": shape.source,
        },
        weights_gib=round(gib(result["weights_bytes"]), 3),
        table=rows,
    )

    if args.vram:
        # The reserve is VRAM the desktop / other apps already hold, so it
        # comes off the budget; the model totals in the table are unchanged.
        usable_gib = max(args.vram - args.reserve_gb, 0.0)
        raw_max = max_context(
            result["weights_bytes"],
            overhead_bytes,
            usable_gib * GIB,
            shape,
            args.kv_type,
        )
        result["vram_gib"] = args.vram
        result["usable_vram_gib"] = round(usable_gib, 3)
        result["max_context"] = raw_max
        # Never recommend beyond the context the model was trained
        # for, even when VRAM would allow more.
        trained = result.get("context_length")
        cap = trained if isinstance(trained, int) and trained > 0 else None
        result["recommended_num_ctx"] = recommended_num_ctx(
            min(raw_max, cap) if cap else raw_max)
        result["fits"] = raw_max > 0
    return result


def print_text(r):
    if r["source"] == "file":
        title = r.get("name") or r["path"]
        print(title)
        details = [f"file: {r['path']}"]
        if r.get("architecture"):
            details.append(f"architecture: {r['architecture']}")
        if r.get("quant"):
            details.append(f"quantization: {r['quant']}")
        details.append(f"gguf version: {r['gguf_version']}")
        details.append(f"tensors: {r['tensor_count']}")
        if r.get("split"):
            details.append(f"split: {r['split']['shard_count']} shards")
        if r.get("context_length"):
            details.append(f"trained context: {r['context_length']}")
        print("  " + ", ".join(details))
    else:
        print(f"estimate for {r['params'] / 1e9:g}B params, {r['quant']}")
    shape = r["shape"]
    print(
        f"  layers: {shape['layers']}, kv heads: {shape['kv_heads']}, "
        f"head dim: {shape['head_dim']} ({shape['source']})"
    )
    print(f"  weights: {r['weights_gib']:.2f} GiB ({r['weights_note']})")
    print(f"  overhead reserve: {r['overhead_gib']:.2f} GiB")
    if r.get("reserve_gib"):
        print(
            f"  desktop reserve: {r['reserve_gib']:.2f} GiB "
            "(subtracted from the VRAM budget)"
        )
    print()
    print(f"{'context':>9} {'KV f16':>9} {'total f16':>10} "
          f"{'total q8_0':>11} {'total q4_0':>11}")
    for row in r["table"]:
        marker = ""
        if "vram_gib" in r:
            fits = row[f"total_{r['kv_type']}_gib"] <= r["usable_vram_gib"]
            marker = "  fits" if fits else "  over"
        print(
            f"{row['context']:>9} {row['kv_f16_gib']:>8.2f}G "
            f"{row['total_f16_gib']:>9.2f}G {row['total_q8_0_gib']:>10.2f}G "
            f"{row['total_q4_0_gib']:>10.2f}G{marker}"
        )
    if "vram_gib" in r:
        print()
        if r["fits"]:
            budget = f"{r['vram_gib']:g} GiB"
            if r.get("reserve_gib"):
                budget += (
                    f" ({r['usable_vram_gib']:g} GiB usable after the "
                    f"{r['reserve_gib']:g} GiB desktop reserve)"
                )
            print(
                f"On {budget} with {r['kv_type']} KV cache: "
                f"max context ~{r['max_context']} tokens."
            )
            print(
                f"Recommended Ollama num_ctx: {r['recommended_num_ctx']}"
            )
            if r["kv_type"] != "f16":
                print(
                    f"Note: {r['kv_type']} KV cache needs "
                    f"OLLAMA_KV_CACHE_TYPE={r['kv_type']} (and flash "
                    "attention enabled) in Ollama."
                )
        else:
            if r.get("reserve_gib"):
                budget = (
                    f"the {r['usable_vram_gib']:g} GiB usable VRAM "
                    f"({r['vram_gib']:g} GiB minus the "
                    f"{r['reserve_gib']:g} GiB desktop reserve)"
                )
            else:
                budget = f"{r['vram_gib']:g} GiB"
            print(
                f"Weights + overhead alone exceed {budget}; "
                "this model will not fully fit. Use a smaller "
                "quantization, a smaller model, or partial GPU offload."
            )
    print()
    print("Estimate only: real usage varies with CUDA context, compute "
          "buffers and fragmentation. Leave headroom.")


def print_quiet(r):
    """One parseable verdict line: fits/over, or weights without a budget."""
    parts = [f"weights={r['weights_gib']:.2f}GiB", f"kv={r['kv_type']}"]
    if "vram_gib" in r:
        parts.insert(0, "fits" if r["fits"] else "over")
        parts.append(f"vram={r['vram_gib']:g}GiB")
        if r.get("reserve_gib"):
            parts.append(f"usable={r['usable_vram_gib']:g}GiB")
        parts.append(f"max_context={r['max_context']}")
        parts.append(f"recommended_num_ctx={r['recommended_num_ctx']}")
    print(" ".join(parts))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result = collect(args)
    except (GGUFError, ValueError) as exc:
        print(f"gguffit: error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        printable = {k: v for k, v in result.items() if k != "weights_bytes"}
        print(json.dumps(printable, indent=2))
    elif args.quiet:
        print_quiet(result)
    else:
        print_text(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
