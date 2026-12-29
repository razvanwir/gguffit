import io
import json
import os
import struct
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

from gguffit.calc import (
    GIB,
    ModelShape,
    kv_cache_bytes,
    max_context,
    parse_params,
    preset_shape,
    recommended_num_ctx,
    weights_bytes_from_params,
)
from gguffit import __version__
from gguffit.cli import main, table_rows
from gguffit.gguf import GGUFError, parse_gguf, split_shard_paths

# GGUF metadata value types used by the synthetic builder below.
U32, F32, BOOL, STRING, ARRAY, U64 = 4, 6, 7, 8, 9, 10


def gguf_string(text):
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def build_gguf(path, metadata, version=3, tensor_count=291, magic=b"GGUF",
               pad_bytes=0):
    """Write a synthetic GGUF file: header + metadata, no tensor data."""
    out = [magic, struct.pack("<IQQ", version, tensor_count, len(metadata))]
    for key, (value_type, value) in metadata.items():
        out.append(gguf_string(key))
        out.append(struct.pack("<I", value_type))
        if value_type == STRING:
            out.append(gguf_string(value))
        elif value_type == U32:
            out.append(struct.pack("<I", value))
        elif value_type == U64:
            out.append(struct.pack("<Q", value))
        elif value_type == F32:
            out.append(struct.pack("<f", value))
        elif value_type == BOOL:
            out.append(struct.pack("<B", int(value)))
        elif value_type == ARRAY:
            elem_type, items = value
            out.append(struct.pack("<IQ", elem_type, len(items)))
            for item in items:
                if elem_type == STRING:
                    out.append(gguf_string(item))
                elif elem_type == U32:
                    out.append(struct.pack("<I", item))
                else:
                    raise AssertionError(elem_type)
        else:
            raise AssertionError(value_type)
    out.append(b"\0" * pad_bytes)
    with open(path, "wb") as fh:
        fh.write(b"".join(out))


def llama_8b_metadata():
    return {
        "general.architecture": (STRING, "llama"),
        "general.name": (STRING, "Example 8B Instruct"),
        "general.file_type": (U32, 15),  # Q4_K_M
        "llama.context_length": (U32, 131072),
        "llama.embedding_length": (U32, 4096),
        "llama.block_count": (U32, 32),
        "llama.attention.head_count": (U32, 32),
        "llama.attention.head_count_kv": (U32, 8),
        "llama.attention.layer_norm_rms_epsilon": (F32, 1e-5),
        "tokenizer.ggml.model": (STRING, "gpt2"),
        # A vocabulary-sized array: must be skipped, not stored.
        "tokenizer.ggml.tokens": (ARRAY, (STRING, [f"tok{i}" for i in range(6000)])),
        "tokenizer.ggml.token_type": (ARRAY, (U32, [1] * 6000)),
    }


class TempFileMixin:
    def make_file(self, **kwargs):
        fd, path = tempfile.mkstemp(suffix=".gguf")
        os.close(fd)
        self.addCleanup(os.unlink, path)
        build_gguf(path, **kwargs)
        return path


class TestParseGGUF(TempFileMixin, unittest.TestCase):
    def test_parses_header_and_metadata(self):
        path = self.make_file(metadata=llama_8b_metadata())
        info = parse_gguf(path)
        self.assertEqual(info.version, 3)
        self.assertEqual(info.tensor_count, 291)
        self.assertEqual(info.architecture, "llama")
        self.assertEqual(info.get("general.name"), "Example 8B Instruct")
        self.assertEqual(info.arch_value("block_count"), 32)
        self.assertEqual(info.arch_value("attention.head_count_kv"), 8)
        self.assertEqual(info.arch_value("context_length"), 131072)
        self.assertAlmostEqual(
            info.arch_value("attention.layer_norm_rms_epsilon"), 1e-5, places=8
        )

    def test_large_arrays_are_skipped_not_stored(self):
        path = self.make_file(metadata=llama_8b_metadata())
        info = parse_gguf(path)
        self.assertNotIn("tokenizer.ggml.tokens", info.metadata)
        self.assertNotIn("tokenizer.ggml.token_type", info.metadata)
        # Keys after the big arrays would still parse; here they are last,
        # so just confirm the earlier keys survived.
        self.assertEqual(info.get("tokenizer.ggml.model"), "gpt2")

    def test_small_arrays_are_kept(self):
        meta = {"general.architecture": (STRING, "llama"),
                "llama.rope.dimension_sections": (ARRAY, (U32, [16, 24, 24, 0]))}
        info = parse_gguf(self.make_file(metadata=meta))
        self.assertEqual(info.arch_value("rope.dimension_sections"), [16, 24, 24, 0])

    def test_invalid_magic(self):
        path = self.make_file(metadata={}, magic=b"NOPE")
        with self.assertRaisesRegex(GGUFError, "not a GGUF file"):
            parse_gguf(path)

    def test_truncated_file(self):
        path = self.make_file(metadata=llama_8b_metadata())
        with open(path, "r+b") as fh:
            fh.truncate(40)
        with self.assertRaisesRegex(GGUFError, "truncated or corrupt"):
            parse_gguf(path)

    def test_unsupported_version(self):
        path = self.make_file(metadata={}, version=1)
        with self.assertRaisesRegex(GGUFError, "unsupported GGUF version 1"):
            parse_gguf(path)

    def test_missing_file(self):
        with self.assertRaisesRegex(GGUFError, "cannot read"):
            parse_gguf("/nonexistent/model.gguf")

    def test_tiny_file(self):
        fd, path = tempfile.mkstemp()
        os.write(fd, b"GGUF")
        os.close(fd)
        self.addCleanup(os.unlink, path)
        with self.assertRaisesRegex(GGUFError, "too small"):
            parse_gguf(path)


class TestCalc(unittest.TestCase):
    def setUp(self):
        # 8B-class shape: 32 layers, 8 KV heads, head dim 128.
        self.shape = ModelShape(layers=32, kv_heads=8, head_dim=128)

    def test_kv_cache_f16_known_value(self):
        # 2 * 32 * 8 * 128 * 8192 tokens * 2 bytes = exactly 1 GiB.
        self.assertEqual(kv_cache_bytes(self.shape, 8192, "f16"), GIB)

    def test_kv_cache_quantized_types(self):
        self.assertAlmostEqual(
            kv_cache_bytes(self.shape, 8192, "q8_0") / GIB, 0.53125
        )
        self.assertAlmostEqual(
            kv_cache_bytes(self.shape, 8192, "q4_0") / GIB, 0.28125
        )

    def test_kv_cache_unknown_type(self):
        with self.assertRaisesRegex(ValueError, "unknown KV type"):
            kv_cache_bytes(self.shape, 8192, "q2_k")

    def test_weights_from_params(self):
        # 8e9 params at q4_k_m (4.85 bits/weight) = 4.85e9 bytes.
        self.assertAlmostEqual(weights_bytes_from_params(8e9, "q4_k_m"), 4.85e9)
        with self.assertRaisesRegex(ValueError, "unknown quantization"):
            weights_bytes_from_params(8e9, "q9_z")

    def test_parse_params(self):
        self.assertEqual(parse_params("8b"), 8e9)
        self.assertEqual(parse_params("7.6B"), 7.6e9)
        self.assertEqual(parse_params("800m"), 800e6)
        with self.assertRaises(ValueError):
            parse_params("eight billion")

    def test_preset_shape_8b(self):
        shape = preset_shape(8e9)
        self.assertEqual((shape.layers, shape.kv_heads, shape.head_dim), (32, 8, 128))

    def test_max_context_and_recommendation(self):
        weights = weights_bytes_from_params(8e9, "q4_k_m")
        raw = max_context(weights, 0.5 * GIB, 12 * GIB, self.shape, "f16")
        # Free for KV: 12 - 4.517 - 0.5 = ~6.98 GiB; f16 KV is 128 KiB/token.
        self.assertTrue(32768 < raw < 65536)
        self.assertEqual(recommended_num_ctx(raw), 32768)
        raw_q8 = max_context(weights, 0.5 * GIB, 12 * GIB, self.shape, "q8_0")
        self.assertEqual(recommended_num_ctx(raw_q8), 65536)

    def test_max_context_weights_do_not_fit(self):
        self.assertEqual(
            max_context(20 * GIB, 0.5 * GIB, 12 * GIB, self.shape), 0
        )
        self.assertEqual(recommended_num_ctx(0), 0)
        self.assertEqual(recommended_num_ctx(1500), 1280)


class TestCLI(TempFileMixin, unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_params_mode_json(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--quant", "q4_k_m", "--vram", "12", "--json"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["recommended_num_ctx"], 32768)
        self.assertTrue(data["fits"])
        row_8k = next(r for r in data["table"] if r["context"] == 8192)
        self.assertEqual(row_8k["kv_f16_gib"], 1.0)

    def test_file_mode_text(self):
        # Pad the synthetic file to a plausible weights size is wasteful;
        # instead check the header-derived output lines.
        path = self.make_file(metadata=llama_8b_metadata())
        code, out, _ = self.run_cli([path, "--vram", "12"])
        self.assertEqual(code, 0)
        self.assertIn("Example 8B Instruct", out)
        self.assertIn("quantization: q4_k_m", out)
        self.assertIn("layers: 32, kv heads: 8, head dim: 128", out)
        self.assertIn("Recommended Ollama num_ctx:", out)

    def test_file_mode_q8_recommendation_note(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--vram", "12", "--kv-type", "q8_0"]
        )
        self.assertEqual(code, 0)
        self.assertIn("num_ctx: 65536", out)
        self.assertIn("OLLAMA_KV_CACHE_TYPE=q8_0", out)

    def test_invalid_file_is_clear_error(self):
        path = self.make_file(metadata={}, magic=b"NOPE")
        code, _, err = self.run_cli([path])
        self.assertEqual(code, 2)
        self.assertIn("not a GGUF file", err)

    def test_no_input_is_clear_error(self):
        code, _, err = self.run_cli([])
        self.assertEqual(code, 2)
        self.assertIn("--params 8b", err)

    def test_reserve_gb_json_reduces_usable_budget(self):
        base = ["--params", "8b", "--quant", "q4_k_m", "--vram", "12", "--json"]
        code, out, _ = self.run_cli(base)
        self.assertEqual(code, 0)
        baseline = json.loads(out)
        code, out, _ = self.run_cli(base + ["--reserve-gb", "1.5"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["reserve_gib"], 1.5)
        self.assertEqual(data["vram_gib"], 12)
        self.assertEqual(data["usable_vram_gib"], 10.5)
        # f16 KV for this shape is 128 KiB/token, so reserving 1.5 GiB
        # costs exactly 12288 tokens of max context.
        self.assertEqual(baseline["max_context"] - data["max_context"], 12288)
        self.assertEqual(data["recommended_num_ctx"], 32768)
        # The reserve comes off the budget, not into the model totals.
        self.assertEqual(data["table"], baseline["table"])
        # A larger reserve pushes the recommendation down a step.
        code, out, _ = self.run_cli(base + ["--reserve-gb", "4"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["usable_vram_gib"], 8)
        self.assertEqual(data["recommended_num_ctx"], 16384)

    def test_reserve_gb_text_and_table_marker(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--vram", "12", "--reserve-gb", "3.5"]
        )
        self.assertEqual(code, 0)
        self.assertIn("desktop reserve: 3.50 GiB", out)
        self.assertIn("8.5 GiB usable after the 3.5 GiB desktop reserve", out)
        lines = {line.split()[0]: line for line in out.splitlines()
                 if line.split() and line.split()[0].isdigit()}
        # 32768 total is 9.02 GiB: fits 12 GiB, but not the 8.5 GiB usable.
        self.assertTrue(lines["32768"].endswith("over"))
        self.assertTrue(lines["16384"].endswith("fits"))

    def test_reserve_gb_defaults_to_zero(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--vram", "12", "--json"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["reserve_gib"], 0.0)
        self.assertEqual(data["usable_vram_gib"], data["vram_gib"])
        code, out, _ = self.run_cli(["--params", "8b", "--vram", "12"])
        self.assertEqual(code, 0)
        self.assertNotIn("desktop reserve", out)

    def test_reserve_gb_exceeding_vram_does_not_fit(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--vram", "12", "--reserve-gb", "20", "--json"]
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["usable_vram_gib"], 0)
        self.assertFalse(data["fits"])
        self.assertEqual(data["max_context"], 0)
        self.assertEqual(data["recommended_num_ctx"], 0)
        code, out, _ = self.run_cli(
            ["--params", "8b", "--vram", "12", "--reserve-gb", "20"]
        )
        self.assertEqual(code, 0)
        self.assertIn(
            "0 GiB usable VRAM (12 GiB minus the 20 GiB desktop reserve)", out
        )
        self.assertIn("will not fully fit", out)

    def test_reserve_gb_invalid_values_are_clear_errors(self):
        for value in ("-1", "nan", "inf"):
            code, _, err = self.run_cli(
                ["--params", "8b", "--vram", "12", "--reserve-gb", value]
            )
            self.assertEqual(code, 2, value)
            self.assertIn("--reserve-gb", err)

    def test_invalid_numbers_are_clear_errors(self):
        # Regressions: negative/NaN VRAM, negative layers and negative
        # overhead used to produce nonsense verdicts (or a raw
        # "cannot convert float NaN" message) instead of an error.
        for argv in (
            ["--params", "8b", "--vram", "-1"],
            ["--params", "8b", "--vram", "0"],
            ["--params", "8b", "--vram", "nan"],
            ["--params", "8b", "--vram", "inf"],
            ["--params", "8b", "--layers", "-2", "--vram", "12"],
            ["--params", "8b", "--kv-heads", "0"],
            ["--params", "8b", "--overhead", "-100", "--vram", "12"],
            ["--params", "8b", "--json", "--quiet"],
        ):
            code, _, err = self.run_cli(argv)
            self.assertEqual(code, 2, argv)
            self.assertIn("gguffit: error:", err)

    def test_model_and_params_together_is_an_error(self):
        path = self.make_file(metadata={})
        code, _, err = self.run_cli([path, "--params", "8b"])
        self.assertEqual(code, 2)
        self.assertIn("not both", err)

    def test_version(self):
        self.assertEqual(__version__, "0.4.0")

    def test_missing_metadata_suggests_overrides(self):
        path = self.make_file(
            metadata={"general.architecture": (STRING, "llama")}
        )
        code, _, err = self.run_cli([path])
        self.assertEqual(code, 2)
        self.assertIn("--layers", err)
        code, out, _ = self.run_cli(
            [path, "--layers", "32", "--kv-heads", "8", "--head-dim", "128"]
        )
        self.assertEqual(code, 0)
        self.assertIn("layers: 32", out)


class TestSplitGGUF(unittest.TestCase):
    """Split sets (model-00001-of-00003.gguf, ...): all shards summed.

    Only the first shard carries the general metadata, as in a real
    gguf-split set; the later shards get minimal split metadata only.
    """

    # Distinct shard sizes (MiB), large enough that the summed weights
    # figure differs from any single shard at 3-decimal GiB rounding.
    SHARD_MIB = (10, 20, 30)

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(self._cleanup)
        self.shards = [
            os.path.join(self.dir, f"model-{i:05d}-of-00003.gguf")
            for i in (1, 2, 3)
        ]
        first_meta = llama_8b_metadata()
        first_meta["split.no"] = (U32, 0)
        first_meta["split.count"] = (U32, 3)
        first_meta["split.tensors.count"] = (U32, 291)
        build_gguf(self.shards[0], metadata=first_meta, tensor_count=100)
        for i, path in enumerate(self.shards[1:], start=1):
            build_gguf(
                path,
                metadata={"split.no": (U32, i), "split.count": (U32, 3)},
                tensor_count=95,
            )
        for path, mib in zip(self.shards, self.SHARD_MIB):
            with open(path, "r+b") as fh:
                fh.truncate(mib * 1024 * 1024)
        self.total_bytes = sum(self.SHARD_MIB) * 1024 * 1024

    def _cleanup(self):
        for name in os.listdir(self.dir):
            os.unlink(os.path.join(self.dir, name))
        os.rmdir(self.dir)

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_split_shards_are_summed(self):
        code, out, _ = self.run_cli([self.shards[0], "--vram", "12", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["split"]["shard_count"], 3)
        self.assertEqual(data["split"]["shards"], self.shards)
        self.assertEqual(data["split"]["total_bytes"], self.total_bytes)
        self.assertEqual(
            data["weights_gib"], round(self.total_bytes / GIB, 3)
        )
        # Tensor total comes from split metadata, not shard 1's header.
        self.assertEqual(data["tensor_count"], 291)
        code, out, _ = self.run_cli([self.shards[0], "--vram", "12"])
        self.assertEqual(code, 0)
        self.assertIn("split: 3 shards", out)
        self.assertIn("sum of all shards", out)

    def test_second_shard_still_sums_all_and_reads_first_metadata(self):
        # Shard 2 alone has no architecture/shape metadata; the report
        # must come from shard 1 and still count every shard.
        code, out, _ = self.run_cli([self.shards[1], "--vram", "12", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["path"], self.shards[1])
        self.assertEqual(data["name"], "Example 8B Instruct")
        self.assertEqual(data["architecture"], "llama")
        self.assertEqual(data["split"]["total_bytes"], self.total_bytes)
        self.assertEqual(
            data["weights_gib"], round(self.total_bytes / GIB, 3)
        )

    def test_missing_shard_is_a_clean_error(self):
        os.unlink(self.shards[2])
        code, out, err = self.run_cli([self.shards[0], "--vram", "12"])
        self.assertEqual(code, 2)
        self.assertIn("missing shard", err)
        self.assertIn("model-00003-of-00003.gguf", err)
        self.assertNotIn("weights:", out)

    def test_missing_first_shard_is_a_clean_error(self):
        os.unlink(self.shards[0])
        code, _, err = self.run_cli([self.shards[1], "--vram", "12"])
        self.assertEqual(code, 2)
        self.assertIn("model-00001-of-00003.gguf", err)

    def test_invalid_shard_number_is_a_clean_error(self):
        path = os.path.join(self.dir, "model-00004-of-00003.gguf")
        build_gguf(path, metadata=llama_8b_metadata())
        code, _, err = self.run_cli([path])
        self.assertEqual(code, 2)
        self.assertIn("not a valid shard number", err)

    def test_non_split_file_is_unchanged(self):
        path = os.path.join(self.dir, "model.gguf")
        build_gguf(path, metadata=llama_8b_metadata())
        with open(path, "r+b") as fh:
            fh.truncate(10 * 1024 * 1024)
        self.assertIsNone(split_shard_paths(path))
        self.assertIsNone(
            split_shard_paths(os.path.join(self.dir, "model-1-of-3.gguf"))
        )
        code, out, _ = self.run_cli([path, "--vram", "12", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertNotIn("split", data)
        self.assertEqual(
            data["weights_gib"], round(10 * 1024 * 1024 / GIB, 3)
        )
        self.assertEqual(data["tensor_count"], 291)
        code, out, _ = self.run_cli([path, "--vram", "12"])
        self.assertEqual(code, 0)
        self.assertNotIn("split:", out)
        self.assertIn("file size (weights + tokenizer + metadata)", out)


class QuietAndTableTests(unittest.TestCase):
    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_quiet_fits_one_line(self):
        code, out, _ = self.run_cli(
            ["--params", "8b", "--quant", "q4_k_m", "--vram", "12", "--quiet"])
        self.assertEqual(code, 0)
        self.assertEqual(len(out.strip().splitlines()), 1)
        self.assertTrue(out.startswith("fits weights="), out)
        self.assertIn("kv=f16", out)
        self.assertIn("recommended_num_ctx=32768", out)

    def test_quiet_over_and_no_vram(self):
        code, out, _ = self.run_cli(
            ["--params", "70b", "--quant", "q4_k_m", "--vram", "12", "--quiet"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("over "), out)
        self.assertIn("max_context=0", out)
        code, out, _ = self.run_cli(["--params", "8b", "--quiet"])
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith("weights="), out)
        self.assertNotIn("max_context", out)

    def test_table_rows_match_kv_cache_bytes(self):
        shape = ModelShape(layers=32, kv_heads=8, head_dim=128, value_dim=64)
        weights, overhead = 5 * GIB, GIB // 2
        for row in table_rows(shape, [2048, 32768], weights, overhead):
            for kv_type in ("f16", "q8_0", "q4_0"):
                kv = kv_cache_bytes(shape, row["context"], kv_type)
                self.assertEqual(row[f"kv_{kv_type}_gib"], round(kv / GIB, 3))
                self.assertEqual(row[f"total_{kv_type}_gib"],
                                 round((weights + overhead + kv) / GIB, 3))


if __name__ == "__main__":
    unittest.main()
