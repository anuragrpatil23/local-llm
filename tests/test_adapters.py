"""local_llm.adapters: a renamed copy of a saved adapter, the weights' bytes unchanged."""

import json
import os
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from local_llm import adapters  # pylint: disable=wrong-import-position


def write_safetensors(path, tensors):
    """A safetensors file of uint8 tensors, {name: bytes}, written by hand."""
    header, data = {"__metadata__": {"format": "pt"}}, b""
    for name, raw in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [len(raw)],
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data += raw
    text = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(text)) + text + data)


def read_bytes(path):
    """A file's bytes."""
    with open(path, "rb") as f:
        return f.read()


def read_tensors(path):
    """{name: bytes} of a safetensors file of uint8 tensors."""
    header, start = adapters.read_header(path)
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read()
    return {
        k: data[v["data_offsets"][0] : v["data_offsets"][1]]
        for k, v in header.items()
        if k != adapters.METADATA
    }


class CopyRenamed(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()  # pylint: disable=consider-using-with
        self.src = os.path.join(self.tmp.name, "adapter")
        os.makedirs(self.src)
        with open(os.path.join(self.src, adapters.CONFIG), "w", encoding="utf-8") as f:
            json.dump({"r": 8}, f)
        self.tensors = {
            "base_model.model.model.layers.0.mlp.down_proj.lora_A.weight": b"\x01\x02\x03",
            "base_model.model.model.layers.0.mlp.down_proj.lora_B.weight": b"\x04\x05",
            "base_model.model.lm_head.lora_A.weight": b"\x06",
        }
        write_safetensors(os.path.join(self.src, adapters.WEIGHTS), self.tensors)

    def tearDown(self):
        self.tmp.cleanup()

    def test_names_change_and_bytes_stay(self):
        dest = os.path.join(self.tmp.name, "copy")
        before = read_bytes(os.path.join(self.src, adapters.WEIGHTS))
        names = adapters.copy_renamed(
            self.src,
            dest,
            [
                (
                    r"^base_model\.model\.model\.layers\.",
                    "base_model.model.model.language_model.layers.",
                )
            ],
        )
        got = read_tensors(os.path.join(dest, adapters.WEIGHTS))
        self.assertEqual(
            got,
            {
                "base_model.model.model.language_model.layers.0.mlp.down_proj.lora_A.weight": b"\x01\x02\x03",
                "base_model.model.model.language_model.layers.0.mlp.down_proj.lora_B.weight": b"\x04\x05",
                "base_model.model.lm_head.lora_A.weight": b"\x06",
            },
        )
        self.assertEqual(len(names), 3)
        header, start = adapters.read_header(os.path.join(dest, adapters.WEIGHTS))
        self.assertEqual(start % 8, 0)
        self.assertEqual(header["__metadata__"], {"format": "pt"})
        with open(os.path.join(dest, adapters.CONFIG), encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"r": 8})
        self.assertEqual(read_bytes(os.path.join(self.src, adapters.WEIGHTS)), before)

    def test_two_weights_one_name_refused(self):
        with self.assertRaises(ValueError):
            adapters.copy_renamed(
                self.src, os.path.join(self.tmp.name, "c"), [(r"lora_[AB]", "lora")]
            )

    def test_never_into_an_existing_folder(self):
        with self.assertRaises(FileExistsError):
            adapters.copy_renamed(self.src, self.src, [])

    def test_weight_names(self):
        self.assertEqual(sorted(adapters.weight_names(self.src)), sorted(self.tensors))


if __name__ == "__main__":
    unittest.main()
