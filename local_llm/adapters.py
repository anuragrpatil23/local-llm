"""A copy of a saved LoRA adapter with its weights renamed, for an engine that names the model's
layers differently from the model the adapter was trained on.

PEFT saves an adapter as adapter_config.json and adapter_model.safetensors, each weight named
after the layer it belongs to (base_model.model.model.layers.3.mlp.down_proj.lora_A.weight). An
adapter trained on one form of a model (the text model) names its layers as that form does; the
engine may load another form (the picture-and-text model), whose same layers sit elsewhere
(model.language_model.layers.3...). A weight whose name finds no layer is skipped without an
error, and the adapter then acts as if switched off, so the names are changed in a copy first.

The copy is made without torch: a safetensors file is an 8-byte length, a JSON header naming
every tensor and where its bytes are, and then the bytes. Only the header's names change; the
bytes are copied as they are, so every weight is exactly the saved one. The original is never
changed.
"""

import json
import os
import re
import shutil
import struct

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
METADATA = "__metadata__"


def read_header(path):
    """A safetensors file's header and where its tensor bytes start: (header, offset)."""
    with open(path, "rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    return header, 8 + length


def weight_names(folder):
    """The names of a saved adapter's weights."""
    header, _ = read_header(os.path.join(folder, WEIGHTS))
    return [k for k in header if k != METADATA]


def renamed(name, renames):
    """A weight's name after the first of renames, (pattern, replacement) pairs, that matches."""
    for pattern, replacement in renames:
        new, count = re.subn(pattern, replacement, name)
        if count:
            return new
    return name


def copy_renamed(adapter, dest, renames):
    """Copy an adapter to dest (a new folder), its weights renamed.

    Args:
        adapter: the saved adapter's folder (adapter_config.json, adapter_model.safetensors).
        dest: a folder that doesn't exist yet.
        renames: (pattern, replacement) pairs, regular expressions over the full saved names;
            each name takes the first that matches, and a name none matches is kept.

    Returns:
        {old name: new name} for every weight.

    Raises:
        ValueError: when two weights would get the same name.
    """
    source = os.path.join(adapter, WEIGHTS)
    header, start = read_header(source)
    names = {k: renamed(k, renames) for k in header if k != METADATA}
    if len(set(names.values())) != len(names):
        raise ValueError(f"renaming {adapter} gives two weights one name")
    new = {METADATA: header[METADATA]} if METADATA in header else {}
    new.update({names[k]: v for k, v in header.items() if k != METADATA})
    text = json.dumps(new, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)  # the header is padded to 8 bytes, as safetensors writes it
    os.makedirs(dest)
    shutil.copyfile(os.path.join(adapter, CONFIG), os.path.join(dest, CONFIG))
    with open(source, "rb") as src, open(os.path.join(dest, WEIGHTS), "wb") as out:
        out.write(struct.pack("<Q", len(text)))
        out.write(text)
        src.seek(start)
        shutil.copyfileobj(src, out)
    return names
