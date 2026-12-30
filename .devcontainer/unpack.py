"""unpack.py ARCHIVE FOLDER: unpack Ollama without its graphics card libraries."""
import sys
import tarfile

import zstandard

SKIP = ("cuda", "vulkan", "mlx_", "rocm")
with open(sys.argv[1], "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as stream, \
        tarfile.open(fileobj=stream, mode="r|") as tar:
    for member in tar:
        if not any(word in member.name for word in SKIP):
            tar.extract(member, sys.argv[2], filter="data")
