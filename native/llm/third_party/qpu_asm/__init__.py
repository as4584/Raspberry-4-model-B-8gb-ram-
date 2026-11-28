"""QPU (VideoCore VI / V3D 4.2) assembler, vendored from Idein py-videocore6 (MIT).

Only assembler.py is vendored. That file is MIT-licensed (Broadcom 2016, Idein 2019-2020).
py-videocore6's driver modules are GPL-2.0 and are NOT used or copied here: the runtime
driver in native/llm/v3d.c is written from the Linux v3d uapi header and Mesa (both MIT).
Upstream: https://github.com/Idein/py-videocore6 @ 175741a389348a739a7d2bf559b9d302d7e390a9
"""
from .assembler import AssembleError, Assembly, Register, assemble, get_label_positions, qpu  # noqa: F401
