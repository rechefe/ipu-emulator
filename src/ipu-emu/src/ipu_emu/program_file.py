"""A program as ``ReferenceModel.load_program`` takes it, checked once for
every backend: a program file's bytes, or its words as unsigned ints."""

from __future__ import annotations

from collections.abc import Sequence

from ipu_emu.errors import ConfigurationError
from ipu_emu.ipu_state import INST_MEM_SIZE
from ipu_isa.codec.word import unpack_words, word_bytes
from ipu_isa.view import isa

__all__ = ["program_words"]


def program_words(words: bytes | Sequence[int]) -> list[int]:
    """The words of a program.

    Args:
        words: A program file's bytes (``ipu-as`` ``.bin``), or its words as
            unsigned ints.

    Returns:
        One instruction word per instruction.

    Raises:
        ConfigurationError: The bytes are not whole words, a word is wider
            than the instruction word, or the program is larger than IMEM.
    """
    if isinstance(words, (bytes, bytearray)):
        width = word_bytes()
        if len(words) % width:
            raise ConfigurationError(
                f"a program file is whole {width}-byte words; this one has {len(words)} bytes"
            )
        checked = unpack_words(bytes(words))
    else:
        bits = isa().layout.word_bits()
        for word in words:
            if isinstance(word, bool) or not isinstance(word, int) or not 0 <= word < 1 << bits:
                raise ConfigurationError(f"{word!r} is not an unsigned {bits}-bit word")
        checked = list(words)
    if len(checked) > INST_MEM_SIZE:
        raise ConfigurationError(
            f"Program too large: {len(checked)} instructions (max {INST_MEM_SIZE})"
        )
    return checked
