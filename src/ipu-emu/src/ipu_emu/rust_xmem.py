"""The XMEM observers of the Rust backend (#347).

Rust keeps an event per XMEM read, per XMEM write and per row access while an
observer that hears them is attached; :class:`RustXmemObservers` takes them
from the extension's model and calls the observers with what the Python
backend gives them, in the same order. It delivers when the ``step``, ``run``
or ``debug_run`` that made the events returns, between the chunks of words a
run goes in Rust, and at each stop of a debug run (before its callback): not
during the word. ``ReferenceModel.observe_xmem_accesses`` states the contract.
The host's own XMEM writes are reported at once, as on the Python backend.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from ipu_emu.xmem_access import XmemAccess

__all__ = ["RustXmemObservers"]

#: A native row access: (word, pc, mnemonic, write, cr, base, lr, offset,
#: storage_row).
_NativeAccess = tuple[int, int, str, bool, int, int, int, int, int | None]
#: A native XMEM event: (address, size, write, None) of a read or a write,
#: (0, 0, False, access) of an access.
_NativeEvent = tuple[int, int, bool, _NativeAccess | None]


def _signed32(value: int) -> int:
    return value - (1 << 32) if value >= 1 << 31 else value


class RustXmemObservers:
    """The XMEM observers of one Rust model, in attach order.

    Args:
        native: The extension's model (``keep_events``, ``take_events`` and
            ``words_begun``).
    """

    def __init__(self, native: Any) -> None:
        self._native = native
        self._reads: list[Callable[[int, int], None]] = []
        self._writes: list[Callable[[int, int], None]] = []
        # An access observer with the number of words begun when it was attached.
        self._accesses: list[tuple[Callable[[XmemAccess], None], int]] = []
        # The word number of the access being delivered: an access observer
        # attached by a callback sees only later words, as on Python.
        self._delivering: int | None = None

    def observe_reads(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_reads``."""
        return self._attach(self._reads, callback)

    def observe_writes(self, callback: Callable[[int, int], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_writes``."""
        return self._attach(self._writes, callback)

    def observe_accesses(self, callback: Callable[[XmemAccess], None]) -> Callable[[], None]:
        """See ``ReferenceModel.observe_xmem_accesses``."""
        begun = self._native.words_begun() if self._delivering is None else self._delivering
        return self._attach(self._accesses, (callback, begun))

    def host_wrote(self, address: int, size: int) -> None:
        """Report the host's write of *size* bytes at *address*."""
        for callback in tuple(self._writes):
            callback(address, size)

    @contextmanager
    def then_deliver(self) -> Iterator[None]:
        """Deliver the events of the call into the extension in the block
        when it ends. If the block raised, its error is the one raised: a
        callback's error is kept as its context."""
        try:
            yield
        except BaseException as error:
            try:
                self.deliver()
            except Exception as callback_error:
                error.__context__ = callback_error
                error.__suppress_context__ = False
            raise
        self.deliver()

    def deliver(self) -> None:
        """Call the observers with the events kept since the last delivery, in order."""
        if not (self._reads or self._writes or self._accesses):
            return
        events: list[_NativeEvent] = self._native.take_events()
        try:
            for event in events:
                self._deliver_one(event)
        finally:
            self._delivering = None

    def _attach(self, observers: list[Any], entry: Any) -> Callable[[], None]:
        """Keep *entry* in *observers* until the returned function detaches it."""
        observers.append(entry)
        self._keep_events()

        def detach() -> None:
            for i, kept in enumerate(observers):
                if kept is entry:
                    del observers[i]
                    break
            self._keep_events()

        return detach

    def _keep_events(self) -> None:
        """Have Rust keep the XMEM events only while someone observes them."""
        self._native.keep_events(bool(self._reads or self._writes or self._accesses))

    def _deliver_one(self, event: _NativeEvent) -> None:
        address, size, write, access = event
        if access is None:
            if write:
                for written in tuple(self._writes):
                    written(address, size)
            elif size:
                for read in tuple(self._reads):
                    read(address, size)
            return
        word, pc, mnemonic, write, cr, base, lr, offset, storage_row = access
        self._delivering = word
        for callback, begun in tuple(self._accesses):
            if word > begun:
                callback(
                    XmemAccess(
                        cycle=word - begun - 1,
                        pc=pc,
                        mnemonic=mnemonic,
                        kind="write" if write else "read",
                        cr=cr,
                        base=_signed32(base),
                        lr=lr,
                        offset=_signed32(offset),
                        storage_row=storage_row,
                    )
                )
