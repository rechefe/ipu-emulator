//! The machine state the slot handlers act on.

/// Why the program stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Halt {
    /// A HALT word retired at `pc`.
    Halted { pc: u32 },
    /// The word at `pc` faulted with `fault` (F-n is `n`).
    Faulted { pc: u32, fault: u8 },
}

/// One IPU: what its handlers read and write.
#[derive(Clone, Debug, Default)]
pub struct Ipu {
    /// The program counter.
    pub pc: u32,
    /// Set when a HALT word retires or a word faults; `None` while the program runs.
    pub halt: Option<Halt>,
}
