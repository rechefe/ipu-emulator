//! Program words, decoded through the generated layout (`ipu_isa.codec.word`).

use crate::isa::{
    Field, ISSUE_ORDER, ISSUE_POSITIONS, InstructionSpec, IssuePosition, LRD_PAIRS, LrWrite,
    MAX_OPERANDS, Slot, WORD_BYTES,
};

/// One slot instance of a word, decoded: its instruction and its encoded
/// operand values, in assembly order (the rest are 0).
#[derive(Clone, Copy, Debug)]
pub struct DecodedOp {
    pub instruction: &'static InstructionSpec,
    pub operands: [u32; MAX_OPERANDS],
}

impl DecodedOp {
    /// Whether the op is its slot's NOP (a commit record leaves it out).
    pub fn is_nop(&self) -> bool {
        self.instruction.mnemonic == "NOP"
    }

    /// `(operand name, encoded value)` of each operand.
    pub fn fields(&self) -> impl Iterator<Item = (&'static str, u32)> + '_ {
        let names = self.instruction.operands.iter().map(|operand| operand.name);
        names.zip(self.operands.iter().copied())
    }

    /// The LRs an LR op writes (`ipu_emu.cycle._lr_targets`): none, one, or
    /// a pair, as the generated `lr_write` says. As a mask, bit `n` for LR
    /// `n`, and a count.
    fn lr_targets(&self) -> (u32, u32) {
        match self.instruction.lr_write {
            LrWrite::None => (0, 0),
            LrWrite::Lr(operand) => (1 << self.operands[operand], 1),
            LrWrite::Pair(operand) => {
                let (lo, hi) = LRD_PAIRS[self.operands[operand] as usize];
                ((1 << lo) | (1 << hi), 2)
            }
        }
    }
}

/// One word: an op per slot instance, in issue order.
#[derive(Clone, Debug)]
pub struct DecodedWord {
    pub ops: [DecodedOp; ISSUE_POSITIONS],
    /// Fault F-1: a slot holds an undefined opcode or a reserved operand code
    /// (that slot decodes as its NOP).
    pub reserved: bool,
    /// Fault F-3: two LR sub-slots write the same LR.
    pub lr_conflict: bool,
}

/// Whether two of `ops`' LR sub-slots write one LR (`Schedule.lr_conflict`).
fn lr_conflict(ops: &[DecodedOp]) -> bool {
    let mut mask = 0;
    let mut count = 0;
    for op in ops.iter().filter(|op| op.instruction.slot == Slot::Lr) {
        let (targets, n) = op.lr_targets();
        mask |= targets;
        count += n;
    }
    mask.count_ones() != count
}

/// The bits of `field` in a little-endian word.
fn extract(bytes: &[u8], field: Field) -> u32 {
    (0..field.bits).fold(0, |value, bit| {
        let at = (field.shift + bit) as usize;
        let set = bytes
            .get(at / 8)
            .is_some_and(|byte| byte >> (at % 8) & 1 == 1);
        value | (u32::from(set) << bit)
    })
}

fn nop(position: &IssuePosition) -> DecodedOp {
    let instruction = position
        .instructions
        .iter()
        .find(|instruction| instruction.mnemonic == "NOP")
        .expect("every slot has a NOP");
    DecodedOp {
        instruction,
        operands: [0; MAX_OPERANDS],
    }
}

/// Decode one slot instance; `None` when it is F-1.
fn decode_op(bytes: &[u8], position: &IssuePosition) -> Option<DecodedOp> {
    let opcode = extract(bytes, position.opcode) as usize;
    let instruction = *position.instructions.get(opcode)?;
    let mut operands = [0; MAX_OPERANDS];
    for (value, operand) in operands.iter_mut().zip(instruction.operands) {
        *value = extract(bytes, position.columns[operand.column]);
        if !operand.accepts(*value) {
            return None;
        }
    }
    Some(DecodedOp {
        instruction,
        operands,
    })
}

/// The word of an IMEM entry no program wrote: each slot's NOP, so it only
/// advances the PC (Python's idle word, an empty `InstMem` entry). Not the
/// all-zero word, whose opcodes need not be NOPs.
pub fn idle_word() -> DecodedWord {
    DecodedWord {
        ops: std::array::from_fn(|index| nop(&ISSUE_ORDER[index])),
        reserved: false,
        lr_conflict: false,
    }
}

/// Decode one program-file word (little-endian).
pub fn decode_word(bytes: &[u8; WORD_BYTES]) -> DecodedWord {
    let mut reserved = false;
    let ops = std::array::from_fn(|index| {
        let position = &ISSUE_ORDER[index];
        decode_op(bytes, position).unwrap_or_else(|| {
            reserved = true;
            nop(position)
        })
    });
    let lr_conflict = lr_conflict(&ops);
    DecodedWord {
        ops,
        reserved,
        lr_conflict,
    }
}
