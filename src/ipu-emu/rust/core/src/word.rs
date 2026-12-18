//! Program words, decoded through the generated layout (`ipu_isa.codec.word`).

use crate::isa::{
    Field, ISSUE_ORDER, ISSUE_POSITIONS, InstructionSpec, IssuePosition, MAX_OPERANDS, WORD_BYTES,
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
}

/// One word: an op per slot instance, in issue order.
#[derive(Clone, Debug)]
pub struct DecodedWord {
    pub ops: [DecodedOp; ISSUE_POSITIONS],
    /// Fault F-1: a slot holds an undefined opcode or a reserved operand code
    /// (that slot decodes as its NOP).
    pub reserved: bool,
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
    DecodedWord { ops, reserved }
}
