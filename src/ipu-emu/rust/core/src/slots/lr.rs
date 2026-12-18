//! LR slot handlers: the loop-register arithmetic of every LR sub-slot
//! (`ipu_emu.slots.lr`). Every source is read at cycle start (the snapshot);
//! the writes go to the live register file.

use crate::isa::{LR_MOD_POW2_K_MIN, LRD_PAIRS};
use crate::machine::Ipu;

/// SET: copy a 32-bit value from an LR, a CR or a CR half into an LR.
pub fn execute_lr_set(ipu: &mut Ipu, reg: u32, src: u32) {
    let value = ipu.lcr_half(src);
    ipu.set_lr(reg as usize, value);
}

/// ADD: uint32 `dest = src_a + src_b`.
pub fn execute_lr_add(ipu: &mut Ipu, dest: u32, src_a: u32, src_b: u32) {
    let value = ipu.snapshot_lr(src_a).wrapping_add(ipu.lcr_half(src_b));
    ipu.set_lr(dest as usize, value);
}

/// SUB: uint32 `dest = src_a - src_b`.
pub fn execute_lr_sub(ipu: &mut Ipu, dest: u32, src_a: u32, src_b: u32) {
    let value = ipu.snapshot_lr(src_a).wrapping_sub(ipu.lcr_half(src_b));
    ipu.set_lr(dest as usize, value);
}

/// INC: uint32 `dest = dest + imm` (read-modify-write).
pub fn execute_lr_inc(ipu: &mut Ipu, dest: u32, imm: u32) {
    let value = ipu.snapshot_lr(dest).wrapping_add(imm);
    ipu.set_lr(dest as usize, value);
}

/// DEC: uint32 `dest = dest - imm` (read-modify-write).
pub fn execute_lr_dec(ipu: &mut Ipu, dest: u32, imm: u32) {
    let value = ipu.snapshot_lr(dest).wrapping_sub(imm);
    ipu.set_lr(dest as usize, value);
}

/// Broadcast-add a signed byte to the 8 byte elements of LRDn = LR(2n+1):LR(2n),
/// each clamped to [0, 255]. `byte` is taken as Python takes it: 128 and up
/// is `byte - 256`.
fn addb_broadcast(ipu: &mut Ipu, dest: u32, byte: u32) {
    let (lo, hi) = LRD_PAIRS[dest as usize];
    let signed = if byte >= 128 {
        i64::from(byte) - 256
    } else {
        i64::from(byte)
    };
    let pair = u64::from(ipu.snapshot_lr(lo as u32)) | u64::from(ipu.snapshot_lr(hi as u32)) << 32;
    let mut lanes = pair.to_le_bytes();
    for lane in &mut lanes {
        *lane = (i64::from(*lane) + signed).clamp(0, 255) as u8;
    }
    let out = u64::from_le_bytes(lanes);
    ipu.set_lr(lo, out as u32);
    ipu.set_lr(hi, (out >> 32) as u32);
}

/// ADDB: broadcast-add an LR/CR's low byte (signed) to LRDn's 8 byte elements.
pub fn execute_addb(ipu: &mut Ipu, dest: u32, src_b: u32) {
    let byte = ipu.lcr_half(src_b) & 0xFF;
    addb_broadcast(ipu, dest, byte);
}

/// ADDBI: broadcast-add an immediate byte (signed) to LRDn's 8 byte elements.
pub fn execute_addbi(ipu: &mut Ipu, dest: u32, imm: u32) {
    addb_broadcast(ipu, dest, imm);
}

/// INC.MODP2: `dest = (dest + step) mod 2^(k + LR_MOD_POW2_K_MIN)`, `k` the
/// encoded field.
pub fn execute_lr_inc_modp2(ipu: &mut Ipu, dest: u32, step: u32, k: u32) {
    let exponent = k + LR_MOD_POW2_K_MIN;
    let sum = ipu.snapshot_lr(dest).wrapping_add(ipu.lcr_half(step));
    let mask = (1u64 << exponent) - 1;
    ipu.set_lr(dest as usize, (u64::from(sum) & mask) as u32);
}

/// NOP: nothing.
pub fn execute_lr_nop(_ipu: &mut Ipu) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isa::{LCR_HALF_CODES, LcrHalf};

    /// The `LcrHalfIdx` code of LR `index`.
    fn lr_code(index: usize) -> u32 {
        let code = LCR_HALF_CODES
            .iter()
            .position(|half| matches!(half, LcrHalf::Lr(n) if *n == index))
            .expect("every LR has an LcrHalfIdx code");
        code as u32
    }

    /// An IPU whose LRs hold `lrs` (from LR0), at the start of a word.
    fn ipu_with(lrs: &[u32]) -> Ipu {
        let mut ipu = Ipu::default();
        ipu.regs.lr[..lrs.len()].copy_from_slice(lrs);
        ipu.begin_word();
        ipu
    }

    #[test]
    fn addbi_200_adds_minus_56_to_each_byte_element() {
        // LRD0 = LR1:LR0, lanes 0xFF and 0x80: 255 - 56 = 199 (0xC7), 128 - 56 = 72 (0x48).
        let mut ipu = ipu_with(&[0x80FF_80FF, 0x80FF_80FF]);
        execute_addbi(&mut ipu, 0, 200);
        assert_eq!(ipu.regs.lr[0], 0x48C7_48C7);
        assert_eq!(ipu.regs.lr[1], 0x48C7_48C7);
        assert_eq!(ipu.lr_written, 0b11);
    }

    #[test]
    fn addb_clamps_each_byte_element_to_0_255() {
        // +127 (LR2's low byte 0x7F): 0xF0 -> 255, 0x00 -> 127.
        let mut ipu = ipu_with(&[0x00F0_00F0, 0x00F0_00F0, 0x1234_567F]);
        execute_addb(&mut ipu, 0, lr_code(2));
        assert_eq!(ipu.regs.lr[0], 0x7FFF_7FFF);
        assert_eq!(ipu.regs.lr[1], 0x7FFF_7FFF);
        // -128 (low byte 0x80): 0x10 -> 0, 0xFF -> 127.
        let mut ipu = ipu_with(&[0x10FF_10FF, 0x10FF_10FF, 0x80]);
        execute_addb(&mut ipu, 0, lr_code(2));
        assert_eq!(ipu.regs.lr[0], 0x007F_007F);
        assert_eq!(ipu.regs.lr[1], 0x007F_007F);
    }

    #[test]
    fn inc_modp2_wraps_at_its_power_of_two() {
        // k = 3: mod 2^(3 + 1) = 16; 14 + 5 = 19 -> 3.
        assert_eq!(LR_MOD_POW2_K_MIN, 1);
        let mut ipu = ipu_with(&[14, 5]);
        execute_lr_inc_modp2(&mut ipu, 0, lr_code(1), 3);
        assert_eq!(ipu.regs.lr[0], 3);
        assert_eq!(ipu.lr_written, 0b1);
    }

    #[test]
    fn sources_are_read_at_cycle_start() {
        let mut ipu = ipu_with(&[7, 1]);
        execute_lr_inc(&mut ipu, 0, 1);
        execute_lr_add(&mut ipu, 1, 0, lr_code(0));
        assert_eq!(ipu.regs.lr[..2], [8, 14]);
    }
}
