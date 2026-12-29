//! Matrix multiplication for `chainrule`, the one operation that dominates training time.
//!
//! The layout follows Goto and van de Geijn: the matrices are cut into blocks that fit in
//! cache, each block is copied into the exact order the inner loop reads it in, and a small
//! hand-vectorised "microkernel" multiplies 6 rows by 8 columns at a time while keeping the
//! whole 6x8 result in registers.
//!
//! There is no allocator and no state here. JavaScript owns the memory and passes offsets.
#![no_std]

use core::arch::wasm32::*;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unreachable()
}

/// Rows and columns handled by one microkernel call. 6x8 uses 12 registers for the result,
/// two for a row of B and one for an element of A: 15 of the 16 that x86-64 offers.
const MR: usize = 6;
const NR: usize = 8;
/// Depth of a block: a packed 8-column strip of B (8 KB) stays in the L1 cache.
const KC: usize = 256;
/// Rows of a block: a packed block of A (about 96 KB) stays in the L2 cache.
const MC: usize = 96;

/// Floats of scratch space `gemm` needs for a `k`-deep, `m`-column product.
#[unsafe(no_mangle)]
pub extern "C" fn scratch_len(k: usize, m: usize) -> usize {
    let depth = k.min(KC);
    m.div_ceil(NR) * NR * depth + MC.div_ceil(MR) * MR * depth
}

/// `C = op(A) * op(B)` for `batch` pairs of matrices laid out one after another.
///
/// `op(A)` is `n x k`, `op(B)` is `k x m`. A set transpose flag means that the matrix is stored
/// the other way round, which costs nothing extra because packing reorders it anyway.
///
/// # Safety
/// Every pointer must be valid for the sizes above, and `scratch` for `scratch_len(k, m)` floats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn gemm(
    batch: usize,
    n: usize,
    k: usize,
    m: usize,
    a: *const f32,
    trans_a: bool,
    b: *const f32,
    trans_b: bool,
    c: *mut f32,
    scratch: *mut f32,
) {
    // Distance between neighbours down a column and along a row.
    let (a_down, a_along) = if trans_a { (1, n) } else { (k, 1) };
    let (b_down, b_along) = if trans_b { (1, k) } else { (m, 1) };
    let packed_b = scratch;
    let packed_a = unsafe { scratch.add(m.div_ceil(NR) * NR * k.min(KC)) };

    for i in 0..batch {
        unsafe {
            let (a, b, c) = (a.add(i * n * k), b.add(i * k * m), c.add(i * n * m));
            core::ptr::write_bytes(c, 0, n * m);
            for pc in (0..k).step_by(KC) {
                let depth = KC.min(k - pc);
                pack(b.add(pc * b_down), b_along, b_down, m, depth, NR, packed_b);
                for ic in (0..n).step_by(MC) {
                    let rows = MC.min(n - ic);
                    let block = a.add(ic * a_down + pc * a_along);
                    pack(block, a_down, a_along, rows, depth, MR, packed_a);
                    multiply_block(rows, depth, m, packed_a, packed_b, c.add(ic * m), m);
                }
            }
        }
    }
}

/// Copies a `lanes x depth` block into strips `width` lanes wide, padding the last with zeros.
/// Within a strip the lanes of one depth step sit next to each other.
unsafe fn pack(
    src: *const f32,
    lane_step: usize,
    depth_step: usize,
    lanes: usize,
    depth: usize,
    width: usize,
    mut dst: *mut f32,
) {
    for start in (0..lanes).step_by(width) {
        let used = width.min(lanes - start);
        unsafe {
            for p in 0..depth {
                let from = src.add(start * lane_step + p * depth_step);
                if lane_step == 1 && used == NR {
                    v128_store(dst.cast(), v128_load(from.cast()));
                    v128_store(dst.add(4).cast(), v128_load(from.add(4).cast()));
                } else {
                    for lane in 0..used {
                        *dst.add(lane) = *from.add(lane * lane_step);
                    }
                    for lane in used..width {
                        *dst.add(lane) = 0.0;
                    }
                }
                dst = dst.add(width);
            }
        }
    }
}

unsafe fn multiply_block(
    rows: usize,
    depth: usize,
    m: usize,
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    c_step: usize,
) {
    for j in (0..m).step_by(NR) {
        for i in (0..rows).step_by(MR) {
            let (h, w) = (MR.min(rows - i), NR.min(m - j));
            unsafe {
                let (a, b, c) = (a.add(i * depth), b.add(j * depth), c.add(i * c_step + j));
                if h == MR && w == NR {
                    microkernel(depth, a, b, c, c_step);
                } else {
                    // At the edges, compute a full tile on the side and keep the part we need.
                    let mut tile = [0.0f32; MR * NR];
                    microkernel(depth, a, b, tile.as_mut_ptr(), NR);
                    for y in 0..h {
                        for x in 0..w {
                            *c.add(y * c_step + x) += *tile.as_ptr().add(y * NR + x);
                        }
                    }
                }
            }
        }
    }
}

/// `C += A * B` for one 6x8 tile of packed strips.
#[inline(always)]
unsafe fn microkernel(depth: usize, mut a: *const f32, mut b: *const f32, c: *mut f32, step: usize) {
    unsafe {
        let zero = f32x4_splat(0.0);
        let mut acc = [[zero; 2]; MR];
        for _ in 0..depth {
            let b0 = v128_load(b.cast());
            let b1 = v128_load(b.add(4).cast());
            // Written out rather than looped, so that every accumulator lives in a register.
            macro_rules! row {
                ($r:literal) => {
                    let x = v128_load32_splat(a.add($r).cast());
                    acc[$r][0] = f32x4_add(acc[$r][0], f32x4_mul(x, b0));
                    acc[$r][1] = f32x4_add(acc[$r][1], f32x4_mul(x, b1));
                };
            }
            row!(0);
            row!(1);
            row!(2);
            row!(3);
            row!(4);
            row!(5);
            a = a.add(MR);
            b = b.add(NR);
        }
        for (r, [lo, hi]) in acc.into_iter().enumerate() {
            let p = c.add(r * step);
            v128_store(p.cast(), f32x4_add(v128_load(p.cast()), lo));
            v128_store(p.add(4).cast(), f32x4_add(v128_load(p.add(4).cast()), hi));
        }
    }
}
