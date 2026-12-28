// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! relu2 in safe Rust: bf16(relu(16 tanh(x / 16))^2) of each number, for the rows of a step and of a prompt. The rows of the last tiles that don't count are 0, whatever x has there.
//!
//! Each core has a run of tiles in the order of the pages. With SHARD they are written twice: to DRAM, and to the shards of the cores that do the next product.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
#[path = "../../moe_grouped/kernels/relu_square.rs"]
mod relu_square;
#[path = "../../kernels/on_the_way.rs"]
mod on_the_way;
use on_the_way::*;
use relu_square::*;

const ALL: Set = Set::from_bits(!0);

kernel! {
    relu2
    constants { SHARD }
    buffers {
        x:   X   = 0, Bf16, Reader => Compute, push 1, pop 1, depth 8;
        out: Out = 1, Bf16, Compute => Writer, push 1, pop 1, depth 8;
    }
    tensors { x: Bf16, out: Bf16, shard: Bf16 }
    args { core: u32 }
    // columns: tiles of a row. rows: numbers of a column that count
    shared { cores: u32, columns: u32, rows: u32 }
}

fn relu2(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // The tiles first to end - 1
    let tiles = || {
        let all = a.rows.div_ceil(32) * a.columns;
        let (each, more) = (all / a.cores, all % a.cores);
        let first = a.core * each + a.core.min(more);
        (first, first + each + (a.core < more) as u32)
    };
    k.reader(|dm| dm.scope(|s| {
        let (first, end) = tiles();
        assert!(a.core < a.cores && t.x.pages() == a.rows.div_ceil(32) * a.columns && t.out.pages() == t.x.pages());
        let (mut x, mut under_way) = (b.x.tx.blocks(s), Queue::<_, 4>::new());
        for tile in first..end {
            // TT_METAL_RUST_FLAGS=--wrong: the first tile is another one
            let page = if cfg!(wrong) && tile == 0 { 1 } else { tile };
            under_way.add(s.start_reads(|r| r.page(x.next(r), &t.x, page)))
        }
        while !under_way.poll() {}
    }));
    k.compute(|c| {
        let (first, end) = tiles();
        for tile in first..end {
            // Rows of this tile that count
            let rows = a.rows - tile / a.columns * 32;
            let x = b.x.rx.wait(&c.on);
            c.dst.section(|[y]| {
                let y = c.unpack.copy().tile(y, &x, 0);
                let [y] = c.sfpu.columns(ALL, [y], |v| {
                    let k = constants();
                    macro_rules! squares { ($($r:literal)*) => { $(v.store::<0, $r>(relu_square(v.load::<vFloat, 0, $r>(), if cfg!(TT_LANG_ROWS) { constants() } else { k }));)* } }
                    squares!(0 4 8 12);
                    if rows > 16 { squares!(16 20 24 28); }
                });
                let [y] = if rows < 32 { c.sfpu.columns(ALL, [y], |v| no_other_rows(v, rows)) } else { [y] };
                y.into()
            }, |y: [_; 1]| c.pack.tiles(y, b.out.tx.reserve(&c.on))).push();
        }
    });
    k.writer(|dm| {
        let (first, end) = tiles();
        if SHARD == 1 {
            // A step: a core has one to three tiles
            for tile in first..end {
                let y = b.out.rx.wait(dm);
                dm.writes(|w| { w.page(&y, &t.shard, tile); w.page(&y, &t.out, tile) });
            }
            return
        }
        dm.scope(|s| {
            let (mut out, mut sent) = (b.out.rx.take(s), OnTheWay::<_, 4>::new());
            for tile in first..end {
                let y = out.next(s);
                sent.add(s.start_writes(|w| w.page(y, &t.out, tile)))
            }
        })
    });
}
/// 0 in the rows from `rows` on
#[inline(always)]
fn no_other_rows(v: &Lanes<1>, rows: u32) {
    macro_rules! row { ($($r:literal)*) => { $(v.store::<0, $r>(select(lt(iadd(row(), $r), rows), v.load::<vFloat, 0, $r>(), 0.0));)* } }
    row!(0 4 8 12 16 20 24 28);
}
