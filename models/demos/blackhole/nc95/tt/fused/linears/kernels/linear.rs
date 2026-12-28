// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! `y = x * W` for up to 32 rows of x and a weight whose columns are spread over the DRAM banks, in safe Rust. A core has some columns of one bank's shard.
//! The bits are those of ttnn's matmul for such weights, as the order of the sums is the same: a block of ROWS rows of W is added up in Dst from 0, the packer adds these sums in L1, and
//! the last block goes on top of what the packer has, tile by tile. Several weights with the same x are several parts of one program, each with cores of its own.
//!
//! How x comes and how the weights are read is taken from the Tensix project's kernel `projection`, which adds up all of W in Dst and so has other bits.
//! The note "2026-12-28 - nc95 own matmul in rust" has the design and the numbers.
#![deny(unsafe_code)]
use crate::safe::*;

const PASSES: u32 = COLUMNS / WIDTH;
const GROUPS: u32 = ROWS / GROUP;
const _: () = assert!(COLUMNS % WIDTH == 0 && ROWS % GROUP == 0, "the passes and the groups are whole");
/// The tiles of W that the unpacker waits for
const PIECE: u32 = GROUP * WIDTH;
/// The requests for groups that are under way at the same time: the most that a processor can tell apart
const AHEAD: usize = 8;

type Weight = <Bits<WEIGHT_BITS> as Weights>::Format;
pub struct Bits<const N: u32>;
pub trait Weights { type Format: Format; }
impl Weights for Bits<4> { type Format = Bfp4; }
impl Weights for Bits<8> { type Format = Bfp8; }
impl Weights for Bits<16> { type Format = Bf16; }

kernel! {
    linear
    // ROWS: of W, in a block. GROUP: of these, read with one another. COLUMNS: this core's. WIDTH: of these, added up at the same time.
    constants { ROWS, GROUP, COLUMNS, WIDTH, WEIGHT_BITS }
    buffers {
        x:       X    = 0,  Live<Bf16>, Writer => Compute, push ROWS, pop ROWS, depth 4 * ROWS;
        weights: W    = 1,  Weight, Reader  => Compute, push PIECE, pop PIECE, depth 3 * ROWS * COLUMNS;
        sums:    Sum  = 2,  Fp32,   Compute => Compute, push COLUMNS, pop COLUMNS, depth COLUMNS, unpack_to Dst;
        out:     Out  = 16, Bf16,   Compute => Writer,  push WIDTH, pop WIDTH, depth COLUMNS;
        zeros:   Zero = 17, Bf16,   Writer  => Writer,  push 1, pop 1, depth 1;
    }
    tensors { x: Bf16, weights: Weight, out: Bf16 }
    // The core's shard of W, its first column there, and the page of the output for it.
    args { bank: u32, column: u32, page: u32 }
    // The live rows of x. The others of the output are 0, whatever x has there.
    shared { rows: u32 }
}

/// From now on, tiles are added to what is in L1 at their place, or written there.
#[allow(unsafe_code)]
#[inline(always)]
fn packer_adds(_: &mut Pack, yes: bool) {
    // SAFETY: on the compute cores, as `Pack` is only there, and it isn't set up for a block now. The library has nothing for this. It doesn't know either that a block which is added to has to have data:
    // `linear` switches it on only after it has filled the block once, and off before it packs to another buffer.
    unsafe { crate::raw::compute::pack_reconfig_l1_acc(yes as u32) }
}

fn linear(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let (tiles, rows) = (t.x.pages(), a.rows);
    let blocks = tiles / ROWS;

    k.reader(|dm| {
        zone!("weights");
        let (mut to, shard) = (b.weights.tx.blocks(dm), t.weights.shard(a.bank));
        dm.scope(|s| {
            let mut under_way = Queue::<_, AHEAD>::new();
            for block in 0..blocks { for pass in 0..PASSES { for group in 0..GROUPS {
                // Room comes only when what is there has been pushed.
                under_way.poll();
                while !to.ready() { under_way.poll(); }
                let (to, first) = (to.next(s), block * ROWS + group * GROUP);
                under_way.add(s.start_reads(|r| r.runs(to, shard, GROUP, WIDTH, |i| (first + i, a.column + pass * WIDTH))));
            } } }
            while !under_way.poll() {}
        });
    });

    k.compute(|c| {
        for block in 0..blocks - 1 {
            zone!("block");
            let x = b.x.rx.wait(&c.on);
            if block < 2 { packer_adds(&mut c.pack, block == 1) }
            let mut sums = c.pack.to(b.sums.tx.reserve(&c.on)).in_steps();
            let mut matmul = c.unpack.matmul_rows::<X, W, { Fidelity::HiFi4 }>(WIDTH);
            for _ in 0..PASSES {
                c.dst.fill_next(&mut sums, WIDTH, |sums| for group in 0..GROUPS {
                    let w = b.weights.rx.wait(&c.on);
                    for i in 0..GROUP { matmul.add(sums, &x, group * GROUP + i, &w, i) }
                });
            }
            let sums = sums.done();
            // Without `push` the next block has the same place, and is added to it.
            if block + 2 == blocks { sums.push() }
        }
        zone!("last block");
        packer_adds(&mut c.pack, false);
        let (x, sums) = (b.x.rx.wait(&c.on), b.sums.rx.wait(&c.on));
        for pass in 0..PASSES {
            let to = c.pack.to(b.out.tx.reserve(&c.on));
            c.dst.fill::<{ WIDTH as usize }, { WIDTH as usize }, _>(to, |places, _| {
                let mut y = c.unpack.copy().tiles(places, &sums, pass * WIDTH);
                let mut matmul = c.unpack.matmul();
                for group in 0..GROUPS {
                    let w = b.weights.rx.wait(&c.on);
                    for i in 0..GROUP {
                        let mut tile = i * WIDTH;
                        y = y.map(|y| { tile += 1; matmul.tile(y, &x, group * GROUP + i, &w, tile - 1) });
                    }
                }
                y.into()
            }).push();
        }
    });

    k.writer(|dm| {
        {
            zone!("x");
            // All cores need the same tiles of x at the same time. If one asks for all of it at once, the first ones come late: so only two blocks are under way.
            let mut to = b.x.tx.blocks(dm);
            dm.scope(|s| {
                let mut under_way = Queue::<_, 2>::new();
                for block in 0..blocks {
                    under_way.poll();
                    while !to.ready() { under_way.poll(); }
                    let to = to.next(s);
                    under_way.add(s.start_reads(|r| r.tiles(to, |tile, i| {
                        let page = block * ROWS + i;
                        if rows <= 16 { r.some_rows(tile, 0, t.x.rows::<0, 16>(page)) } else { r.some_rows(tile, 0, t.x.rows::<0, 32>(page)) }
                    })));
                }
                while !under_way.poll() {}
            });
        }
        // The last columns of W can be padding, without a page of the output.
        let pages = a.page..(a.page + COLUMNS).min(t.out.pages());
        if rows < 32 {
            zone!("unused rows");
            let [zero] = b.zeros.tx.reserve(dm).tiles();
            Filled::of([zero.fill(Element::new(0.0))]).push();
            let zero = b.zeros.rx.wait(dm);
            dm.writes(|w| for page in pages.clone() { w.same_rows(&zero, 0, rows..32, &t.out, page) });
        }
        for pass in 0..PASSES {
            let out = { zone!("wait for out"); b.out.rx.wait(dm) };
            zone!("write out");
            dm.writes(|w| for i in 0..WIDTH {
                let page = a.page + pass * WIDTH + i;
                if page < pages.end { w.same_rows(&out, i, 0..rows, &t.out, page) }
            });
        }
    });
}
