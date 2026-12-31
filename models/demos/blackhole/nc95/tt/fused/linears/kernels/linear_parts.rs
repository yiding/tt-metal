// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The code of linear.rs, which linear_go.rs has too. Included with `mod`: the kernel above has the constants, the arguments and the buffers X, W, Sum, Out and Zero.
use super::*;

pub const PASSES: u32 = COLUMNS / WIDTH;
pub const GROUPS: u32 = ROWS / GROUP;
const _: () = assert!(COLUMNS % WIDTH == 0 && ROWS % GROUP == 0, "the passes and the groups are whole");
// There are 8 IDs for groups, and a full queue starts the next group before it lets go of the oldest one.
const _: () = assert!(AHEAD < 8, "one ID is free for the next group");
/// The tiles of W that the unpacker waits for
pub const PIECE: u32 = GROUP * WIDTH;
/// The requests for blocks of x that are under way at the same time, if a core holds all of x
pub const X_AHEAD: u32 = 3;
/// Of all products but the last block's, which have the program's
pub const PRODUCTS: Fidelity = match FIDELITY { 0 => Fidelity::LoFi, 2 => Fidelity::HiFi2, 3 => Fidelity::HiFi3, _ => Fidelity::HiFi4 };

pub type Weight = <Bits<WEIGHT_BITS> as Numbers>::Format;
pub type Output = <Bits<OUT_BITS> as Numbers>::Format;
pub struct Bits<const N: u32>;
pub trait Numbers { type Format: Format; }
impl Numbers for Bits<4> { type Format = Bfp4; }
impl Numbers for Bits<8> { type Format = Bfp8; }
impl Numbers for Bits<16> { type Format = Bf16; }
impl Numbers for Bits<32> { type Format = Fp32; }

/// How W lies: 0 in width shards, one for each bank, 1 interleaved. The library refuses a shard of an interleaved tensor when it compiles, so only the way that is used may be there.
pub struct Lies<const N: u32>;
pub trait Way {
    /// Read GROUP rows of WIDTH tiles, from (row, column) on. The column is that of the bank's shard, or of W
    fn read<'a: 'env, 'env, const N: usize>(r: &Reads<'env, Reader>, to: Reserved<'a, W, InOrder>, w: &'a Tensor<Weight, N>, bank: u32, row: u32, column: u32) -> Pending<'a, W, InOrder>;
}
impl Way for Lies<0> {
    #[inline(always)]
    fn read<'a: 'env, 'env, const N: usize>(r: &Reads<'env, Reader>, to: Reserved<'a, W, InOrder>, w: &'a Tensor<Weight, N>, bank: u32, row: u32, column: u32) -> Pending<'a, W, InOrder> {
        r.runs(to, w.shard(bank), GROUP, WIDTH, |i| (row + i, column))
    }
}
impl Way for Lies<1> {
    #[inline(always)]
    fn read<'a: 'env, 'env, const N: usize>(r: &Reads<'env, Reader>, to: Reserved<'a, W, InOrder>, w: &'a Tensor<Weight, N>, _: u32, row: u32, column: u32) -> Pending<'a, W, InOrder> {
        r.pages(to, w, |i| (row + i / WIDTH) * SPREAD + column + i % WIDTH)
    }
}

/// The reader's part: the weights, block by block, as far as the buffer has room
#[inline(always)]
pub fn weights(dm: &mut Dm<Reader>, b: &mut Buffers, t: &Tensors, a: &Args, blocks: u32) {
    zone!("weights");
    let mut to = b.weights.tx.blocks(dm);
    dm.on_channel(a.channel, |dm| dm.scope(|s| {
        let mut under_way = Queue::<_, { AHEAD as usize }>::new();
        for block in 0..blocks { for pass in 0..PASSES { for group in 0..GROUPS {
            // Room comes only when what is there has been pushed.
            under_way.poll();
            while !to.ready() { under_way.poll(); }
            let (to, first) = (to.next(s), block * ROWS + group * GROUP);
            under_way.add(s.start_reads(|r| <Lies<{ (SPREAD > 0) as u32 }> as Way>::read(r, to, &t.weights, a.bank, first, a.column + pass * WIDTH)));
        } } }
        while !under_way.poll() {}
    }));
}

/// The compute cores' part
#[inline(always)]
pub fn products(c: &mut Trisc, b: &mut Buffers, blocks: u32) {
    c.pack.adding(b.sums.tx.reserve(&c.on), |sums| for _ in 0..blocks - 1 {
        zone!("block");
        let x = b.x.rx.wait(&c.on);
        let mut matmul = c.unpack.matmul_rows::<X, W, PRODUCTS>(WIDTH);
        sums.round(|to| for _ in 0..PASSES {
            c.dst.fill_next(to, WIDTH, |sums| for group in 0..GROUPS {
                let w = b.weights.rx.wait(&c.on);
                for i in 0..GROUP { matmul.add(sums, &x, group * GROUP + i, &w, i) }
            });
        });
    }).push();
    zone!("last block");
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
}

/// The writer's part: x comes, the output goes. A macro and not a function, so that linear.rs compiles to the same code as with this in its closure
macro_rules! x_and_out { ($dm:ident, $b:ident, $t:ident, $a:ident, $blocks:ident, $rows:ident) => { {
    {
        zone!("x");
        if WHOLE == 1 {
            // All cores want all of x at once, and its owners are few. If they ask on one channel, requests for an owner that is busy hold up those for the others on the links that they share, and x takes
            // twice as long. So neighbours begin with different owners, use different channels, and only a few blocks are under way.
            let mut room = $b.x.tx.room::<{ if WHOLE == 1 { HOLD as usize } else { 1 } }>($dm);
            $dm.on_channel($a.x_channel, |dm| dm.scope(|s| {
                let mut under_way = [const { None }; HOLD as usize];
                let mut there = [const { None }; HOLD as usize];
                let mut to: [_; HOLD as usize] = core::array::from_fn(|_| Some(room.block()));
                let (mut next, mut asked, mut done, mut pushed) = ($a.turn, 0, 0, 0);
                while pushed < $blocks {
                    if asked < $blocks && asked - done < X_AHEAD && let Some(to) = to[next as usize].take() {
                        under_way[next as usize] = Some(s.start_reads(|r| r.tiles(to, |tile, i| {
                            let page = next * ROWS + i;
                            if $rows <= 16 { r.some_rows(tile, 0, $t.x.rows::<0, 16>(page)) } else { r.some_rows(tile, 0, $t.x.rows::<0, 32>(page)) }
                        })));
                        asked += 1;
                        next = if next + 1 == $blocks { 0 } else { next + 1 };
                    }
                    for (x, there) in under_way.iter_mut().zip(&mut there) {
                        if let Some(y) = x && let Some(y) = y.poll() { *there = Some(y); *x = None; done += 1 }
                    }
                    // The products are added in the order of the blocks.
                    while pushed < $blocks && let Some(x) = there[pushed as usize].take() { x.push(); pushed += 1 }
                }
            }));
        } else {
            // All cores need the same tiles of x at the same time. If one asks for all of it at once, the first ones come late: so only two blocks are under way.
            let mut to = $b.x.tx.blocks($dm);
            $dm.scope(|s| {
                let mut under_way = Queue::<_, 2>::new();
                for block in 0..$blocks {
                    under_way.poll();
                    while !to.ready() { under_way.poll(); }
                    let to = to.next(s);
                    under_way.add(s.start_reads(|r| r.tiles(to, |tile, i| {
                        let page = block * ROWS + i;
                        if $rows <= 16 { r.some_rows(tile, 0, $t.x.rows::<0, 16>(page)) } else { r.some_rows(tile, 0, $t.x.rows::<0, 32>(page)) }
                    })));
                }
                while !under_way.poll() {}
            });
        }
    }
    let out_pages = $t.outs.get($a.output);
    // The last columns of W can be padding, without a page of the output.
    let first = $a.start + $a.page;
    let pages = first..(first + COLUMNS).min(out_pages.pages());
    if $rows < 32 {
        zone!("unused rows");
        let [zero] = $b.zeros.tx.reserve($dm).tiles();
        Filled::of([zero.fill(Element::new(0.0))]).push();
        let zero = $b.zeros.rx.wait($dm);
        $dm.writes(|w| for page in pages.clone() { w.same_rows(&zero, 0, $rows..32, &out_pages, page) });
    }
    for pass in 0..PASSES {
        let out = { zone!("wait for out"); $b.out.rx.wait($dm) };
        zone!("write out");
        $dm.writes(|w| for i in 0..WIDTH {
            let page = first + pass * WIDTH + i;
            if page < pages.end { w.same_rows(&out, i, 0..$rows, &out_pages, page) }
        });
    }
} } }
pub(crate) use x_and_out;
