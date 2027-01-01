// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The MoE layer's shared expert for up to 16 rows, `y = relu(16 tanh(x W1 / 16))^2 W2`, in safe Rust. Each core has columns of both weights, and room for all of them: so W2 is read while x W1 is computed, and the DRAM has no gap between the two.
//!
//! x comes as in linears/kernels/linear_parts.rs, where the reasons are. A core computes its tiles of the middle result in Dst with 32 bits, from the first product to the squares, and rounds them once to bf16. Then all cores get all of them (middle.rs).
//! The sums of both products stay in Dst too. So the bits aren't those of ttnn's matmuls and relu2.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};
#[path = "../../moe_grouped/kernels/relu_square.rs"]
mod relu_square;
use relu_square::*;
mod middle;
use middle::*;

/// Tiles of x and of the output
const K: u32 = 96;
const N: u32 = 96;
const CORES: u32 = 32;
/// A core's columns of the weights
const C1: u32 = H / CORES;
const C2: u32 = N / CORES;
/// Rows of each weight that are read with one another
const G1: u32 = 4;
const G2: u32 = 2;
/// x's shards: as many blocks
const OWNERS: u32 = 8;
const BLOCK: u32 = K / OWNERS;
/// Requests under way: of each weight, and of x. Both weights together can have at most 7.
const AHEAD: usize = 3;
const X_AHEAD: u32 = 3;
const ALL: Set = Set::from_bits(!0);

kernel! {
    shared_expert
    constants {}
    buffers {
        x:     X    = 0,  Live<Bf16>, Writer => Compute, push BLOCK, pop BLOCK, depth K;
        w1:    W1   = 1,  Bfp8, Reader => Compute, push G1 * C1, pop G1 * C1, depth K * C1;
        w2:    W2   = 2,  Bfp8, Reader => Compute, push G2 * C2, pop G2 * C2, depth H * C2;
        own:   Own_ = 3,  Bf16, Compute => Writer, push C1, pop C1, depth C1;
        mid:   Mid  = 4,  Bf16, Middle => Compute, push H, pop H, depth H;
        out:   Out  = 16, Fp32, Compute => Writer, push C2, pop C2, depth C2;
        zeros: Zero = 17, Fp32, Writer => Writer, push 1, pop 1, depth 1;
    }
    links { middle: Middle, received by Writer: Mid; }
    tensors { x: Bf16, w1: Bfp8, w2: Bfp8, mid: Bf16, out: Fp32 }
    args { job: Option<Job> }
    shared { rows: u32 }
}
arguments! {
    /// None: a core that is only there so that the cores are two rectangles. It gets the middle result with the others. The bank and the core's first columns of both weights there, the channel for them, its first pages of the output and of the middle result; the block of x to begin with and the channel for x.
    pub struct Job { bank: u32, column1: u32, column2: u32, channel: Channel, page: u32, first: u32, turn: u32, x_channel: Channel, done0: Raise<DONE>, done1: Raise<DONE>, done2: Raise<DONE> }
}

fn shared_expert(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let Some(job) = a.job else {
        k.writer(|dm| b.middle.receive(dm).push());
        return
    };
    if a.rows > 16 { panic!("more than 16 rows") }
    k.reader(|dm| {
        zone!("weights");
        let (mut w1, mut w2) = (b.w1.tx.blocks(dm), b.w2.tx.blocks(dm));
        dm.on_channel(job.channel, |dm| dm.scope(|s| {
            let (mut first, mut second) = (Queue::<_, AHEAD>::new(), Queue::<_, AHEAD>::new());
            for group in 0..K / G1 {
                while first.full() { first.poll(); }
                let to = w1.next(s);
                first.add(s.start_reads(|r| r.runs(to, t.w1.shard(job.bank), G1, C1, |i| (group * G1 + i, job.column1))));
            }
            for group in 0..H / G2 {
                while { first.poll(); second.poll(); second.full() } {}
                let to = w2.next(s);
                second.add(s.start_reads(|r| r.runs(to, t.w2.shard(job.bank), G2, C2, |i| (group * G2 + i, job.column2))));
            }
            while !first.poll() {}
            while !second.poll() {}
        }));
    });
    k.compute(|c| {
        {
            zone!("first product");
            c.dst.fill(c.pack.to(b.own.tx.reserve(&c.on)), |[y0, y1], _| {
                let (mut y0, mut y1): (FpuSum, FpuSum) = (y0.into(), y1.into());
                {
                    let mut mul = c.unpack.matmul();
                    for _ in 0..OWNERS {
                        let x = b.x.rx.wait(&c.on);
                        for group in 0..BLOCK / G1 {
                            let w = b.w1.rx.wait(&c.on);
                            for i in 0..G1 {
                                y0 = mul.tile(y0, &x, group * G1 + i, &w, i * C1).into();
                                y1 = mul.tile(y1, &x, group * G1 + i, &w, i * C1 + 1).into();
                            }
                        }
                    }
                }
                let y = c.sfpu.columns(ALL, [y0.value(), y1.value()], |v| squares(v));
                c.sfpu.columns(ALL, y, |v| live_rows(v, a.rows)).into()
            }).push();
        }
        let x = { zone!("wait for middle"); b.mid.rx.wait(&c.on) };
        zone!("second product");
        let mut to = c.pack.to(b.out.tx.reserve(&c.on)).in_steps();
        c.dst.fill_next(&mut to, C2, |sums| {
            let mut mul = c.unpack.matmul_rows::<Mid, W2, { Fidelity::HiFi3 }>(C2);
            for group in 0..H / G2 {
                let w = b.w2.rx.wait(&c.on);
                for i in 0..G2 { mul.add(sums, &x, group * G2 + i, &w, i) }
            }
        });
        to.done().push();
    });
    k.writer(|dm| {
        { zone!("x"); hidden(dm, &mut b.x.tx, &t, &job); }
        {
            zone!("unused rows");
            let [zero] = b.zeros.tx.reserve(dm).tiles();
            Filled::of([zero.fill(Element::new(0.0))]).push();
        }
        {
            let own = { zone!("wait for own"); b.own.rx.wait(dm) };
            zone!("send");
            dm.writes(|w| for to in 0..SENDERS { for i in 0..C1 { w.tile(&own, i, &t.mid, to * H + job.first + i) } });
            job.done0.up(dm);
            job.done1.up(dm);
            job.done2.up(dm);
        }
        let zero = b.zeros.rx.wait(dm);
        dm.writes(|w| for i in 0..C2 { w.same_rows(&zero, 0, a.rows..32, &t.out, job.page + i) });
        { zone!("receive"); b.middle.receive(dm).push(); }
        let out = { zone!("wait for out"); b.out.rx.wait(dm) };
        zone!("write");
        dm.writes(|w| for i in 0..C2 { w.same_rows(&out, i, 0..a.rows, &t.out, job.page + i) });
    });
}

/// All of x: neighbours begin with different owners, and use different channels, and only a few blocks are under way.
#[inline(always)]
fn hidden(dm: &mut Dm<Writer>, to: &mut Producer<X>, t: &Tensors, job: &Job) {
    let mut room = to.room::<{ OWNERS as usize }>(dm);
    dm.on_channel(job.x_channel, |dm| dm.scope(|s| {
        let mut under_way = [const { None }; OWNERS as usize];
        let mut there = [const { None }; OWNERS as usize];
        let mut to: [_; OWNERS as usize] = core::array::from_fn(|_| Some(room.block()));
        let (mut next, mut asked, mut done, mut pushed) = (job.turn, 0, 0, 0);
        while pushed < OWNERS {
            if asked < OWNERS && asked - done < X_AHEAD && let Some(to) = to[next as usize].take() {
                under_way[next as usize] = Some(s.start_reads(|r| r.tiles(to, |tile, i| r.some_rows(tile, 0, t.x.rows::<0, 16>(next * BLOCK + i)))));
                asked += 1;
                next = if next + 1 == OWNERS { 0 } else { next + 1 };
            }
            for (x, there) in under_way.iter_mut().zip(&mut there) {
                if let Some(y) = x && let Some(y) = y.poll() { *there = Some(y); *x = None; done += 1 }
            }
            while pushed < OWNERS && let Some(x) = there[pushed as usize].take() { x.push(); pushed += 1 }
        }
    }));
}
/// The function between the products, for the first 16 rows
#[inline(always)]
fn squares(v: &Lanes<2>) {
    let k = constants();
    macro_rules! squares { ($($t:literal $r:literal)*) => { $(v.store::<$t, $r>(relu_square(v.load::<vFloat, $t, $r>(), k));)* } }
    squares!(0 0 0 4 0 8 0 12 1 0 1 4 1 8 1 12);
}
/// 0 in the rows that don't count, whatever x has there
#[inline(always)]
fn live_rows(v: &Lanes<2>, rows: u32) {
    macro_rules! rows { ($t:literal: $($r:literal)*) => { $(v.store::<$t, $r>(select(lt(iadd(row(), $r), rows), v.load::<vFloat, $t, $r>(), 0.0));)* } }
    rows!(0: 0 4 8 12); rows!(1: 0 4 8 12);
    let zero = splat(0.0);
    macro_rules! zeros { ($($t:literal $r:literal)*) => { $(v.store::<$t, $r>(zero);)* } }
    zeros!(0 16 0 20 0 24 0 28 1 16 1 20 1 24 1 28);
}
