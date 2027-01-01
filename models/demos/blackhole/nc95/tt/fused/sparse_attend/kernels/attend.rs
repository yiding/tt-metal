// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! Attention of up to 16 rows, each with its own 2048 keys out of a pool that all share: o = softmax(q K^T / 16) V for 8 heads of 256 numbers. Keys and values are pages of the pool, 512 numbers [V | K] without tiles; a row has the
//! pages' numbers, and NONE in the places behind its last key.
//!
//! A row's keys are 16 blocks of 128, in the order of its list. A team of 16 cores has a row, each core a block: it computes the block's softmax and weighted sum alone. At the end each core gets a sixteenth of the output from all blocks,
//! and puts them together. So a row's bits follow from its query, its keys and their order, and not from how many rows there are, or which team has it. There are 6 teams; rows 6 to 11 and 12 to 15 come after the first ones on the same cores.
//!
//! What a block j gives, for a head: m_j, the largest of its scores s / 16, S_j, the sum of p = exp(s / 16 - m_j), and O_j, that of p * v. Then with M the largest of all m_j and w_j = exp(m_j - M): o = sum(w_j O_j) / sum(w_j S_j), in the
//! order of the blocks. That is the softmax over all keys: each p * w_j is exp(s / 16 - M). A block without keys gives S = O = 0 and an m that no score reaches.
//!
//! What isn't a number, or is infinite, stays in its row and head. In the query it makes that head's output so, too. A key with infinity gives infinity if its score is large and positive, and else counts fully or not at all: loud rather than plausible numbers.
//! The FPU takes such a value as a very large number, so in a value (V) it gives numbers of 1e34.
//!
//! Twice the cores of a team give each other something, both times by writes of each core to each other one (`Deal`): first the query, of which each reads a sixteenth; then the sums. These can't be one, as the sums need the whole query.
#![forbid(unsafe_code)]
use crate::safe::*;
use sfpu::*;

const HEADS: u32 = 8;
/// Tiles of a head
const HEAD: u32 = 8;
const KEYS: u32 = 2048;
const TEAM: usize = 16;
const PEERS: usize = TEAM - 1;
const TEAMS: u32 = 6;
/// How many cores' patches a tile of the query has, and of the sums
const HALVES: u32 = 2;
const EIGHTHS: u32 = 8;
const BLOCK: u32 = KEYS / TEAM as u32;
/// A block is read and computed in chunks of 32 keys, each core that reads has every other one.
const CHUNKS: u32 = BLOCK / 32;
/// The most rows that a team has
const ROUNDS: usize = 3;
const CALLS: usize = 4;
const NONE: u32 = !0;
/// Instead of the score of a place without a key. Far below any score, and the difference to one is still a number.
const LOW: f32 = -1e30;

kernel! {
    attend
    constants {}
    buffers {
        ids_r:   IdsR   = 0,  Line<U32, BLOCK>, Reader => Reader, push 1, pop 1, depth ROUNDS as u32;
        ids_w:   IdsW   = 1,  Line<U32, BLOCK>, Writer => Writer, push 1, pop 1, depth ROUNDS as u32;
        lines_r: LinesR = 2,  Line<Bf16, 512>, Reader => Compute, push 32, pop 32, depth 64;
        lines_w: LinesW = 3,  Line<Bf16, 512>, Writer => Compute, push 32, pop 32, depth 64;
        // Chunk c: 8 tiles of V, then 8 of K
        kv:      Kv     = 4,  Bf16, Compute => Compute, push 2 * HEAD, pop 2 * HEAD * CHUNKS, depth 2 * HEAD * CHUNKS;
        // This core's sixteenth of a row's query: half a tile wide, head h in row h
        q_read:  QRead  = 5,  Line<Bf16, 32>, Writer => Writer, push HEADS, pop HEADS, depth HEADS * ROUNDS as u32;
        q_own:   QOwn   = 6,  Live<Bf16>, Writer => Writer, push 1, pop 1, depth 1;
        q:       Q      = 7,  Live<Bf16>, Query => Compute, push HEAD, pop HEAD, depth HEAD;
        // Keys in the rows, heads in the first 8 columns
        scores:  Scores = 8,  Live<Fp32>, Compute => Compute, push 1, pop CHUNKS, depth CHUNKS, unpack_to Dst;
        // Heads in the first 8 rows, keys in the columns
        p:       P      = 9,  Live<Fp32>, Compute => Compute, push CHUNKS, pop CHUNKS, depth CHUNKS;
        sums:    Sum    = 10, Live<Fp32>, Compute => Writer, push HEAD, pop HEAD, depth HEAD;
        // S in the even columns, m in the odd ones
        scale:   Scale  = 11, Live<Fp32>, Compute => Writer, push 1, pop 1, depth 1;
        parts:   Parts  = 12, Live<Fp32>, Sums => Compute, push 4, pop 4, depth 4, unpack_to Dst;
        out:     Out    = 13, Live<Bf16>, Compute => Writer, push 1, pop 1, depth 2;
        zeros:   Zeros  = 14, Bf16, Reader => Reader, push 1, pop 1, depth 1;
    }
    // The keys of this core's block, in each round
    numbers { keys: [u32; ROUNDS] = 20 from Reader; }
    links {
        query: Query, dealt by Writer with PEERS, HALVES: Q;
        all_sums: Sums, dealt by Writer with PEERS, EIGHTHS: Parts;
    }
    // idxs: one of each call, with its rows
    tensors { q: Bf16, idxs: [Line<U32, KEYS>; CALLS], kvp: Line<Bf16, 512>, out: Bf16 }
    args { job: Option<Job> }
    shared { rows: [u32; CALLS] }
}
link! { Query = semaphore 0 { 7: Live<Bf16>, HEAD }; Sums = semaphore 1 { 12: Live<Fp32>, 4 }; }
arguments! {
    /// None: a core that is only there so that the cores are one rectangle. Its place in the team is the block that it has.
    pub struct Job { team: u32, query: Group<Query, PEERS>, sums: Group<Sums, PEERS> }
}

/// A row: the block with n keys, and this core's part of the output.
/// A macro as it takes only some of the buffers, and the other processors have the rest.
macro_rules! block { ($c:ident, $b:ident, $n:ident, $round:ident) => { {
    let q = $b.q.rx.later($c);
    let mut kv = $b.kv.rx.growing($c);
    for chunk in 0..CHUNKS {
        {
            let lines = { zone!("wait for keys"); if chunk % 2 == 0 { OneOf::a($b.lines_r.rx.wait($c)) } else { OneOf::b($b.lines_w.rx.wait($c)) } };
            let to = $b.kv.tx.reserve($c);
            zone!("tilize");
            $c.tilize(&lines, to).push();
        }
        // K Q^T, the sum over the 8 tiles of a head
        let kv = kv.at_least($c, 2 * HEAD * (chunk + 1));
        let q = { zone!("wait for q"); q.wait($c) };
        zone!("scores");
        let to = $b.scores.tx.reserve($c);
        $c.dst.fill($c.pack.to(to), |[s], _| {
            let (mut sum, mut mul): (FpuSum, _) = (s.into(), $c.unpack.matmul_transposed());
            for i in 0..HEAD { sum = mul.tile(sum, kv, 2 * HEAD * chunk + HEAD + i, q, i).into() }
            sum.into()
        }).push();
    }
    drop(q);
    // The row before, whose sums have come from the other cores by now. Here and not at the block's end, so that there is room for this row's sums before this core has them.
    if $round > 0 { join!($c, $b) }
    {
        zone!("softmax");
        let (scores, p, scale) = ($b.scores.rx.wait($c), $b.p.tx.reserve($c), $b.scale.tx.reserve($c));
        let (p, scale) = $c.dst.section(|[x0, x1, x2, x3, s]| {
            let [x0, x1, x2, x3] = $c.unpack.copy().tiles([x0, x1, x2, x3], &scores, 0);
            let all = (x0, x1, x2, x3, s);
            let heads = Set::from_bits((1 << HEADS) - 1);
            let (x0, x1, x2, x3, s) = if $n == BLOCK {
                let x = $c.sfpu.columns(heads, all, |v| largest::<true>(v, $n));
                let x = $c.sfpu.columns(heads, x, |v| weights::<true>(v, $n));
                $c.sfpu.columns(heads, x, |v| sum_up(v))
            } else {
                let x = $c.sfpu.columns(heads, all, |v| largest::<false>(v, $n));
                let x = $c.sfpu.columns(heads, x, |v| weights::<false>(v, $n));
                $c.sfpu.columns(heads, x, |v| sum_up(v))
            };
            let (x0, x1, x2, x3, s) = $c.sfpu.columns(heads, (x0, x1, x2, x3, s), |v| sums_and_largest(v));
            let mut t = $c.unpack.transpose_value();
            [t.apply(x0), t.apply(x1), t.apply(x2), t.apply(x3), t.apply(s)].into()
        }, |[x0, x1, x2, x3, s]| ($c.pack.tiles([x0, x1, x2, x3], p), $c.pack.tile(s, scale)));
        p.push(); scale.push();
    }
    {
        zone!("sums");
        let (p, kv, to) = ($b.p.rx.wait($c), kv.at_least($c, 2 * HEAD * CHUNKS), $b.sums.tx.reserve($c));
        let mut to = $c.pack.to(to).in_steps();
        $c.dst.fill_next(&mut to, HEAD, |sums| {
            let mut mul = $c.unpack.matmul_rows::<_, _, { Fidelity::HiFi4 }>(HEAD);
            for chunk in 0..CHUNKS { mul.add(sums, &p, chunk, kv, 2 * chunk) }
        });
        to.done().push();
    }
} } }
/// This core's part of a row's output, from what it has got from all blocks.
macro_rules! join { ($c:ident, $b:ident) => { {
    let (parts, out) = { zone!("wait for sums"); ($b.parts.rx.wait($c), $b.out.tx.reserve($c)) };
    zone!("together");
    $c.dst.section(|[o0, o1, s0, s1, out]| {
        let [o0, o1, s0, s1] = $c.unpack.copy().tiles([o0, o1, s0, s1], &parts, 0);
        let (.., out) = $c.sfpu.whole((o0, o1, s0, s1, out), #[inline(always)] |v| together(v));
        let [out] = $c.sfpu.whole([out], #[inline(always)] |v| divide(v));
        out.into()
    }, |[x]| $c.pack.tile(x, out)).push();
} } }

fn attend(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let Some(job) = a.job else { return };
    let (rows, block) = (a.rows.iter().sum::<u32>(), job.query.place());
    let rounds = if rows > job.team { (rows - job.team).div_ceil(TEAMS) } else { 0 };
    check_rounds(rounds);
    let row_of = |round: u32| job.team + round * TEAMS;
    k.reader(|dm| {
        if rounds > 0 {
            let mut all = [0; ROUNDS];
            zone!("lists");
            lists(dm, &mut b.ids_r.tx, &t, &a, &job, rounds, |round, n| all[round] = n);
            b.keys.tx.tell(dm, all);
        }
        for _ in 0..rounds {
            let list = b.ids_r.rx.wait(dm);
            let ids = list.numbers(dm);
            let n = keys(&ids);
            let mut to = b.lines_r.tx.blocks(dm);
            zone!("keys");
            dm.scope(|s| s.ahead(&mut Queue::<_, 2>::new(), &mut to, CHUNKS / 2, |r, to, i| chunk(r, to, &t, &ids, n, 2 * i)).wait(s));
        }
        // The rows of the output's tiles that nobody computes
        if job.team == 0 && rows < 32 {
            let [zeros] = b.zeros.tx.room::<1>(dm).block().tiles();
            Filled::of([zeros.fill(Element::new(0.0))]).push();
            let zeros = b.zeros.rx.wait(dm);
            let pages = HEADS * HEAD / TEAM as u32;
            dm.writes(|w| for i in 0..pages { w.same_rows(&zeros, 0, rows..32, &t.out, block * pages + i) })
        }
    });
    k.compute(|c| if rounds > 0 {
        let all = b.keys.rx.get(c);
        for (n, round) in all.into_iter().zip(0..rounds) { block!(c, b, n, round) }
        join!(c, b)
    });
    k.writer(|dm| if rounds > 0 {
        let (tile, half) = (block / 2, block % 2);
        macro_rules! write { ($s:ident, $round:expr) => { {
            zone!("write");
            let out = b.out.rx.wait($s);
            $s.writes(|w| for h in 0..HEADS { w.half_of(&out, (0, h, 0), t.out.half_row(h * HEAD + tile, row_of($round), half)) })
        } } }
        // This core's part of a row's query, as the others get it
        macro_rules! own_q { ($s:ident, $round:expr) => { {
            zone!("own q");
            let pairs = b.q_read.rx.wait($s);
            b.q_own.tx.reserve($s).left_halves($s, &pairs, row_of($round) % 2 * 16).push();
        } } }
        macro_rules! send { ($s:ident, $sums:ident) => { {
            let (sum, scale) = { zone!("wait for own sums"); (b.sums.rx.wait($s), b.scale.rx.wait($s)) };
            zone!("deal sums");
            $sums.deal($s, |to| [sum.patch($s, to / 2, to % 2), scale.patch($s, 0, 0)]).push();
        } } }
        lists(dm, &mut b.ids_w.tx, &t, &a, &job, rounds, |_, _| ());
        for round in 0..rounds { dm.reads(|r| r.half_row_pairs(b.q_read.tx.reserve(r), |h| t.q.half_row(h * HEAD + tile, row_of(round), half))).push() }
        let (mut query, mut sums) = (b.query.join(dm, job.query), b.all_sums.join(dm, job.sums));
        // Before its row's reads: that of the first row here, of the others while the row before is under way.
        own_q!(dm, 0);
        // Each row's keys are read while the cores still compute the row before.
        let mut to = b.lines_w.tx.blocks(dm);
        dm.scope(|s| {
            for round in 0..rounds {
                let list = b.ids_w.rx.wait(s);
                let ids = list.numbers(s);
                let n = keys(&ids);
                let to1 = to.next(s);
                let first = s.start_reads(|r| chunk(r, to1, &t, &ids, n, 1));
                {
                    let own = b.q_own.rx.wait(s);
                    zone!("deal q");
                    query.deal(s, |_| [own.patch(s, 0, 0)]).push();
                }
                let to3 = to.next(s);
                let second = s.start_reads(|r| chunk(r, to3, &t, &ids, n, 3));
                if round + 1 < rounds { own_q!(s, round + 1) }
                { zone!("keys 1"); first.wait().push(); }
                if round > 0 { send!(s, sums) }
                { zone!("keys 3"); second.wait().push(); }
                if round > 1 { write!(s, round - 2) }
            }
            send!(s, sums);
            if rounds > 1 { write!(s, rounds - 2) }
            write!(s, rounds - 1)
        })
    });
}
/// Stop if there are more rows than the buffers of the lists have room for.
#[inline(always)]
fn check_rounds(rounds: u32) { if rounds > ROUNDS as u32 { panic!("more rows than the teams have rounds for") } }

/// Read this core's part of the lists of all its rows. `told(round, n)` gets how many keys it has.
#[inline(always)]
fn lists<P: DataMovement, B: Buffer<Format = Line<U32, BLOCK>, From = P>>(dm: &mut Dm<P>, to: &mut Producer<B>, t: &Tensors, a: &Args, job: &Job, rounds: u32, mut told: impl FnMut(usize, u32)) {
    for round in 0..rounds {
        // The call that has the row, and its first one
        let (mut row, mut call) = (job.team + round * TEAMS, 0);
        while row >= a.rows[call] { row -= a.rows[call]; call += 1 }
        let list = dm.reads(|r| r.segment(to.reserve(r), t.idxs.get(call as u32).numbers::<BLOCK>(row, job.query.place() * BLOCK)));
        told(round as usize, keys(&list.numbers(dm)));
        list.push()
    }
}
/// How many of these places have a key: the first ones. `chunk` checks that.
#[inline(always)]
fn keys(ids: &Numbers<U32, BLOCK>) -> u32 {
    if ids.get(BLOCK - 1).value() != NONE { return BLOCK }
    let (mut n, mut step) = (0, BLOCK / 2);
    while step > 0 { if ids.get(n + step - 1).value() != NONE { n += step } step /= 2 }
    n
}
/// Start reading 32 pages of the pool. A place without a key gets zeros.
#[inline(always)]
fn chunk<'a: 'env, 'env, P: DataMovement, B: Buffer<Format = Line<Bf16, 512>, From = P>>(r: &Reads<'env, P>, to: Reserved<'a, B, InOrder>, t: &Tensors, ids: &Numbers<U32, BLOCK>, n: u32, chunk: u32) -> Pending<'a, B, InOrder> {
    r.pages_or_zeros(to, &t.kvp, |i| {
        let (place, id) = (chunk * 32 + i, ids.get(chunk * 32 + i).value());
        if (id != NONE) != (place < n) { panic!("a key behind a place without one") }
        (place < n).then_some(id)
    })
}

/// For all rows of the four tiles of scores
macro_rules! all { ($one:ident) => { all!($one 0); all!($one 1); all!($one 2); all!($one 3); }; ($one:ident $t:literal) => { $one!($t 0); $one!($t 4); $one!($t 8); $one!($t 12); $one!($t 16); $one!($t 20); $one!($t 24); $one!($t 28); } }
/// In each column, a head, the largest of n scores, to rows 0 to 3 of the last tile. ALL: no place is without a key.
///
/// This and `weights` are two functions as LLVM would keep the scores of a single one in registers from the first loop to the second, and there are 8.
#[inline(always)]
fn largest<const ALL: bool>(v: &Lanes<5, (Full, Full, Full, Full, Unset)>, n: u32) {
    let mut m = splat(LOW);
    macro_rules! largest { ($t:literal $r:literal) => {
        let mut x: vFloat = v.load::<_, $t, $r>();
        if !ALL { x = select(has_key::<{ 32 * $t + $r }>(n), x, LOW); v.store::<$t, $r>(x) }
        m = max(m, x);
    } }
    all!(largest);
    // That of the 4 rows, in all of them
    let ([a, b, c, d], _) = transpose([m; 4], [m; 4]);
    v.store::<4, 0>(max(max(a, b), max(c, d)));
}
/// The scores become p, and `scale`'s tile gets their sum.
///
/// The FPU reads p with 10 bits behind the first one. So p is rounded to that here, and S is the sum of what the FPU multiplies.
#[inline(always)]
fn weights<const ALL: bool>(v: &Lanes<5, (Full, Full, Full, Full, Full)>, n: u32) {
    let m: vFloat = v.load::<_, 4, 0>();
    // What isn't a number, or infinite, makes the sum so, too.
    v.store::<4, 4>(mul(m, 0.0));
    let m = mul(m, -0.0625);
    let [e, two] = first_rows([splat(core::f32::consts::LOG2_E), splat(-core::f32::consts::LN_2)]);
    macro_rules! weight { ($t:literal $r:literal) => {
        let mut p = exp_below_0(mad(v.load::<vFloat, $t, $r>(), 0.0625, m), e, two);
        if !ALL { p = select(has_key::<{ 32 * $t + $r }>(n), p, 0.0) }
        let p = as_float(and(iadd(as_uint(p), 0x1000u32), 0xffff_e000u32));
        v.store::<$t, $r>(p);
        // The sum stays in Dst: as a register's value LLVM would add it up after all exponentials, which then wait in registers.
        v.store::<4, 4>(add(v.load::<vFloat, 4, 4>(), p));
    } }
    all!(weight);
}
/// e^x for x <= 0, with a relative error below 1.6e-5; p is rounded to 5e-4 after it. The coefficients are the best ones with 7 bits, which one instruction loads. log2 is log2(e), ln2 is -ln(2). Below -87 it is e^-87, 2e-38, which no sum notices.
#[inline(always)]
fn exp_below_0(x: vFloat, log2: vFloat, ln2: vFloat) -> vFloat {
    let x = max(x, -87.0);
    // 1.5 * 2^23 more than a number: its last bits are then the nearest integer
    const SHIFT: f32 = 12582912.0;
    let n = mad(x, log2, SHIFT);
    let f = mad(sub(n, SHIFT), ln2, x);
    let p = mad(f, mad(f, mad(f, mad(f, P4, P3), P2), 1.0), 1.0);
    as_float(iadd(as_uint(p), shft(as_uint(n), 23)))
}
const P2: f32 = 0.5;
const P3: f32 = 0.16796875;
const P4: f32 = 0.042236328;
/// The sum over the rows of the sums of every fourth one.
#[inline(always)]
fn sum_up(v: &Lanes<5, (Full, Full, Full, Full, Full)>) {
    let ([a, b, c, d], _) = transpose([v.load::<vFloat, 4, 4>(); 4], [splat(0.0); 4]);
    v.store::<4, 4>(add(add(a, b), add(c, d)));
}
/// The last tile gets S in the even rows and m / 16 in the odd ones.
#[inline(always)]
fn sums_and_largest(v: &Lanes<5, (Full, Full, Full, Full, Full)>) {
    let x = select(ne(and(row(), 1u32), 0), mul(v.load::<vFloat, 4, 0>(), 0.0625), v.load::<vFloat, 4, 4>());
    v.store::<4, 0>(x); v.store::<4, 4>(x); v.store::<4, 8>(x); v.store::<4, 12>(x);
}
/// Which of the rows from FIRST on have a key
#[inline(always)]
fn has_key<const FIRST: u32>(n: u32) -> Mask { lt(as_int(iadd(row(), FIRST)), n as i32) }

/// For all blocks of a row, in their order
macro_rules! blocks { ($one:ident) => { $one!(0); $one!(1); $one!(2); $one!(3); $one!(4); $one!(5); $one!(6); $one!(7); $one!(8); $one!(9); $one!(10); $one!(11); $one!(12); $one!(13); $one!(14); $one!(15); } }
/// Where the eighth of block j is, for heads 4 * g to 4 * g + 3: the tile, the row, and the place of the even columns
const fn tile(j: u32) -> usize { (j / 8) as usize }
const fn from(j: u32, g: u32) -> u32 { j % 8 / 2 * 8 + 4 * g }
const fn half(j: u32) -> u32 { j % 2 * 2 }
/// The sixteenth of the output that this core has, heads in the first 8 rows and 16 columns, from that of all blocks: tiles 0 and 1 have O_j, 2 and 3 have S_j and m_j, each in eighth j % 8 of a tile.
#[inline(always)]
fn together(v: &WholeLanes<5, (Full, Full, Full, Full, Unset)>) {
    // Heads 0 to 3, then 4 to 7
    each::<2>(#[inline(always)] |g| {
        let mut m = splat(LOW);
        macro_rules! largest { ($j:literal) => { m = max(m, v.load::<vFloat>(2 + tile($j), from($j, g), half($j) + 1)); } }
        blocks!(largest);
        macro_rules! weight { ($j:literal) => { let at = (2 + tile($j), from($j, g), half($j) + 1); v.store(at.0, at.1, at.2, exp(sub(v.load::<vFloat>(at.0, at.1, at.2), m))); } }
        blocks!(weight);
        let (mut all, mut x, mut y) = (splat(0.0), splat(0.0), splat(0.0));
        macro_rules! add_up { ($j:literal) => {
            let w: vFloat = v.load(2 + tile($j), from($j, g), half($j) + 1);
            all = mad(w, v.load::<vFloat>(2 + tile($j), from($j, g), half($j)), all);
            x = mad(w, v.load::<vFloat>(tile($j), from($j, g), half($j)), x);
            y = mad(w, v.load::<vFloat>(tile($j), from($j, g), half($j) + 1), y);
        } }
        blocks!(add_up);
        v.store(4, 4 * g, 0, x); v.store(4, 4 * g, 1, y); v.store(4, 16 + 4 * g, 0, all);
    });
}
/// The division, and the rounding to the output's format. A function of its own for the same reason as `weights`. A row without any key is 0.
#[inline(always)]
fn divide(v: &WholeLanes<1>) {
    each::<4>(#[inline(always)] |i| {
        let (row, half) = (i / 2 * 4, i % 2);
        let all: vFloat = v.load(0, 16 + row, 0);
        let x = div(v.load(0, row, half), all);
        v.store(0, row, half, bf16(select(eq(v.load::<vFloat>(0, 16 + row, 0), 0.0), 0.0, x)));
    });
}
