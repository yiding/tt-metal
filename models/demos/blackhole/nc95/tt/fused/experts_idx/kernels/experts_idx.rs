// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The experts of a MoE layer, on 96 cores. For each row of latents and each of its K experts ("slot"; the ones with weight 0 are not here):
//!
//!     h = bf16(relu(CLAMP tanh(bf16(latent * w1) / CLAMP))^2),   result[row] = sum over its experts of weight * (h * w2)
//!
//! A card has either some of the experts, or of every expert half of the hidden columns (WIDE). Then the result is this half's part of the sum.
//!
//! Every core has a column of the result and a quarter of the card's hidden columns as its part of w2. The first 16 cores of each quarter
//! also have two of its hidden columns, or one if experts are halves: they compute one after the other, for all slots, and send each to all cores of the quarter.
//!
//! DRAM bounds the time. So the reader does nothing but read, one part of one expert's weights at a time, always the next one that has room: first the core's hidden columns, then its part
//! of w2. What it has to fill in for the end is done while a read is under way, but see `FILL_FIRST`. The order of the cores (../__init__.py) and `column` keep the banks and the NoC's links evenly busy.
//!
//! The slots of an expert follow each other in h, and there are no gaps for slots of the other card, so fewer tiles go through relu^2, over the NoC and through the second product.
//! Nothing old gets into a product: the latents' rows after the last one, and the rows of a column's last tile that no slot has, are 0.
//! Each sum has its order from the slot's rank and the quarter, so a row doesn't depend on other rows, on where its slots are in h, or on when something arrives.
#![forbid(unsafe_code)]
use crate::safe::{*, sfpu::*};

/// Experts of a row, tiles of a latent, quarters, hidden columns (tiles) in a quarter, and the experts that a card can have.
const K: u32 = 10;
const LATENT: u32 = 24;
const QUARTERS: u32 = 4;
const HIDDEN: u32 = WIDE / QUARTERS;
const EXPERTS: usize = (256 * 128 / WIDE) as usize;
/// Cores of a quarter that have hidden columns, and how many each has: two are a pair, one is called so too.
const PAIRS: u32 = 16;
const COLUMNS: u32 = HIDDEN / PAIRS;
/// Tiles of w2 that are in one piece in DRAM: a column of the result and 32 hidden tiles. With halves a quarter is half of a piece.
const PIECE: u32 = 32;
const SLOTS: u32 = ROWS * K;
/// Tiles for one hidden column of all slots.
const TILES: u32 = SLOTS.div_ceil(32);
/// The SFPU computes with four rows together. Those after the last one count as rows without an expert, so nothing old gets into a sum.
const LIVE: u32 = ROWS.next_multiple_of(4);
/// Whether the reader fills W before its first weight read and not while it reads. Weight reads that start while the latents are still on their way slow both down, and the cores with hidden
/// columns then don't keep step. Measured on the cards, us per call of filling first at 3, 6, 9 and 12 rows: 0, -13, -13, +3. The bits are the same. With halves it pays only at 3 rows (-4).
const FILL_FIRST: bool = if WIDE == 64 { ROWS < 6 } else { matches!(ROWS, 6 | 9) };
/// The 32 cores without hidden columns have time: they need their first part of w2 only when all of h is here. If they read at once, they are in the way of the 64 others, for whom all wait.
/// HOLD: they read one part of w2 (of halves two, as many bytes) at once and the others when h is here. HOLD_ROUTE: they ask for the route when the first tile of h is here. Chosen by the number of rows, as measured on the cards. With halves: HOLD always, HOLD_ROUTE
/// from 6 rows on.
const HOLD: bool = WIDE == 64 || matches!(ROWS, 3 | 12);
const HOLD_ROUTE: bool = if WIDE == 64 { ROWS >= 6 } else { ROWS == 3 };
/// Rows of `ranked` and `weights` that get a number: all of a tile. No product reads those from LIVE on, they are 0, and so in `partial` and `out`. They are filled while the cores wait anyway.
const FILLED: u32 = 32;
/// Banks of DRAM. All of an expert's parts go round them, so a core's parts of all experts are in one bank.
const BANKS: u32 = 8;

kernel! {
    experts_idx
    // FORM: see `Form`. CLAMP is an f32. WIDE: the hidden tiles that the card has of each expert, 128 (all) or 64.
    constants { ROWS, FORM, CLAMP, WIDE }
    buffers {
        ids:      Ids      = 0,  Live<U16>,  Reader  => Reader,  push 1, pop 1, depth 1;
        slots:    SlotW    = 1,  Fp32,       Reader  => Reader,  push TILES, pop TILES, depth TILES;
        plan:     Plan     = 2,  Line<U32, { WORDS }>, Reader => Compute, push 1, pop 1, depth 1, also plan2: Plan2 = 3 => Writer, pop 1;
        latent:   Latent   = 4,  Bf16,       Reader  => Compute, push LATENT, pop LATENT, depth LATENT;
        w1:       W1       = 5,  Bfp4,       Reader  => Compute, push LATENT, pop LATENT, depth 4 * LATENT;
        w2:       W2       = 6,  Bfp4,       Reader  => Compute, push HIDDEN, pop HIDDEN, depth 2 * PIECE;
        // A hidden column: of all rows for one expert, of 32 slots, and these after relu^2.
        product:  Product  = 7,  Live<Bf16>, Compute => Writer,  push 1, pop 1, depth 4;
        compact:  Compact  = 8,  Live<Bf16>, Writer  => Compute, push 1, pop 1, depth 2;
        squares:  Squares  = 9,  Live<Bf16>, Compute => Writer,  push 1, pop 1, depth 4;
        hidden:   Hidden_  = 10, Live<Bf16>, Hidden  => Compute, push HIDDEN * TILES, pop HIDDEN * TILES, depth HIDDEN * TILES;
        // The second product for an expert, then by rank, with a row for each row.
        second:   Second   = 11, Live<Fp32>, Compute => Writer,  push 1, pop 1, depth 2;
        ranked:   Ranked   = 12, Live<Fp32>, Writer  => Compute, push K, pop K, depth K, unpack_to Dst;
        weights:  Weights  = 13, Live<Fp32>, Reader  => Compute, push K, pop K, depth K, unpack_to Dst;
        partial:  Partial  = 14, Live<Fp32>, Compute => Writer,  push 1, pop 1, depth 1;
        partials: Partials_ = 15, Live<Fp32>, Partials => Compute, push QUARTERS - 1, pop QUARTERS - 1, depth QUARTERS - 1, unpack_to Dst;
        // Rows from ROWS on have no meaning, see the last sum.
        out:      Out      = 16, Fp32,       Compute => Writer,  push 1, pop 1, depth 1;
        zero:     Zero     = 17, Fp32,       Writer  => Writer,  push 1, pop 1, depth 1;
        blank:    Blank_   = 18, Bf16,       Reader  => Reader,  push 1, pop 1, depth 1;
    }
    links {
        get_hidden: Hidden, received by Writer: Hidden_;
        send_hidden: Hidden, scattered by Writer: Squares;
        get_partials: Partials, received by Reader: Partials_;
        send_partial: Partials, scattered by Writer: Partial;
    }
    tensors { latent: Bf16, w1: Bfp4, w2: Bfp4, ids: Line<U16, SLOTS>, weights: Fp32, staging: <Form<FORM> as Output_>::Format, out: <Form<FORM> as Output_>::Out }
    args { columns: Option<Columns>, column: u32, quarter: u32, role: Role }
}
link! {
    /// See `place`.
    Hidden = semaphore 0 in parts { 10: Live<Bf16>, HIDDEN * TILES };
    Partials = semaphore 1 in parts { 15: Live<Fp32>, QUARTERS - 1 };
}
arguments! {
    /// A pair of hidden columns (see COLUMNS), counted through all quarters, and the cores of the quarter, which get them: the s-th tile that this core sends goes to tile s * PAIRS + pair % PAIRS.
    pub struct Columns { pair: u32, to: Places<Hidden> }
    /// The core of the first quarter adds up the four parts of a column.
    pub enum Role { Owner { partials: Takes<Partials>, first_page: u32, gather: Option<Gather> }, Helper(Places<Partials>) }
    /// Where the rows also go: pages of `staging` from `first_page` on, in L1 of a core that sends them to the other card, and its semaphore (../../line_gather).
    pub struct Gather { first_page: u32, ready: Raise<4> }
}

/// The hidden column that a pair has first (turn 0) or second. The 64 cores of the pairs then read from all banks at any time: half of them start with the odd column.
const fn column(pair: u32, turn: u32) -> u32 { if COLUMNS == 1 { pair } else { 2 * pair + (turn ^ pair >> 2 & 1) } }
/// Where a tile of h is, of a hidden column of the quarter and slots 32 * tile to 32 * tile + 31, if each column has `tiles`. A core sends all tiles of its first column, then those of the second.
/// So what a call doesn't need of the room for TILES is at the end.
#[inline(always)]
const fn place(of: u32, tile: u32, tiles: u32) -> u32 {
    let pair = of / COLUMNS;
    let turn = if of == column(pair, 0) { 0 } else { 1 };
    (turn * tiles + tile) * PAIRS + pair
}

/// What a call computes, for all processors: how many slots are here and how many different experts they have ("groups"), the first slot of each group and the end of the last one, and the
/// slots, group after group.
struct Route<F>(F);
const FIRST: u32 = 2;
const SLOT: u32 = FIRST + SLOTS + 1;
const WORDS: u32 = (SLOT + SLOTS).next_multiple_of(8);
impl<F: Fn(u32) -> u32> Route<F> {
    #[inline(always)]
    fn slots(&self) -> u32 { (self.0)(0) }
    #[inline(always)]
    fn groups(&self) -> u32 { (self.0)(1) }
    #[inline(always)]
    fn first(&self, group: u32) -> u32 { (self.0)(FIRST + group) }
    /// Row and rank of slot i
    #[inline(always)]
    fn slot(&self, i: u32) -> (u32, u32) { let s = (self.0)(SLOT + i); (s >> 16, s & 0xffff) }
}
/// Put the slots of each expert together. The experts come in the order of their first slots, `experts` gets them. Returns how many there are.
fn plan(ids: &View<Live<U16>>, weight: impl Fn(u32) -> Element<Fp32>, experts: &mut [u16; SLOTS as usize], to: Reserved<Plan>) -> usize {
    const NONE: u8 = 255;
    let (mut group_of, mut of_slot) = ([NONE; EXPERTS], [NONE; SLOTS as usize]);
    let (mut counts, mut groups) = ([0u8; SLOTS as usize], 0u8);
    for s in 0..SLOTS as usize {
        // As bits: only +0 says that the expert is not here.
        if weight(s as u32).value().to_bits() == 0 { continue }
        let expert = ids.get(s as u32 / 16, s as u32 % 16).value() as usize;
        let mut g = group_of[expert];
        if g == NONE { g = groups; group_of[expert] = g; experts[g as usize] = expert as u16; groups += 1 }
        counts[g as usize] += 1;
        of_slot[s] = g;
    }
    let (mut words, mut first) = ([Element::new(0); WORDS as usize], 0);
    // From here on `counts` is where the next slot of a group goes.
    for g in 0..groups as usize {
        words[FIRST as usize + g] = Element::new(first as u32);
        first += core::mem::replace(&mut counts[g], first);
    }
    words[FIRST as usize + groups as usize] = Element::new(first as u32);
    words[0] = Element::new(first as u32);
    words[1] = Element::new(groups as u32);
    for s in 0..SLOTS {
        let g = of_slot[s as usize];
        if g != NONE { let i = &mut counts[g as usize]; words[SLOT as usize + *i as usize] = Element::new((s / K) << 16 | s % K); *i += 1 }
    }
    to.lines(|_| words).push();
    groups as usize
}

/// Where a core's part of expert 0 is, and how far the next expert's is from it
struct Part { bank: u32, first: u32, step: u32 }
/// Unit `unit` of the `units` that each expert has, of `tiles` tiles each, from tile `from` of it on
#[inline(always)]
const fn part(unit: u32, units: u32, tiles: u32, from: u32) -> Part { Part { bank: unit % BANKS, first: unit / BANKS * tiles + from, step: units / BANKS * tiles } }
/// Read this part of one expert after the other, and do something else while a read is under way or there is no room.
#[inline(always)]
fn read_parts<'env, 'a: 'env, B: Buffer<Format = Bfp4, From = Reader>, const N: usize>(s: &mut Scope<'_, 'env, Reader>, to: &mut Blocks<'a, B>, from: &Tensor<Bfp4, N>, Part { bank, first, step }: Part, experts: &[u16], idle: &mut impl FnMut()) {
    let bank = from.shard(bank);
    for &expert in experts {
        while !to.ready() { idle() }
        let mut read = s.start_reads(|r| r.runs(to.next(r), bank, 1, B::PUSH, |_| (0, first + expert as u32 * step)));
        loop {
            if let Some(weights) = read.poll() { weights.push(); break }
            idle()
        }
    }
}

/// How the result is written: 0 as tiles with rows of 0 after the last one, 1 as rows, 2 as rows that also go to the cores which send them to the other card.
pub struct Form<const N: u32>;
pub trait Output_ {
    type Out: Format;
    type Format: Format;
    fn write<const S: usize, const O: usize>(dm: &mut Dm<Writer>, from: &Front<Out>, zero: &mut Ends<Zero>, to: (&Tensor<Self::Format, S>, &Tensor<Self::Out, O>), column: u32, first_page: u32, gather: Option<Gather>);
    /// What can be done early
    fn prepare(_: &On<Writer>, _: &mut Ends<Zero>) {}
}
impl Output_ for Form<0> {
    type Out = Fp32;
    type Format = Fp32;
    #[inline(always)]
    fn prepare(on: &On<Writer>, zero: &mut Ends<Zero>) { let [tile] = zero.tx.room::<1>(on).block().tiles(); Filled::of([tile.fill(Element::new(0.0))]).push() }
    #[inline(always)]
    fn write<const S: usize, const O: usize>(dm: &mut Dm<Writer>, from: &Front<Out>, zero: &mut Ends<Zero>, (_, to): (&Tensor<Fp32, S>, &Tensor<Fp32, O>), column: u32, _: u32, _: Option<Gather>) {
        let zero = zero.rx.wait(dm);
        let (x, z) = (from.view(dm, 0), zero.view(dm, 0));
        dm.writes(|w| { w.rows(x.rows::<0, ROWS>(), to.rows::<0, ROWS>(column)); w.rows(z.rows::<ROWS, { 32 - ROWS }>(), to.rows::<ROWS, { 32 - ROWS }>(column)) });
    }
}
pub type Row = Line<Fp32, { 32 * LATENT }>;
impl Output_ for Form<1> {
    type Out = Row;
    type Format = Row;
    #[inline(always)]
    fn write<const S: usize, const O: usize>(dm: &mut Dm<Writer>, from: &Front<Out>, _: &mut Ends<Zero>, (_, to): (&Tensor<Row, S>, &Tensor<Row, O>), column: u32, first_page: u32, _: Option<Gather>) {
        dm.writes(|w| for row in 0..ROWS { w.segment(from, (0, row), to, first_page + row, 32 * column) });
    }
}
impl Output_ for Form<2> {
    type Out = Row;
    /// Each of the two cores has half of every row.
    type Format = Line<Fp32, { 16 * LATENT }>;
    #[inline(always)]
    fn write<const S: usize, const O: usize>(dm: &mut Dm<Writer>, from: &Front<Out>, _: &mut Ends<Zero>, (staging, to): (&Tensor<Self::Format, S>, &Tensor<Row, O>), column: u32, first_page: u32, gather: Option<Gather>) {
        let Some(gather) = gather else { return };
        dm.writes(|w| for row in 0..ROWS {
            w.segment(from, (0, row), to, first_page + row, 32 * column);
            w.segment(from, (0, row), staging, gather.first_page + row, 32 * column % (16 * LATENT));
        });
        gather.ready.up(dm);
    }
}

/// relu(CLAMP tanh(x / CLAMP))^2 of the next tile, rounded to bfloat16
#[inline(always)]
fn square(c: &mut Trisc, from: &mut Consumer<Compact>, to: &mut Producer<Squares>) {
    const LIMIT: f32 = f32::from_bits(CLAMP);
    let x = from.wait(&c.on);
    c.dst.section(|[y]| {
        let y = c.unpack.copy().tile(y, &x, 0);
        let y = c.sfpu.mul_number(1.0 / LIMIT).apply(y);
        let y = c.sfpu.tanh().apply(y);
        c.sfpu.columns(Set::from_bits(!0), [y], |l| {
            macro_rules! rows { ($($row:literal)*) => { $(let x = max(mul(l.load::<vFloat, 0, $row>(), LIMIT), 0.0); l.store::<0, $row>(bf16(mul(x, x)));)* } }
            rows!(0 4 8 12 16 20 24 28);
        }).into()
    }, |[y]| c.pack.tile(y, to.reserve(&c.on))).push();
}

fn experts_idx(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    k.reader(|dm| {
        let blank = a.columns.is_some().then(|| { let [tile] = b.blank.tx.room::<1>(dm).block().tiles(); Filled::of([tile.fill(Element::new(0.0))]).push(); b.blank.rx.wait(dm) });
        // How much of h is here says only when to read. All its tiles are announced in every call, those without slots too, and their senders wait for nothing from the cores that wait here.
        let hidden = b.get_hidden.announced();
        if HOLD_ROUTE && a.columns.is_none() { hidden.wait_for(dm, 1) }
        dm.scope(|s| {
            // The latents don't depend on the route, so they are asked for with it. The rows after the last one are copies of a tile of 0.
            let route = s.start_reads(|r| (r.line(b.ids.tx.reserve(r), &t.ids, 0), r.pages(b.slots.tx.reserve(r), &t.weights, |i| i)));
            let mut latent = blank.as_ref().map(|zero| {
                let zero = zero.view(s, 0);
                s.start_reads(|r| r.tiles(b.latent.tx.reserve(r), |x, i| r.stack(x, (t.latent.rows::<0, ROWS>(i), zero.rows::<ROWS, { 32 - ROWS }>())))).then(|x| x.push())
            });
            let (ids, slots) = route.wait();
            ids.push(); slots.push();
            let (ids, slots) = (b.ids.rx.wait(s), b.slots.rx.wait(s));
            let slots: [_; TILES as usize] = core::array::from_fn(|i| slots.view(s, i as u32));
            let weight = |slot: u32| slots[slot as usize / 32].get(slot % 32, 0);
            let mut experts = [0; SLOTS as usize];
            let groups = plan(&ids.view(s, 0), weight, &mut experts, b.plan.tx.reserve(s));
            let experts = &experts[..groups];

            // Row t of tile j has the weight of the expert with rank j in all columns.
            let (mut weights, mut left) = (b.weights.tx.reserve(s).by_rows(), 0..FILLED * K);
            let mut fill = |slot| weights.fill_row(slot % K, slot / K, if slot < SLOTS { weight(slot) } else { Element::new(0.0) });
            if FILL_FIRST { for slot in left.by_ref().take((LIVE * K) as usize) { fill(slot) } }
            let mut idle = || {
                latent.poll();
                if let Some(slot) = left.next() { fill(slot) }
            };
            if let Some(Columns { pair, .. }) = a.columns {
                let mut to = b.w1.tx.blocks(s);
                for turn in 0..COLUMNS { read_parts(s, &mut to, &t.w1, part(column(pair, turn), WIDE, LATENT, 0), experts, &mut idle) }
            }
            // A quarter of the hidden columns is a piece or a part of one.
            const PIECES: u32 = WIDE / PIECE;
            let hidden_from = a.quarter * HIDDEN;
            let mine = || part(a.column * PIECES + hidden_from / PIECE, LATENT * PIECES, PIECE, hidden_from % PIECE);
            let (mut to, mut experts) = (b.w2.tx.blocks(s), experts);
            if HOLD && a.columns.is_none() && let Some((first, others)) = experts.split_at_checked((PIECE / HIDDEN) as usize) {
                read_parts(s, &mut to, &t.w2, mine(), first, &mut idle);
                while !hidden.poll(s, Hidden::COUNT) { idle() }
                experts = others;
            }
            read_parts(s, &mut to, &t.w2, mine(), experts, &mut idle);
            latent.wait();
            for slot in left { fill(slot) }
            weights.done().push();
        });
        if let Role::Owner { partials, .. } = a.role { b.get_partials.receive(dm, partials).push() }
    });

    k.compute(|c| {
        let plan = b.plan.rx.wait(&c.on);
        let number = |on: &On<Compute>, i| plan.number_at(on, i);
        let (slots, groups) = (number(&c.on, 0), number(&c.on, 1));
        if a.columns.is_some() {
            let latent = b.latent.rx.wait(&c.on);
            for _ in 0..COLUMNS {
                let mut tile = 0;
                for g in 0..groups {
                    let w = b.w1.rx.wait(&c.on);
                    c.dst.section(|[x]| {
                        let (mut matmul, mut sum) = (c.unpack.matmul::<Latent, W1>(), FpuSum::from(x));
                        for n in 0..LATENT { sum = matmul.tile(sum, &latent, n, &w, n).into() }
                        sum.into()
                    }, |[x]| c.pack.tile(x, b.product.tx.reserve(&c.on))).push();
                    drop(w);
                    // The writer has all slots of the next tiles now.
                    let end = number(&c.on, FIRST + g + 1);
                    while 32 * tile + 32 <= end || end == slots && 32 * tile < end { square(c, &mut b.compact.rx, &mut b.squares.tx); tile += 1 }
                }
            }
        }
        {
            let hidden = b.hidden.rx.wait(&c.on);
            let (mut start, tiles) = (0, slots.div_ceil(32));
            for g in 0..groups {
                let end = number(&c.on, FIRST + g + 1);
                let w = b.w2.rx.wait(&c.on);
                for tile in start / 32..end.div_ceil(32) {
                    c.dst.section(|[x]| {
                        let (mut matmul, mut sum) = (c.unpack.matmul::<Hidden_, W2>(), FpuSum::from(x));
                        for n in 0..HIDDEN { sum = matmul.tile(sum, &hidden, place(n, tile, tiles), &w, n).into() }
                        sum.into()
                    }, |[x]| c.pack.tile(x, b.second.tx.reserve(&c.on))).push();
                }
                start = end;
            }
        }
        // The products in the order of the ranks, then the other quarters.
        // Rows from LIVE on are 0 in `weights` and `ranked`. No product or sum touches them, so `partial` and `out` have there what
        // `ranked` has.
        let (weights, ranked) = (b.weights.rx.wait(&c.on), b.ranked.rx.wait(&c.on));
        c.dst.section(|[x, y, w]| {
            // Rank j's row for each row, times its weight. Gives the place of the weight back.
            let one = |c: (&mut Unpack, &mut Sfpu), j, x, w| {
                let x = c.0.copy().tile(x, &ranked, j);
                let w = c.0.copy().tile(w, &weights, j);
                (c.1.mul_rows::<LIVE>().apply(x, &w), w.spent())
            };
            let (mut sum, mut w) = one((&mut c.unpack, &mut c.sfpu), 0, Spent::from(x), Spent::from(w));
            let mut y = Spent::from(y);
            for j in 1..K {
                let (x, free) = one((&mut c.unpack, &mut c.sfpu), j, y, w);
                sum = c.sfpu.add_rows::<LIVE>().apply(sum, &x);
                (y, w) = (x.spent(), free);
            }
            if let Role::Owner { .. } = a.role {
                let partials = b.partials.rx.wait(&c.on);
                for i in 0..QUARTERS - 1 {
                    let x = c.unpack.copy().tile(y, &partials, i);
                    sum = c.sfpu.add_rows::<LIVE>().apply(sum, &x);
                    y = x.spent();
                }
            }
            sum.into()
        }, |[x]| match a.role {
            Role::Owner { .. } => c.pack.tile(x, b.out.tx.reserve(&c.on)).push(),
            Role::Helper(_) => c.pack.tile(x, b.partial.tx.reserve(&c.on)).push(),
        });
    });

    k.writer(|dm| {
        if let Role::Owner { .. } = a.role { <Form<FORM>>::prepare(dm, &mut b.zero) }
        dm.scope(|s| {
            let route = b.plan2.rx.wait(s);
            let route = route.numbers(s);
            let route = Route(|i| route.get(i).value());
            let (slots, groups) = (route.slots(), route.groups());
            // Rows of experts that are not here count as 0. They are filled in while this waits for something.
            let mut here = [0u32; (FILLED * K).div_ceil(32) as usize];
            for i in 0..slots { let (row, rank) = route.slot(i); let slot = row * K + rank; here[slot as usize / 32] |= 1 << slot % 32 }
            let mut absent = (0..FILLED * K).filter(|&i| here[i as usize / 32] >> i % 32 & 1 == 0);
            let mut ranked = b.ranked.tx.reserve(s).by_rows();

            if let Some(Columns { to, .. }) = a.columns {
                let (mut compact, mut steps) = (b.compact.tx.blocks(s), b.send_hidden.steps(s, to));
                let mut left = COLUMNS * slots.div_ceil(32);
                for _ in 0..COLUMNS {
                    let (mut to, mut i) = (None, 0);
                    // The last tile's rows without a slot
                    let mut empty = slots..slots.next_multiple_of(32);
                    for g in 0..groups {
                        while !b.product.rx.ready(s) {
                            if b.squares.rx.ready(s) { steps.send(s, &b.squares.rx.wait(s)); left -= 1 }
                            else if i / 32 == slots / 32 && (to.is_some() || compact.ready()) && let Some(row) = empty.next() {
                                to.get_or_insert_with(|| compact.next(s).by_rows()).fill_row(0, row % 32, Element::new(0.0))
                            } else if let Some(i) = absent.next() { ranked.fill_row(i % K, i / K, Element::new(0.0)) }
                        }
                        let product = b.product.rx.wait(s);
                        let product = product.view(s, 0);
                        while i < route.first(g + 1) {
                            let mut rows = to.take().unwrap_or_else(|| compact.next(s).by_rows());
                            rows.copy_row(0, i % 32, &product, route.slot(i).0);
                            i += 1;
                            if i == slots { for row in empty.by_ref() { rows.fill_row(0, row % 32, Element::new(0.0)) } }
                            if i % 32 == 0 || i == slots { rows.done().push() } else { to = Some(rows) }
                        }
                    }
                }
                for _ in 0..left { steps.send(s, &b.squares.rx.wait(s)) }
                steps.without_rest(s);
            }

            let mut hidden = b.get_hidden.later(s).then(|x| x.push());
            let mut i = 0;
            for g in 0..groups {
                let end = route.first(g + 1);
                // A tile for each tile of h that has slots of this expert
                while i < end {
                    while !b.second.rx.ready(s) {
                        hidden.poll();
                        if let Some(i) = absent.next() { ranked.fill_row(i % K, i / K, Element::new(0.0)) }
                    }
                    let second = b.second.rx.wait(s);
                    let second = second.view(s, 0);
                    let stop = Ord::min(end, i / 32 * 32 + 32);
                    while i < stop {
                        let (row, rank) = route.slot(i);
                        // The deliberate error for tests: one expert's row with the weight of another one.
                        let rank = if cfg!(wrong) && i == 0 { rank ^ 1 } else { rank };
                        ranked.copy_row(rank, row, &second, i % 32);
                        i += 1;
                    }
                }
            }
            hidden.wait();
            for i in absent { ranked.fill_row(i % K, i / K, Element::new(0.0)) }
            ranked.done().push();
        });
        match a.role {
            Role::Owner { first_page, gather, .. } => { let out = b.out.rx.wait(dm); <Form<FORM>>::write(dm, &out, &mut b.zero, (&t.staging, &t.out), a.column, first_page, gather) }
            Role::Helper(to) => { let partial = b.partial.rx.wait(dm); b.send_partial.scatter(dm, &partial, to) }
        }
    });
}
