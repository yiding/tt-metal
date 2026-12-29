// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! nc95's fused GDP step in safe Rust: the convolution, the gated delta rule with three householder changes per row, and the gated norm, for ROWS rows and half of one head on each
//! core.
//!
//! The design is another one: the three changes of a row are solved together (stages.rs, `solve`), so the state is read and written once per row, not three times. The rows still
//! follow each other, each with the same operations as in a step of one row.
//! The note "2026-12-26 - nc95 gdp_step in rust" has the numbers.
#![forbid(unsafe_code)]
use crate::safe::*;
mod links;
mod stages;
use {links::*, stages::*};

/// The tiles that a core convolves: 4 for each of its two of q, k0, k1, k2, and one for each of v0, v1, v2
const TILES: u32 = 11;
const N: usize = TILES as usize;
/// The reader takes its tiles in this many batches of 4, so that the convolution can start with the first ones while the others arrive. The last place is z's.
const BATCHES: usize = 3;
const PLACES: u32 = 4 * BATCHES as u32;
const HISTORY: u32 = if FOLD == 1 { PLACES } else { 4 };
/// The other lanes. A link has at least one tile.
pub const OTHERS: u32 = if LANES > 1 { LANES - 1 } else { 1 };
const GATES: u32 = LOGITS + 1;
/// The rows of the inputs' upper faces that have no data
const TOP: u32 = 16 - 3 - ROWS;
/// Of the tiles read, the rows that any lane can have: with both halves they are one request. The DRAM's time goes with the requests, much less with the bytes.
const UPPER: u32 = 16;
/// The core's rows of the taps, 4 for each of its tiles, and the tiles that have them
const TAP_TILES: u32 = (4 * TILES).div_ceil(32);

arguments! {
    /// Lanes: the core of lane 0 writes the output rows of all lanes, which are in one tile.
    enum Role { Alone, First(Takes<LaneRows>), Other(Places<LaneRows>) }
}
kernel! {
    gdp_step
    // LOGITS: tiles of the gates' inputs. VERIFY: keep the state after each row and the inputs. FOLD: start from the row that the last verify accepted. SHARD: write the output twice.
    constants { ROWS, LANES, HEADS, LOGITS, VERIFY, FOLD, SHARD }
    buffers {
        // Read, and only for the reader
        projected:  Projected  = 0,  Live<Bf16>, Reader => Reader,  push 1, pop 4, depth PLACES;
        logits_in:  LogitsIn   = 1,  Live<Bf16>, Reader => Reader,  push LOGITS, pop LOGITS, depth LOGITS;
        history_in: HistoryIn  = 2,  Live<Bf16>, Reader => Reader,  push 1, pop 4, depth HISTORY;
        word:       Word       = 3,  Live<U32>, Reader => Reader, push 1, pop 1, depth 1;
        // The three rows before this step's, then its rows
        inputs:     Inputs     = 4,  Bf16, Reader => Writer,  push 1, pop TILES, depth TILES;
        // For each tap a tile whose row t is what it multiplies in row t
        shifted:    Shifted    = 5,  Live<Bf16>, Reader => Compute, push 4, pop 4, depth 4 * TILES;
        taps:       Taps       = 6,  Live<Bf16>, Writer => Compute, push 4, pop 4, depth 4 * TILES;
        logits:     Logits     = 7,  Live<Bf16>, Reader => Compute, push LOGITS, pop LOGITS, depth LOGITS;
        constants:  Constants  = 8,  Live<Fp32>, Reader => Compute, push 2, pop 2, depth 2, unpack_to Dst;
        z:          Z          = 9,  Live<Bf16>, Reader => Compute, push 1, pop 1, depth 1;
        weight:     Weight     = 10, Live<Fp32>, Reader => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        start:      Start      = 11, Fp32, Reader => Compute, push 4, pop 4, depth 4, unpack_to Dst;
        // Compute's. Pairs are hi, lo
        gates:      Gates      = 12, Fp32, Compute => Compute, push GATES, pop GATES, depth GATES;
        half:       Half       = 13, Fp32, Compute => Writer,  push 4, pop 4, depth 4;
        halves:     HalvesTiles = 14, Fp32, BothHalves => Compute, push 8, pop 8, depth 8, unpack_to Dst;
        values:     Values     = 15, Fp32, Compute => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        norm:       Norm       = 16, Fp32, Compute => Compute, push 1, pop 1, depth 1, unpack_to Dst;
        rows:       Rows_      = 17, Fp32, Compute => Compute, push 8, pop 8, depth 8;
        columns:    Columns    = 18, Fp32, Compute => Compute, push 8, pop 8, depth 8;
        products:   Products   = 19, Fp32, Compute => Compute, push 1, pop 1, depth 1;
        read:       Read       = 20, Fp32, Compute => Compute, push 2, pop 8, depth 8;
        delta:      Delta      = 21, Fp32, Compute => Compute, push 2, pop 2, depth 2;
        o:          O          = 22, Fp32, Compute => Compute, push 1, pop 1, depth 2, unpack_to Dst;
        state:      State      = 23, Fp32, Compute => Compute, push 1, pop 4, depth 12, unpack_to Dst, also states: States = 24 => Writer, pop 4;
        gated:      GatedHalf  = 25, Fp32, Compute => Writer,  push 1, pop 1, depth 1;
        head_gated: HeadGated  = 26, Fp32, Gated => Compute,   push 2, pop 2, depth 2, unpack_to Dst;
        out:        Out        = 27, Bf16, Compute => Writer,  push 1, pop 1, depth 1;
        // The writer's
        window:     Window     = 28, Bf16, Writer => Writer,   push TILES, pop TILES, depth TILES;
        zeros:      Zeros      = 29, Bf16, Writer => Writer,   push 1, pop 1, depth 1;
        others:     OthersOut  = 30, Bf16, LaneRows => Writer, push OTHERS, pop OTHERS, depth OTHERS;
        whole:      Whole      = 31, Bf16, Writer => Writer,   push 1, pop 1, depth 1;
        // The reader's, for the history
        no_rows:    NoRows     = 32, Bf16, Reader => Reader,   push 1, pop 1, depth 1;
        // The core's taps, for the writer, who has nothing else to do then: row 4 i + t is tap t of tile i
        tap_rows:   TapRows    = 33, Bf16, Reader => Writer,   push TAP_TILES, pop TAP_TILES, depth TAP_TILES;
    }
    links {
        half_to: BothHalves, scattered by Writer: Half;
        both: BothHalves, received by Reader: HalvesTiles;
        gated_to: Gated, scattered by Writer: GatedHalf;
        both_gated: Gated, received by Reader: HeadGated;
        lane_to: LaneRows, scattered by Writer: Out;
        lanes: LaneRows, received by Writer: OthersOut;
    }
    tensors {
        projected: Bf16, window: Bf16, taps: Bf16, logits: Bf16, constants: Fp32, weight: Fp32, state: Fp32,
        states: Fp32, history: Bf16, accepted: Line<U32, 32>, out: Bf16, shard: Bf16
    }
    // row0: where this lane's rows start in the inputs. lane: its number, for the accepted row.
    args { head: u32, half: u32, row0: u32, lane: u32, halves: Places<BothHalves>, gated: Places<Gated>, role: Role }
}

fn gdp_step(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    // The columns of tiles: q of all heads, then k, v and z. `i`: of this core's tiles, first those of its two groups in turn, then v0 to v2.
    let (head, half) = (a.head, a.half);
    let column = move |i: u32| if i >= 8 { HEADS * 16 + head * 6 + (i - 8) * 2 + half } else {
        let (group, tile) = (2 * half + i % 2, i / 2);
        if group == 0 { head * 4 + tile } else { HEADS * 4 + head * 12 + (group - 1) * 4 + tile }
    };
    let state_page = move |i: u32| head * 8 + i * 2 + half;

    k.reader(|dm| {
        // The last verify's row a was accepted. Its state and the inputs up to it are where this step starts, if it wasn't the last row: then they are in place already.
        let accepted = if FOLD == 1 {
            zone!("accepted");
            let [word] = b.word.tx.reserve(dm).tiles();
            Filled::of([dm.reads(|r| r.line(word, &t.accepted, 0))]).push();
            let row = b.word.rx.wait(dm).view(dm, 0).get(a.lane / 16, a.lane % 16).value();
            (row + 1 < ROWS).then_some(row)
        } else { None };
        let (mut projected, mut inputs, mut shifted) = (b.projected.tx.room::<{ PLACES as usize }>(dm), b.inputs.tx.room::<N>(dm), b.shifted.tx.room::<N>(dm));
        let mut history = b.history_in.tx.room::<{ HISTORY as usize }>(dm);
        let (logits_in, logits, constants) = (b.logits_in.tx.reserve(dm).tiles::<{ LOGITS as usize }>(), b.logits.tx.reserve(dm).tiles::<{ LOGITS as usize }>(), b.constants.tx.reserve(dm).tiles::<2>());
        let ([z], [weight], start, tap_rows) = (b.z.tx.reserve(dm).tiles(), b.weight.tx.reserve(dm).tiles(), b.start.tx.reserve(dm), b.tap_rows.tx.reserve(dm));
        let mut z = Some(z);
        let [no_rows] = b.no_rows.tx.reserve(dm).tiles();
        let no_rows = no_rows.fill(Element::new(0.0));
        dm.scope(|s| {
            zone!("inputs");
            let gates = s.start_reads(|r| {
                let (mut i, mut k) = (0, 0);
                (logits_in.map(|x| { i += 1; r.some_rows(x, 0, t.logits.rows::<0, UPPER>(i - 1)) }), constants.map(|x| { k += 1; r.some_rows(x, 0, t.constants.rows::<0, UPPER>(k - 1)) }))
            });
            let tap_rows = s.start_reads(|r| r.pages(tap_rows, &t.taps, |i| (head * 2 + half) * TAP_TILES + i));
            // The rows before this step's are the window's, or after a redirect the history's. What isn't read of a tile that goes on to DRAM is 0 from here.
            let batches = core::array::from_fn::<_, BATCHES, _>(|batch| s.start_reads(|r| core::array::from_fn::<_, 4, _>(|i| {
                let i = 4 * batch + i;
                let page = if i < N { column(i as u32) } else { HEADS * 22 + head * 2 + half };
                let [x] = projected.block().tiles();
                let x = r.some_rows(x, 0, t.projected.rows::<0, UPPER>(page));
                // Nobody looks at the last tile of the history.
                let h = accepted.map(|_| { let [h] = history.block().tiles(); if i < N { r.some_rows(h, 0, t.history.rows::<0, UPPER>(page)) } else { r.some_rows(h, 0, no_rows.rows::<0, 1>()) } });
                let w = (i < N).then(|| {
                    let ([w], zeros) = (inputs.block().tiles(), no_rows.rows::<0, UPPER>());
                    if accepted.is_none() { r.stack(w, (t.window.rows::<0, UPPER>(page), zeros)) } else { r.stack(w, (no_rows.rows::<0, UPPER>(), zeros)) }
                });
                (x, h, w)
            })));
            let others = s.start_reads(|r| (
                r.some_rows(weight, 0, t.weight.rows::<0, UPPER>(head * 2 + half)),
                if let Some(row) = accepted { r.pages(start, &t.states, |i| row * HEADS * 8 + state_page(i)) } else { r.pages(start, &t.state, state_page) },
            ));

            let (read, constants) = gates.wait();
            Filled::of(constants).push();
            Filled::of(read).push();
            let read = b.logits_in.rx.wait(s);
            let mut i = 0;
            Filled::of(s.reads(|r| logits.map(|x| { i += 1; r.some_rows(x, 0, read.rows_at::<ROWS>(i - 1, a.row0)) }))).push();

            tap_rows.wait().push();
            let mut done = [const { None }; BATCHES];
            for (batch, tiles) in batches.into_iter().enumerate() {
                let tiles = { zone!("wait for tiles"); tiles.wait() };
                zone!("rows");
                let mut tiles = tiles.map(|(x, h, w)| { Filled::of([x]).push(); if let Some(h) = h { Filled::of([h]).push() } w });
                let projected = b.projected.rx.wait(s);
                if batch + 1 == BATCHES { if let Some(z) = z.take() { Filled::of([s.reads(|r| r.some_rows(z, 0, projected.rows_at::<ROWS>(3, a.row0)))]).push() } }
                let history = accepted.map(|row| (row, b.history_in.rx.wait(s)));
                s.reads(|r| for (i, w) in tiles.iter_mut().flatten().enumerate() { r.rows(w.rows_mut::<ROWS>(3), projected.rows_at::<ROWS>(i as u32, a.row0)) });
                if let Some((row, history)) = &history { s.reads(|r| for (i, w) in tiles.iter_mut().flatten().enumerate() { r.rows(w.rows_mut::<3>(0), history.rows_at::<3>(i as u32, row + 1)) }) }
                // Row t of the tile for tap i is row t + i of the inputs.
                let filled = s.reads(|r| tiles.each_ref().map(|w| w.as_ref().map(|w| {
                    let [one, two, three, four] = shifted.block().tiles();
                    (r.some_rows(one, 0, w.rows_at::<ROWS>(0)), r.some_rows(two, 0, w.rows_at::<ROWS>(1)), r.some_rows(three, 0, w.rows_at::<ROWS>(2)), r.some_rows(four, 0, w.rows_at::<ROWS>(3)))
                })));
                for (one, two, three, four) in filled.into_iter().flatten() { Filled::of([one, two, three, four]).push() }
                done[batch] = Some(tiles);
            }
            // The compute cores can go on. The rows after this step's are 0 in the history, whatever the window has there.
            {
                zone!("inputs for the writer");
                if VERIFY == 1 && accepted.is_none() { s.reads(|r| for w in done.iter_mut().flatten().flatten().flatten() { r.rows(w.rows_mut::<TOP>(ROWS + 3), no_rows.rows::<0, TOP>()) }) }
                for w in done.into_iter().flatten().flatten().flatten() { Filled::of([w]).push() }
            }
            let (weight, start) = { zone!("wait for state"); others.wait() };
            start.push();
            Filled::of([weight]).push();
        });
        { zone!("wait for halves"); b.both.receive(dm).push() }
        { zone!("wait for gated"); b.both_gated.receive(dm).push() }
    });

    k.compute(|c| {
        { zone!("gates"); gates(c, &b.logits.rx.wait(&c.on), &b.constants.rx.wait(&c.on), &mut b.gates.tx) }
        { zone!("convolution"); conv_keys(c, &mut b.shifted.rx, &mut b.taps.rx, &mut b.half.tx); conv_values(c, &mut b.shifted.rx, &mut b.taps.rx, &mut b.values.tx) }
        let gates = b.gates.rx.wait(c);
        // The rows of a head's q and k are on their way from the other half meanwhile.
        let mut state = OneOf::a(b.start.rx.wait(c));
        let mut now = decay(c, &gates, head, 0);
        { zone!("split state"); split_state(c, &state, now, &mut b.read.tx) }
        {
            zone!("rows of q and k");
            let halves = b.halves.rx.wait(c);
            unit_norm(c, &halves, &mut b.norm.tx);
            unit_rows(c, &halves, &b.norm.rx.wait(&c.on), &mut b.rows.tx);
        }
        let rows = b.rows.rx.wait(c);
        { zone!("transpose"); transpose(c, &rows, &mut b.columns.tx) }
        let columns = b.columns.rx.wait(c);
        { zone!("products"); products(c, &rows, &columns, &mut b.products.tx) }
        let (products, values) = (b.products.rx.wait(c), b.values.rx.wait(c));
        for t in 0..ROWS {
            zone!("row");
            let row = Row::new(c, &gates, &products, head, t);
            { let read = b.read.rx.wait(c); if t == 0 { solve::<true>(c, &row, &rows, &read, &values, &mut b.o, &mut b.delta.tx) } else { solve::<false>(c, &row, &rows, &read, &values, &mut b.o, &mut b.delta.tx) } }
            let delta = b.delta.rx.wait(c);
            if t + 1 < ROWS {
                let next = decay(c, &gates, head, t + 1);
                update::<_, false>(c, &state, now, &columns, &delta, &mut b.state.tx, next, &mut b.read.tx);
                now = next;
            } else { update::<_, true>(c, &state, now, &columns, &delta, &mut b.state.tx, 0.0, &mut b.read.tx) }
            drop(state);
            // After the last row only the writer needs it.
            state = OneOf::b(b.state.rx.wait(c));
        }
        drop(state);
        zone!("gated norm");
        gate(c, &b.z.rx.wait(&c.on), &b.o.rx.wait(&c.on), &mut b.gated.tx);
        let gated = b.head_gated.rx.wait(c);
        rms_norm(c, &gated, &mut b.norm.tx);
        scale(c, &gated, half, &b.norm.rx.wait(&c.on), &b.weight.rx.wait(&c.on), &mut b.out.tx);
    });

    k.writer(|dm| {
        let [zeros] = b.zeros.tx.reserve(dm).tiles();
        let zeros = zeros.fill(Element::new(0.0));
        {
            zone!("taps");
            let mut room = b.taps.tx.room::<N>(dm);
            let to = core::array::from_fn::<_, N, _>(|_| room.block().tiles::<4>());
            let rows = b.tap_rows.rx.wait(dm);
            let mut row = 0;
            let filled = dm.reads(|r| to.map(|to| to.map(|x| { row += 1; r.some_rows(x, 0, rows.rows_at::<1>((row - 1) / 32, (row - 1) % 32)) })));
            for x in filled { Filled::of(x).push() }
        }
        // First what the other core waits for
        { zone!("send half"); b.half_to.scatter(dm, &b.half.rx.wait(dm), a.halves) }
        {
            zone!("window");
            let inputs = { zone!("wait for inputs"); b.inputs.rx.wait(dm) };
            // The last three rows are what the next step starts with.
            let mut i = 0;
            let window = b.window.tx.reserve(dm).tiles::<N>();
            Filled::of(dm.reads(|r| window.map(|w| { i += 1; r.stack(w, (inputs.view(r, i - 1).rows::<ROWS, 3>(), zeros.rows::<0, 13>(), zeros.rows::<0, 16>())) }))).push();
            let window = b.window.rx.wait(dm);
            // The other half's core has other pages, and this one has read its own.
            dm.writes(|w| { w.pages(&window, &t.window, column); if VERIFY == 1 { w.pages(&inputs, &t.history, column) } });
        }
        for row in 0..ROWS - 1 {
            zone!("write state");
            let state = b.states.rx.wait(dm);
            if VERIFY == 1 { dm.writes(|w| w.pages(&state, &t.states, |i| row * HEADS * 8 + state_page(i))) }
        }
        let state = b.states.rx.wait(dm);
        // First what the other core waits for
        { zone!("send gated"); b.gated_to.scatter(dm, &b.gated.rx.wait(dm), a.gated) }
        { zone!("write last state"); dm.writes(|w| { w.pages(&state, &t.state, state_page); if VERIFY == 1 { w.pages(&state, &t.states, |i| (ROWS - 1) * HEADS * 8 + state_page(i)) } }) }
        drop(state);

        let out = { zone!("wait for out"); b.out.rx.wait(dm) };
        zone!("write out");
        let page = head * 2 + half;
        match a.role {
            Role::Other(to) => b.lane_to.scatter(dm, &out, to),
            Role::Alone => dm.writes(|w| { w.page(&out, &t.out, page); if SHARD == 1 { w.page(&out, &t.shard, page) } }),
            Role::First(takes) => {
                b.lanes.receive(dm, takes).push();
                let others = b.others.rx.wait(dm);
                let [whole] = b.whole.tx.reserve(dm).tiles();
                let mut whole = whole.fill(Element::new(0.0));
                dm.reads(|r| r.rows(whole.rows_mut::<ROWS>(0), out.view(r, 0).rows::<0, ROWS>()));
                for i in 0..OTHERS { dm.reads(|r| r.rows(whole.rows_mut::<ROWS>((i + 1) * ROWS), others.view(r, i).rows::<0, ROWS>())) }
                Filled::of([whole]).push();
                let whole = b.whole.rx.wait(dm);
                dm.writes(|w| { w.page(&whole, &t.out, page); if SHARD == 1 { w.page(&whole, &t.shard, page) } })
            }
        }
    });
}
