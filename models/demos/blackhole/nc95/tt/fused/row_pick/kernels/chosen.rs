// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! For each lane the row of a tensor that a tile of its own says, as a tensor with a row for each lane: what the drafter goes on from after a verify. A copy, to the output and to the shards that the head reads.
//! A lane's tile has a 1 in the chosen row of its first column, and 0 in the others. Without a 1 the lane's row is 0.
//!
//! Only data movement, and none of the numbers goes through the RISC-V cores, so nothing in another row can reach the chosen one. The writer looks for the rows and writes them, the reader brings the tensor's tiles and then
//! writes the zeros below. They write different bytes, so neither waits for the other.
#![forbid(unsafe_code)]
use crate::safe::*;

const LANES: usize = 4;
/// The most tiles of a row that a core has
const TILES: usize = 4;

kernel! {
    chosen
    constants {}
    buffers {
        x:     X     = 0, Live<Bf16>, Reader => Writer, push 1, pop 1, depth TILES as u32;
        ones:  Ones  = 1, Part<Fp32, 16, 1>, Writer => Writer, push 1, pop 1, depth LANES as u32;
        zeros: Zeros = 2, Bf16, Reader => Reader, push 1, pop 1, depth 1;
        none:  None_ = 3, Bf16, Writer => Writer, push 1, pop 1, depth 1;
    }
    // shard: none if the head doesn't read from shards
    tensors { x: Bf16, ones: [Fp32; LANES], out: Bf16, shard: [Bf16; 1] }
    args { core: u32 }
    // tiles: of a row, for each core. rows: of x, all lanes together
    shared { tiles: u32, lanes: u32, rows: u32, sharded: bool }
}

fn chosen(mut k: Kernel, mut b: Buffers, t: Tensors, a: Args) {
    let pages = a.core * a.tiles..((a.core + 1) * a.tiles).min(t.out.pages());
    let (tiles, lanes) = (pages.len(), a.lanes as usize);

    k.reader(|dm| {
        assert!(tiles <= TILES && lanes <= LANES && a.rows <= 16);
        let mut room = b.x.tx.room::<TILES>(dm);
        let x = dm.reads(|r| core::array::from_fn::<_, TILES, _>(|i| (i < tiles).then(|| r.tiles(room.block(), |tile, _| r.some_rows(tile, 0, t.x.rows::<0, 16>(pages.start + i as u32))))));
        for x in x.into_iter().flatten() { x.push() }

        let [zeros] = b.zeros.tx.room::<1>(dm).block().tiles();
        Filled::of([zeros.fill(Element::new(0.0))]).push();
        let zeros = b.zeros.rx.wait(dm);
        dm.writes(|w| for page in pages.clone() {
            w.same_rows(&zeros, 0, a.lanes..32, &t.out, page);
            if a.sharded { w.same_rows(&zeros, 0, a.lanes..32, &t.shard.get(0), page) }
        });
    });

    k.writer(|dm| {
        let mut room = b.ones.tx.room::<LANES>(dm);
        let ones = dm.reads(|r| core::array::from_fn::<_, LANES, _>(|lane| (lane < lanes).then(|| r.part(room.block(), &t.ones.get(lane as u32), 0))));
        for x in ones.into_iter().flatten() { x.push() }
        let mut rows = [None; LANES];
        for row in &mut rows[..lanes] {
            let ones = b.ones.rx.wait(dm);
            let ones = ones.view(dm, 0);
            *row = (0..a.rows).find(|&r| ones.get(r, 0).value() == 1.0);
        }
        if cfg!(wrong) && a.core == 0 { rows[0] = rows[0].map(|r| (r + 1) % 16) }

        for page in pages.clone() {
            let x = b.x.rx.wait(dm);
            dm.writes(|w| for (lane, row) in rows[..lanes].iter().enumerate() {
                let Some(row) = *row else { continue };
                w.rows(x.rows_at::<1>(0, row), t.out.rows_at::<1>(page, lane as u32));
                if a.sharded { w.rows(x.rows_at::<1>(0, row), t.shard.get(0).rows_at::<1>(page, lane as u32)) }
            });
        }
        if rows[..lanes].iter().any(|x| x.is_none()) {
            let [none] = b.none.tx.room::<1>(dm).block().tiles();
            Filled::of([none.fill(Element::new(0.0))]).push();
            let none = b.none.rx.wait(dm);
            dm.writes(|w| for page in pages.clone() { for lane in 0..a.lanes {
                if rows[lane as usize].is_none() {
                    w.same_rows(&none, 0, lane..lane + 1, &t.out, page);
                    if a.sharded { w.same_rows(&none, 0, lane..lane + 1, &t.shard.get(0), page) }
                }
            } });
        }
    });
}
