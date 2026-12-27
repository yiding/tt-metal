// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//! The law of the sampler, bit for bit tt/sampling.py, where it is explained, and samp.h. Only integers. Without the kernel library, so that tests/test_samp_rust_no_device.py can run it on the host. Kernels include it with `#[path]`.
#![allow(dead_code)] // each kernel needs a part of it

// ---------------------------------------------------------------- random numbers

/// What a random number is for
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum For { Target = 1, TargetCore, TargetCard, Draft, DraftCore, DraftCard, Residual, ResidualCore, ResidualCard, Accept }

/// The last word of a random number's key. `row`: the one within the lane, so that a request draws the same in each lane.
#[inline(always)]
pub const fn tag(what: For, row: u32, card: u32, core: u32) -> u32 { (what as u32 & 15) << 28 | (row & 255) << 20 | (card & 15) << 16 | core & 0xFFFF }

/// Where a request's random numbers come from: its seed, and the position of the token that they decide
#[derive(Clone, Copy)]
pub struct Key { pub seed: [u32; 2], pub position: u32 }

impl Key {
    const START: [u32; 2] = [0x2F6B1E35, 0x6A09E667];

    /// murmur3 with 32 bits of the seed, the position and the tag
    #[inline(always)]
    fn hash(self, start: u32, tag: u32) -> u32 {
        let h = [self.seed[0], self.seed[1], self.position, tag].into_iter().fold(start, |h, word| {
            let k = word.wrapping_mul(0xCC9E2D51).rotate_left(15).wrapping_mul(0x1B873593);
            (h ^ k).rotate_left(13).wrapping_mul(5).wrapping_add(0xE6546B64)
        }) ^ 16;
        let h = (h ^ h >> 16).wrapping_mul(0x85EBCA6B);
        let h = (h ^ h >> 13).wrapping_mul(0xC2B2AE35);
        h ^ h >> 16
    }
    /// 32 random bits
    pub fn bits(self, tag: u32) -> u32 { self.hash(Self::START[0], tag) }
    /// A random number below `sum`: floor(r * sum / 2^64) with 64 random bits r
    pub fn below(self, tag: u32, sum: u64) -> u64 {
        let r = (self.hash(Self::START[0], tag) as u64) << 32 | self.hash(Self::START[1], tag) as u64;
        (r as u128 * sum as u128 >> 64) as u64
    }
}

// ---------------------------------------------------------------- logits as integers

/// fp32 bits as an integer that has the order of the numbers. -0 is +0, a positive NaN is above all, a negative one below.
#[inline(always)]
pub const fn order(bits: u32) -> i32 { let bits = if bits == 1 << 31 { 0 } else { bits }; (bits ^ (bits as i32 >> 31) as u32 >> 1) as i32 }
/// The bits that `order` made `order` of
#[inline(always)]
pub const fn bits_of(order: i32) -> u32 { order as u32 ^ (order >> 31) as u32 >> 1 }

/// Which of these logits is the largest, the first one of equal ones
#[inline(always)]
pub fn largest(logits: impl IntoIterator<Item = u32>) -> u32 {
    let (mut most, mut at) = (i32::MIN, 0);
    for (i, x) in (0..).zip(logits) { let x = order(x); if x > most { (most, at) = (x, i) } }
    at
}

/// Whether one of `some` has an order of at least `least`. One comparison each.
#[inline(always)]
pub fn any_from<const N: usize>(some: &[u32; N], least: i32) -> bool {
    if least > 0 { return some.iter().any(|x| *x as i32 >= least) }
    // Down here the bits of a negative number grow as it falls, and the positive ones are smaller than all of them. 0 is there as -0.
    let most = if least == 0 { 1 << 31 } else { bits_of(least) };
    some.iter().any(|x| *x <= most)
}

/// floor(x * 2^20) of the fp32 number x. A number too large for that stays below 2^62.
#[inline(always)]
pub fn fixed(bits: u32) -> i64 {
    let (negative, e) = (bits >> 31 != 0, bits >> 23 & 255);
    if bits << 1 == 0 { return 0 }
    if e == 0 { return -(negative as i64) }
    let m = (bits & 0x7F_FFFF | 0x80_0000) as i64;
    let m = if negative { -m } else { m };
    if e >= 130 { m << (e - 130).min(38) } else { m >> (130 - e).min(63) }
}

/// The largest fp32 number that isn't above x / 2^20
pub fn fixed_to_bits(x: i64) -> u32 {
    if x == 0 { return 0 }
    let a = x.unsigned_abs();
    let n = 64 - a.leading_zeros();
    let (mut m, mut e) = if n <= 24 { (a << (24 - n), n) } else { (a >> (n - 24), n) };
    if n > 24 && x < 0 && a << (88 - n) != 0 { m += 1 }
    if m >> 24 != 0 { m >>= 1; e += 1 }
    ((x < 0) as u32) << 31 | (e + 106) << 23 | m as u32 & 0x7F_FFFF
}

/// An integer below 2^24 as fp32 bits
pub fn whole(x: u32) -> u32 { if x == 0 { return 0 } let n = 31 - x.leading_zeros(); (n + 127) << 23 | x << (23 - n) & 0x7F_FFFF }
/// The integer that `whole` made these bits of
pub fn from_whole(bits: u32) -> u32 {
    if bits << 1 == 0 { return 0 }
    let (e, m) = (bits >> 23 & 255, bits & 0x7F_FFFF | 0x80_0000);
    if e >= 150 { m << (e - 150) } else { m >> (150 - e) }
}
/// A 64-bit number as two integers in fp32: the lower 24 bits, the rest
pub fn halves(x: u64) -> [u32; 2] { [whole(x as u32 & 0xFF_FFFF), whole((x >> 24) as u32)] }
pub fn from_halves(x: [u32; 2]) -> u64 { from_whole(x[0]) as u64 | (from_whole(x[1]) as u64) << 24 }

// ---------------------------------------------------------------- weights

/// A request's sampling parameters: words 1 to 4 of its lane (SamplingParams.words)
#[derive(Clone, Copy)]
pub struct Sampling { pub c: u32, pub last: u32, pub farthest: u64 }

impl Sampling { pub fn of(words: [u32; 4]) -> Self { Sampling { c: words[0], last: words[1], farthest: words[2] as u64 | (words[3] as u64) << 32 } } }

/// The weights of a row of logits, whose largest one counts 2^29
#[derive(Clone, Copy)]
pub struct Weights {
    sampling: Sampling,
    max: i64,
    /// A logit with a lower `order` has no weight. One with a higher one may have none, too.
    pub least: i32,
}

impl Weights {
    pub fn new(max: u32, sampling: Sampling) -> Self {
        let max = fixed(max);
        Weights { sampling, max, least: order(fixed_to_bits(max.wrapping_sub(sampling.farthest as i64))) }
    }
    /// That of a logit, 0 if min_p cuts it off
    #[inline(always)]
    pub fn of(&self, logit: u32) -> u32 { if order(logit) < self.least { 0 } else { self.of_any(logit) } }
    /// The same number without the comparison with `least`: shorter where most logits have a weight
    #[inline(always)]
    pub fn of_any(&self, logit: u32) -> u32 {
        if logit >> 23 & 255 == 255 { return 0 }
        let d = self.max - fixed(logit);
        if d < 0 || d as u64 > self.sampling.farthest { return 0 }
        let y = (d as u64).wrapping_mul(self.sampling.c as u64) >> 23;
        if y > self.sampling.last as u64 { return 0 }
        let y = y as u32;
        let z = (y as u16 as u64 * LN2) >> 24;
        let fine = (1 << 31) - z + (z * z >> 32);
        (HALVING[(y >> 16 & 255) as usize] as u64 * fine >> 33 >> (y >> 24)) as u32
    }
}

/// What is left of a token's weight after its draft was rejected: max(0, p - q), in integers. Not for a draft without a law: then only the draft itself loses its weight.
#[derive(Clone, Copy)]
pub struct Left { target: u64, draft: u64, shift: u32 }

impl Left {
    /// From the sums of the target's and of the draft's weights
    pub fn new(target: u64, draft: u64) -> Self {
        let bits = |x: u64| 64 - x.leading_zeros();
        let s = bits(target.max(draft)).saturating_sub(24);
        Left { target: draft >> s, draft: target >> s, shift: bits(draft >> s).saturating_sub(3) }
    }
    #[inline(always)]
    pub fn of(&self, target: u32, draft: u32) -> u32 {
        let (p, q) = (target as u64 * self.target, draft as u64 * self.draft);
        if p > q { (p - q >> self.shift) as u32 } else { 0 }
    }
}

/// Whether a draft is accepted: random / 2^32 < p / q, where p and q are the token's weight by the sum of its row's. `draft`: None if it had no law.
pub fn accept(random: u32, target: (u32, u64), draft: Option<(u32, u64)>) -> bool {
    let (q, q_sum) = draft.unwrap_or((1, 1));
    // Below 2^128: a weight has 30 bits, a sum at most 48
    random as u128 * q as u128 * (target.1 as u128) < (target.0 as u128 * q_sum as u128) << 32
}

/// Which of the weights one after the other has the number `at` below their sum, and that weight
pub fn pick(weights: impl IntoIterator<Item = u64>, at: u64) -> Option<(u32, u64)> {
    let mut sum = 0;
    (0..).zip(weights).find(|(_, w)| { sum += w; sum > at })
}

/// The tiles of a row that core `core` of `cores` has: (first, number). Its random numbers belong to them, so another split draws other tokens.
pub const fn share(tiles: u32, cores: u32, core: u32) -> (u32, u32) {
    let (each, more) = (tiles / cores, tiles % cores);
    if core < more { (core * (each + 1), each + 1) } else { (core * each + more, each) }
}

/// ln 2 * 2^31
const LN2: u64 = 1488522236;
/// floor(2^31 * 2^(-i / 256))
static HALVING: [u32; 256] = [
    2147483648, 2141676972, 2135885998, 2130110682, 2124350982, 2118606856, 2112878262, 2107165158, 2101467501, 2095785251, 2090118365, 2084466802,
    2078830521, 2073209480, 2067603638, 2062012953, 2056437386, 2050876895, 2045331439, 2039800977, 2034285470, 2028784876, 2023299155, 2017828268,
    2012372173, 2006930832, 2001504204, 1996092248, 1990694927, 1985312199, 1979944027, 1974590369, 1969251187, 1963926443, 1958616096, 1953320108,
    1948038440, 1942771053, 1937517909, 1932278969, 1927054195, 1921843549, 1916646992, 1911464486, 1906295993, 1901141475, 1896000895, 1890874215,
    1885761398, 1880662405, 1875577199, 1870505743, 1865448001, 1860403934, 1855373506, 1850356680, 1845353419, 1840363687, 1835387447, 1830424662,
    1825475297, 1820539314, 1815616678, 1810707352, 1805811301, 1800928488, 1796058879, 1791202436, 1786359125, 1781528911, 1776711756, 1771907627,
    1767116488, 1762338305, 1757573041, 1752820662, 1748081133, 1743354420, 1738640487, 1733939301, 1729250826, 1724575029, 1719911875, 1715261329,
    1710623359, 1705997929, 1701385007, 1696784557, 1692196547, 1687620942, 1683057710, 1678506816, 1673968228, 1669441912, 1664927834, 1660425963,
    1655936264, 1651458705, 1646993254, 1642539876, 1638098541, 1633669214, 1629251864, 1624846458, 1620452965, 1616071351, 1611701584, 1607343634,
    1602997467, 1598663051, 1594340356, 1590029349, 1585729999, 1581442274, 1577166143, 1572901574, 1568648537, 1564406999, 1560176930, 1555958299,
    1551751075, 1547555227, 1543370725, 1539197537, 1535035633, 1530884983, 1526745556, 1522617321, 1518500249, 1514394310, 1510299473, 1506215708,
    1502142985, 1498081274, 1494030547, 1489990772, 1485961920, 1481943963, 1477936869, 1473940611, 1469955158, 1465980482, 1462016553, 1458063342,
    1454120821, 1450188959, 1446267730, 1442357103, 1438457050, 1434567543, 1430688553, 1426820051, 1422962010, 1419114400, 1415277195, 1411450365,
    1407633882, 1403827719, 1400031847, 1396246240, 1392470868, 1388705705, 1384950723, 1381205894, 1377471191, 1373746586, 1370032052, 1366327562,
    1362633089, 1358948606, 1355274085, 1351609500, 1347954823, 1344310029, 1340675090, 1337049980, 1333434672, 1329829139, 1326233356, 1322647295,
    1319070931, 1315504237, 1311947188, 1308399756, 1304861916, 1301333643, 1297814910, 1294305691, 1290805961, 1287315694, 1283834865, 1280363447,
    1276901416, 1273448746, 1270005412, 1266571389, 1263146651, 1259731173, 1256324931, 1252927899, 1249540052, 1246161366, 1242791815, 1239431376,
    1236080023, 1232737732, 1229404478, 1226080238, 1222764985, 1219458697, 1216161349, 1212872917, 1209593377, 1206322704, 1203060875, 1199807866,
    1196563653, 1193328212, 1190101520, 1186883552, 1183674285, 1180473696, 1177281762, 1174098458, 1170923761, 1167757649, 1164600098, 1161451085,
    1158310586, 1155178579, 1152055041, 1148939949, 1145833280, 1142735011, 1139645119, 1136563583, 1133490379, 1130425484, 1127368877, 1124320535,
    1121280435, 1118248556, 1115224875, 1112209369, 1109202017, 1106202797, 1103211687, 1100228664, 1097253708, 1094286795, 1091327905, 1088377016,
    1085434105, 1082499152, 1079572135, 1076653033,
];
