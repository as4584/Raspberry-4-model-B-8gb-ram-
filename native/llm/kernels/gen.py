"""Generate QPU (VideoCore VI) kernels for the Pi GPU LLM engine -> kernels_gen.h.

Each kernel is a Python function written against the vendored MIT assembler
(third_party/qpu_asm). Run:  python3 kernels/gen.py kernels/kernels_gen.h

Conventions shared by every kernel here:
  * dispatched as N batches of 16 lanes, one 16-lane QPU thread per batch, single-threaded;
  * at entry rf0 & 0xffff is the batch index (workgroup id x), rf2 is payload we ignore;
  * uniforms are read in order with ldunifrf;
  * the program ends with the standard thread-switch tail (end()).
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party"))
from qpu_asm import assemble, qpu  # noqa: E402

# The names used below (nop, mov, rf0, ldunifrf, tmua, ...) are injected by @qpu.
# ruff: noqa: F821


def sh(n: int) -> int:
    """Shift amounts >= 16 must be written as n-32 (small immediates are -16..15, shifts mod 32)."""
    assert 0 <= n < 32
    return n if n < 16 else n - 32


def end_program() -> None:
    nop(sig=thrsw)
    nop(sig=thrsw)
    nop()
    nop()
    nop(sig=thrsw)
    nop()
    nop()
    nop()


def batch_index(dst) -> None:
    """dst = rf0 & 0xffff (clobbers r1)."""
    mov(r1, -1)
    shr(r1, r1, sh(16))
    band(dst, rf0, r1)


@qpu
def k_ident(asm) -> None:
    """out[(b*16+lane)*4 + 0..3] = rf0 payload, tidx, eidx, rf2 payload.  uniforms: out."""
    nop(sig=ldunifrf(rf10))
    batch_index(rf11)
    eidx(r0)
    shl(r2, rf11, 4)
    add(r2, r2, r0)
    shl(r2, r2, 4)
    add(r2, r2, rf10)
    mov(tmud, rf0)
    mov(tmua, r2)
    add(r2, r2, 4)
    tidx(rf12)
    mov(tmud, rf12)
    mov(tmua, r2)
    add(r2, r2, 4)
    mov(tmud, r0)
    mov(tmua, r2)
    add(r2, r2, 4)
    mov(tmud, rf2)
    mov(tmua, r2)
    tmuwt()
    end_program()


@qpu
def k_flag(asm) -> None:
    """Batch 0 writes `value` to flag[lane].  uniforms: flag, value."""
    nop(sig=ldunifrf(rf10))
    nop(sig=ldunifrf(rf11))
    batch_index(r3)
    mov(null, r3, cond="pushz")
    b(R.skip, cond="allna")
    nop()
    nop()
    nop()
    eidx(r0)
    shl(r0, r0, 2)
    add(r0, r0, rf10)
    mov(tmud, rf11)
    mov(tmua, r0)
    tmuwt()
    L.skip
    end_program()


@qpu
def k_sum(asm, reqs: int = 4) -> None:
    """Bandwidth probe: each lane sums the uint32s it streams with vec4 TMU loads.

    Batch b, lane l reads 16 B at src + (it*nb + b)*256 + l*16 for it in [0, n_iter*reqs).
    uniforms: n_iter, src, dst, stride(=nb*256), then per loop: cfg(0xFCFCFCFC), rel.
    dst[b*16+l] = wrapping uint32 sum.  `reqs` vec4 requests (4*reqs words) are in flight.
    """
    nop(sig=ldunifrf(rf10))  # n_iter
    nop(sig=ldunifrf(rf11))  # src
    nop(sig=ldunifrf(rf12))  # dst
    nop(sig=ldunifrf(rf13))  # stride
    batch_index(rf14)
    eidx(r0)
    shl(r2, rf14, 4)
    add(r2, r2, r0)
    shl(r3, r2, 4)
    add(rf11, rf11, r3)
    shl(r3, r2, 2)
    add(rf12, rf12, r3)
    mov(rf15, 0)
    mov(r2, rf13)
    # One thread switch before the loop lets TMU reads queue deeply without per-read thrsw.
    nop(sig=thrsw)
    nop()
    nop()
    with loop as lp:
        mov(tmuau, rf11).add(rf11, rf11, r2)
        for _ in range(reqs - 1):
            mov(tmua, rf11).add(rf11, rf11, r2)
        nop(sig=ldtmu(r0))
        for _ in range(4 * reqs - 1):
            add(rf15, rf15, r0, sig=ldtmu(r0))
        sub(rf10, rf10, 1, cond="pushz")
        lp.b(cond="na0").unif_addr(absolute=False)
        add(rf15, rf15, r0)
        nop()
        nop()
    mov(tmud, rf15)
    mov(tmua, rf12)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()



@qpu
def k_probe(asm) -> None:
    """Checks the ISA facts the GEMV kernel relies on.  uniforms: out, a, ustream, base_for_rewind, v0, v1.

    out[lane*8 + k]:
      0 smul24(a, s0)            s0 = ustream[0] via unifa/ldunifa
      1 s1 raw                   second ldunifa is sequential
      2 asr(a, 16)
      3 fmul(a.l, 1.0)           fp16 low half -> f32
      4 fmul(a.h, 1.0)           fp16 high half -> f32
      5 itof(a)
      6 swar split hi: (a + 0x8000) asr 16
      7 loop sum: 3 iterations each reading v0, v1 from the main stream, rewound by branch
    """
    nop(sig=ldunifrf(rf10))  # out
    nop(sig=ldunifrf(rf11))  # a
    nop(sig=ldunifrf(rf12))  # ustream
    nop(sig=ldunifrf(rf13))  # address of v0 in the main stream (rewind target)
    eidx(r0)
    shl(r1, r0, 2)
    add(rf14, rf11, r1)
    shl(r1, r0, 5)
    add(rf10, rf10, r1)  # out + lane*32
    # One thread switch first: afterwards TMU reads need no per-read thrsw (single-threaded QPU).
    nop(sig=thrsw)
    nop()
    nop()
    mov(tmua, rf14)
    mov(unifa, rf12)
    nop()
    nop()
    nop()
    nop(sig=ldtmu(rf15))  # a[lane]
    nop(sig=ldunifa)  # r5 = s0
    smul24(rf16, rf15, r5, sig=ldunifa)  # uses s0, loads s1
    mov(rf17, r5)  # s1
    asr(rf18, rf15, sh(16))
    mov(r1, 1.0)
    fmul(rf19, rf15.unpack("l"), r1)
    fmul(rf20, rf15.unpack("h"), r1)
    itof(rf21, rf15)
    mov(r1, 1)
    shl(r1, r1, 15)
    add(r2, rf15, r1)
    asr(rf22, r2, sh(16))
    # loop: 3 iterations, each reads v0 and v1 from the main stream then rewinds to rf13
    mov(rf23, 0)
    mov(rf24, 3)
    with loop as lp:
        nop(sig=ldunifrf(rf25))
        nop(sig=ldunifrf(rf26))
        add(rf23, rf23, rf25)
        add(rf23, rf23, rf26)
        sub(rf24, rf24, 1, cond="pushz")
        lp.b(cond="na0").unif_addr(rf13)
        nop()
        nop()
        nop()
    for k, reg in enumerate([rf16, rf17, rf18, rf19, rf20, rf21, rf22, rf23]):
        mov(tmud, reg)
        mov(tmua, rf10)
        add(rf10, rf10, 4)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()



# ---------------------------------------------------------------------------------------------
# Q4 GEMV: y = W x for one token, W int4 (offset-8) with an fp16 scale per row per 32 inputs,
# x int8 per 32-block with an f32 scale.  Two rows share one 32-bit lane word ("SWAR"):
#   word k of a block, lane l:  bits 4n..4n+3   = u[rowA][4k+n]
#                               bits 16+4n..    = u[rowB][4k+n]      (u = w + 8, 0..15)
# smul24((w>>4n) & 0x000F000F, x) yields both rows' products at once.  A block's 32 products
# sum to H = SA + SB*65536 (mod 2^32); subtracting C' = 8*sum(x)*65537 - 32768 leaves the true
# signed sums (|T| <= 32512) biased into two 16-bit fields, so one split per block suffices.
#
# Work: items i = rg*S + sl (rg = 32-row group, sl = K slice); batch b does items b, b+8, ...
# Streams per item: weights (per block 2 x 256 B: lanes' words 0-3 then 4-7), scales (per block
# 64 B: lane word = f16(dA) | f16(dB)<<16).  Output: out[sl*R + row] f32 partial sums.
#
# Uniforms: ONE stream.  Reading x through the separate unifa stream while tmuau reads TMU config
# words from the main stream ran at half speed (measured: either alone is fast), so the x values,
# dx, C' and the TMU config words all live in one main stream per K slice, in exactly the order
# the code consumes them (GEMV_PATTERN, one 4-block group; P is the word before the first group).
# Header (11 words, read once): n_items, w, s, xs (slice 0 stream), out, item_w_bytes,
# item_s_bytes, slice_stream_bytes, out_slice_bytes, n_groups, log2(S).
# ---------------------------------------------------------------------------------------------
GEMV_CFG_P = 0xFCFFFCFC   # prologue lookups A0 B0 | block 0's S0 A1
GEMV_CFG_L = (0xFCFCFFFC, 0xFFFCFCFF, 0xFCFFFCFC)
GEMV_PATTERN: list = []   # filled while assembling k_gemv_q4 (default variant)
GEMV_PATTERNS: dict = {}  # per variant name (uni_per_word experiments)


@qpu
def k_gemv_q4(asm, debug: bool = False, upw: int = 4) -> None:
    """upw < 4: timing experiment only (wrong results) - fewer x uniforms per weight word."""
    (rNI, rWB, rSB, rXS, rOB, rIWB, rISB, rXSB, rOSB, rNG, rSSH) = rf[10:21]
    rM, r4c, r8000, rFFFF, rSW, rSS, rL16, rL4 = rf[23:31]
    rItem, rAw, rAs, rG, rAccA, rAccB, rOutA, rOutB = rf[31:39]
    rW = rf[39]
    rH, rDX, rC, rS = (rf[40], rf[41]), (rf[42], rf[43]), (rf[44], rf[45]), (rf[46], rf[47])
    rUS, rDummy, rBatch, rSmask = rf[55], rf[56], rf[57], rf[58]
    pattern = []
    record = [False]   # only the group body is recorded

    for reg in (rNI, rWB, rSB, rXS, rOB, rIWB, rISB, rXSB, rOSB, rNG, rSSH):
        nop(sig=ldunifrf(reg))
    batch_index(rBatch)
    mov(r1, 15)
    shl(r2, r1, sh(16))
    bor(rM, r1, r2)
    mov(r4c, 4)
    mov(r1, 1)
    shl(r8000, r1, 15)
    mov(r1, -1)
    shr(rFFFF, r1, sh(16))
    mov(r1, 1)
    shl(rSW, r1, 8)
    mov(r1, 1)
    shl(rSS, r1, 6)
    eidx(r1)
    shl(rL16, r1, 4)
    shl(rL4, r1, 2)
    mov(r1, 1)
    shl(r1, r1, rSSH)
    sub(rSmask, r1, 1)
    mov(rItem, rBatch)
    # stream address of this batch's first item: xs + (item & (S-1)) * slice_stream_bytes
    band(r1, rItem, rSmask)
    umul24(r1, r1, rXSB)
    add(rUS, r1, rXS)
    # One thread switch: afterwards TMU reads queue without per-read thrsw.
    nop(sig=thrsw)
    nop()
    nop()
    b(R.item_top, cond="always").unif_addr(rUS)
    nop()
    nop()
    nop()

    def rec(*ev):
        if record[0]:
            pattern.append(ev)

    def word(k, w, s1_mul=None, s3_mov=False, s7_dst=None, s8=None):
        U = [ldunif if i < upw else None for i in range(4)]
        for i in range(upw):
            pass
        if upw > 0:
            rec("x", k, 4 * w)
        if s1_mul is None:
            band(r1, r0, rM, sig=U[0]).add(r4, r4, r3)
        else:
            band(r1, r0, rM, sig=U[0]).add(s1_mul, r4, r3)
        if upw > 1:
            rec("x", k, 4 * w + 1)
        shr(rW, r0, r4c, sig=U[1]).smul24(r3, r1, r5)
        if s3_mov:
            band(r2, rW, rM).mov(r4, r3)
        else:
            band(r2, rW, rM).add(r4, r4, r3)
        if upw > 2:
            rec("x", k, 4 * w + 2)
        shr(rW, rW, r4c, sig=U[2]).smul24(r3, r2, r5)
        band(r1, rW, rM).add(r4, r4, r3)
        if upw > 3:
            rec("x", k, 4 * w + 3)
        shr(rW, rW, r4c, sig=U[3]).smul24(r3, r1, r5)
        band(r2, rW, rM, sig=ldtmu(s7_dst if s7_dst is not None else r0)).add(r4, r4, r3)
        if s8 is None:
            nop().smul24(r3, r2, r5)
        else:
            s8()

    def epi(pp):
        sub(r1, rH[pp], rC[pp])
        band(r2, r1, rFFFF)
        asr(r1, r1, sh(16)).sub(r2, r2, r8000)
        itof(r2, r2)
        itof(r1, r1).fmul(r2, r2, rDX[pp])
        nop().fmul(r1, r1, rDX[pp])
        nop().fmul(r2, r2, rS[pp].unpack("l"))
        fadd(rAccA, rAccA, r2).fmul(r1, r1, rS[pp].unpack("h"))
        fadd(rAccB, rAccB, r1)

    cfg_seen = [0]

    def tmu_lookup(addr, kind_au):
        def f():
            if kind_au:
                rec("cfg", cfg_seen[0])
                cfg_seen[0] += 1
            mov(tmuau if kind_au else tmua, addr).smul24(r3, r2, r5)
        return f

    def s8_op(fn):
        def f():
            fn().smul24(r3, r2, r5)
        return f

    # lookups issued inside the 4-block group body: (block, kind) -> uses tmuau?
    AU = {(0, "B"), (2, "S"), (3, "A")}

    L.item_top
    sub(null, rItem, rNI, cond="pushn")
    b(R.done, cond="allna")
    nop()
    nop()
    nop()
    shr(rf48, rItem, rSSH)  # rg
    band(rf49, rItem, rSmask)  # sl
    umul24(r3, rItem, rIWB)
    add(r3, r3, rWB)
    add(rAw, r3, rL16)
    umul24(r3, rItem, rISB)
    add(r3, r3, rSB)
    add(rAs, r3, rL4)
    umul24(r3, rf49, rOSB)
    add(r3, r3, rOB)
    shl(r1, rf48, 7)
    add(r3, r3, r1)
    add(rOutA, r3, rL4)
    add(rOutB, rOutA, rSS)
    mov(rAccA, 0)
    mov(rAccB, 0)
    mov(rS[1], 0)
    mov(rDX[1], 0)
    mov(rC[1], 0)
    mov(r3, 0)
    mov(r4, 0)
    mov(rG, rNG)
    # prologue lookups A(0) B(0): tmuau takes P, the first word of this slice's stream
    mov(tmuau, rAw)
    add(rAw, rAw, rSW)
    mov(tmua, rAw)
    add(rAw, rAw, rSW)
    nop(sig=ldtmu(r0))  # w0 of block 0

    L.group_top
    record[0] = True
    for k in range(4):
        par, pp = k % 2, 1 - k % 2
        # The TMU output fifo must never hold more than 8 words (it cannot stall; overflow
        # silently corrupts results - measured).  This kernel pops one word per 8 instructions,
        # so everything requested has usually arrived: keep <= 8 words requested-but-unpopped.
        #   W0.s8 S(b)   W1.s8 As += 64   W3.s8 A(b+1)   W4.s8 Aw += 256
        #   W5.s8 (k=3) G -= 1   W7.s8 B(b+1)   E0 Aw += 256
        word(k, 0, s1_mul=rH[pp], s3_mov=True, s8=tmu_lookup(rAs, (k, "S") in AU))
        epi(pp)
        word(k, 1, s8=s8_op(lambda: add(rAs, rAs, rSS)))
        word(k, 2)
        word(k, 3, s8=tmu_lookup(rAw, (k, "A") in AU))
        word(k, 4, s8=s8_op(lambda: add(rAw, rAw, rSW)))
        if k == 3:
            word(k, 5, s8=s8_op(lambda: sub(rG, rG, 1, cond="pushz")))
        else:
            word(k, 5)
        word(k, 6)
        word(k, 7, s7_dst=rS[par], s8=tmu_lookup(rAw, (k, "B") in AU))
        if k == 3:
            b(R.group_top, cond="na0")
        rec("dx", k)
        add(rAw, rAw, rSW, sig=ldunifrf(rDX[par]))
        rec("c", k)
        nop(sig=ldunifrf(rC[par]))
        nop(sig=ldtmu(r0))
    record[0] = False

    # flush the last block (parity 1: the group has 4 blocks)
    nop().add(rH[1], r4, r3)
    epi(1)
    # drain the 7 read-ahead words (A(N) w1-3, B(N)); L2's last two config bytes (S, A) are still
    # pending, so spend them on a dummy scalar + a dummy vec4 read and drain those 5 words too
    for _ in range(7):
        nop(sig=ldtmu(rDummy))
    mov(tmua, rAs)
    mov(tmua, rAw)
    for _ in range(5):
        nop(sig=ldtmu(rDummy))
    if debug:  # dump internals per lane to out + 4096 + lane*64 (first item only matters)
        eidx(r1)
        shl(r1, r1, 6)
        add(r1, r1, rOB)
        mov(r2, 1)
        shl(r2, r2, 12)
        add(r1, r1, r2)
        for reg in (rH[0], rH[1], rS[0], rS[1], rDX[0], rDX[1], rC[0], rC[1], rAccA, rAccB, r0, r4, rAw, rAs):
            mov(tmud, reg)
            mov(tmua, r1)
            add(r1, r1, 4)
    mov(tmud, rAccA)
    mov(tmua, rOutA)
    mov(tmud, rAccB)
    mov(tmua, rOutB)
    # next item and its slice's stream
    add(rItem, rItem, 8)
    band(r1, rItem, rSmask)
    umul24(r1, r1, rXSB)
    add(rUS, r1, rXS)
    b(R.item_top, cond="always").unif_addr(rUS)
    nop()
    nop()
    nop()

    L.done
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()

    assert cfg_seen[0] == 3 and len(pattern) == 4 * (8 * upw + 2) + 3, (cfg_seen[0], len(pattern))
    GEMV_PATTERNS[upw] = list(pattern)
    if upw == 4:
        GEMV_PATTERN[:] = pattern



# ---------------------------------------------------------------------------------------------
# Q4 GEMV, 4 rows per lane (k_gemv_q4x4).  Same numbers as k_gemv_q4, but each lane carries two
# SWAR row pairs (P = rows A,B and Q = rows C,D of a 64-row group: lane l has rows l, 16+l,
# 32+l, 48+l), so every x value feeds two smul24s.  That halves the uniform reads per weight byte
# (with the TMU streaming, 4 uniform reads per 8 instructions ran at half speed, 2 per 8 cost ~5%).
#
# Per block and lane: weight words P0 Q0 .. P7 Q7 in four vec4 lookups L1..L4 (memory: 4 x 256 B,
# lane l's 16 B at +l*16), scale words sP sQ in one vec2 lookup LS (128 B per block, lane at +l*8).
# The TMU output fifo holds at most 8 words: the schedule never has more unpopped.
#
# The loop body is ONE block (~150 instructions): a 4-block body (4.6 KB) missed the QPU
# instruction cache ~14k times per call (hardware counters).  Every lookup is a tmuau with its
# own config word from the stream (a tmuau replaces leftover config bytes - measured), so the
# lookup count per block need not divide 4.  Configs are 0xFFFFFFFC (vec4) / 0xFFFFFFFA (vec2):
# their unused bytes are the 32-bit default, so nothing stale can reach a later TMU write.
# Prefetch: the 8-word fifo allows only ~500 ns of read-ahead, so each block also issues two
# TMU prefetch lookups (op 0: they fill the caches but return nothing to the fifo - measured)
# GEMVX4_PF blocks ahead: weights with lanes 64 B apart (16 x 64 B = one block), and scales.
# Stream per K slice: 2*GEMVX4_PF prefetch configs + 2 configs (prologue), then GEMVX4_PATTERN
# per block.  Header (13 words): n_items, w, s, xs, out, item_w_bytes, item_s_bytes,
# slice_stream_bytes, out_slice_bytes, n_blocks, log2(S), pf_w_bytes, pf_s_bytes.
# items = (R/64) * S.
# ---------------------------------------------------------------------------------------------
GEMVX4_CFG_V4 = 0xFFFFFFFC
GEMVX4_CFG_V2 = 0xFFFFFFFA
GEMVX4_CFG_PF = 0xFFFFFF87   # u32 prefetch (op 0)
GEMVX4_PF = 0                # blocks of prefetch distance (0 = off)
GEMVX4_PATTERN: list = []


@qpu
def k_gemv_q4x4(asm, rewind: bool = False, groups: int = 1) -> None:
    """rewind: timing experiment only (wrong results) - every block re-reads block 0's stream.
    groups=2 (layout rpl 8): each item is two 64-row groups; every block is run for group 0, the
    uniform stream is rewound, and the same x block (now in the uniform cache) feeds group 1.
    Uniform-cache misses on the x stream were the main stall (a cache-resident stream ran at
    6.8 vs 4.8 GB/s), and this halves them at no instruction cost."""
    assert groups in (1, 2)
    (rNI, rWB, rSB, rXS, rOB, rIWB, rISB, rXSB, rOSB, rNB, rSSH) = rf[10:21]
    rM, rFFFF, r8000, rSW, rSS, rL16, rL8, rL4 = rf[21:29]
    rItem, rAw, rAs, rG, rOut, rUS = rf[29:35]
    rAcc = rf[35:39]
    rT, rAQ, rSP, rSQ, rDX, rC = rf[39:45]
    rDummy, rBatch, rSmask, rRG, rSL, rC64 = rf[45:51]
    rPw, rPs, rK1024, rL64, rPFW, rPFS = rf[51:57]
    rAccG = [rAcc, rf[58:62]]
    rBlk, rPB = rf[62], rf[63]   # uniform address of the current block's x pattern; its size
    pattern = []
    prologue = []
    record = [False]

    def rec(*ev):
        if record[0]:
            pattern.append(ev)

    def rec_pro(kind):
        prologue.append(kind)

    for reg in (rNI, rWB, rSB, rXS, rOB, rIWB, rISB, rXSB, rOSB, rNB, rSSH, rPFW, rPFS, rPB, rf57):
        nop(sig=ldunifrf(reg))  # rf57: bytes before block 0's pattern in a slice stream
    batch_index(rBatch)
    mov(r1, 15)
    shl(r2, r1, sh(16))
    bor(rM, r1, r2)
    mov(r1, 1)
    shl(r8000, r1, 15)
    mov(r1, -1)
    shr(rFFFF, r1, sh(16))
    mov(r1, 1)
    shl(rSW, r1, 8)
    mov(r1, 1)
    shl(rSS, r1, 7)
    mov(r1, 1)
    shl(rC64, r1, 6)
    mov(r1, 1)
    shl(rK1024, r1, 10)
    eidx(r1)
    shl(rL16, r1, 4)
    shl(rL8, r1, 3)
    shl(rL4, r1, 2)
    shl(rL64, r1, 6)
    mov(r1, 1)
    shl(r1, r1, rSSH)
    sub(rSmask, r1, 1)
    mov(rItem, rBatch)
    band(r1, rItem, rSmask)
    umul24(r1, r1, rXSB)
    add(rUS, r1, rXS)
    nop(sig=thrsw)
    nop()
    nop()
    b(R.item_top, cond="always").unif_addr(rUS)
    nop()
    nop()
    nop()

    def period(m, first=False, last=False, issue=None, a15=None):
        """16 instructions: x values 4m..4m+3 against words P_m (r0) and Q_m (r1).
        issue = 'W' (vec4 at rAw) or 'S' (vec2 at rAs): address bumped at a15, tmuau at a16.
        first: fresh accumulators.  last: pop the scale words instead of the next words."""
        rec("x", 4 * m)
        if first:
            band(r2, r0, rM, sig=ldunif)
        else:
            band(r2, r0, rM, sig=ldunif).add(rAQ, rAQ, r3)
        band(rT, r1, rM).smul24(r3, r2, r5)
        if first:
            shr(r2, r0, 4).mov(r4, r3)
        else:
            shr(r2, r0, 4).add(r4, r4, r3)
        rec("x", 4 * m + 1)
        band(r2, r2, rM, sig=ldunif).smul24(r3, rT, r5)
        if first:
            shr(rT, r1, 4).mov(rAQ, r3)
        else:
            shr(rT, r1, 4).add(rAQ, rAQ, r3)
        band(rT, rT, rM).smul24(r3, r2, r5)
        shr(r2, r0, 8).add(r4, r4, r3)
        rec("x", 4 * m + 2)
        band(r2, r2, rM, sig=ldunif).smul24(r3, rT, r5)
        shr(rT, r1, 8).add(rAQ, rAQ, r3)
        band(rT, rT, rM).smul24(r3, r2, r5)
        shr(r2, r0, 12).add(r4, r4, r3)
        rec("x", 4 * m + 3)
        band(r2, r2, rM, sig=ldunif).smul24(r3, rT, r5)
        shr(rT, r1, 12).add(rAQ, rAQ, r3)
        band(rT, rT, rM, sig=ldtmu(rSP if last else r0)).smul24(r3, r2, r5)
        pop2 = ldtmu(rSQ if last else r1)
        if issue in (None, "PW", "PS"):
            if a15 is None:
                nop(sig=pop2).add(r4, r4, r3)
            else:
                a15(pop2).add(r4, r4, r3)
            if issue is None:
                nop().smul24(r3, rT, r5)
            else:
                rec("cfg", issue)
                mov(tmuau, rPw if issue == "PW" else rPs).smul24(r3, rT, r5)
        elif issue == "W":
            rec("cfg", "W")
            add(rAw, rAw, rSW, sig=pop2).add(r4, r4, r3)
            mov(tmuau, rAw).smul24(r3, rT, r5)
        else:
            rec("cfg", "S")
            add(rAs, rAs, rSS, sig=pop2).add(r4, r4, r3)
            mov(tmuau, rAs).smul24(r3, rT, r5)

    def boundary(g=0):
        """after period 7: C', dx, both pairs' block results, then the next block's first words.
        The last group closes the block loop; with 2 groups, group 0 instead rewinds the uniform
        stream to this block's x pattern for group 1.  Either branch's 3 delay slots are the last
        3 instructions here (no uniform reads in them)."""
        acc = rAccG[g]
        last = g == groups - 1
        rec("c")
        if groups == 2 and last:
            add(rBlk, rBlk, rPB, sig=ldunifrf(rC))  # next block's pattern
        else:
            nop(sig=ldunifrf(rC))
        rec("dx")
        # P: H = r4 (complete); Q: H = rAQ + r3 (Q3 product still pending)
        sub(r0, r4, rC, sig=ldunifrf(rDX)).add(r1, rAQ, r3)
        band(r2, r0, rFFFF).sub(r1, r1, rC)
        asr(r0, r0, sh(16)).sub(r2, r2, r8000)
        band(r3, r1, rFFFF)
        asr(r1, r1, sh(16)).sub(r3, r3, r8000)
        if last:
            itof(r2, r2).sub(rG, rG, 1, cond="pushz")  # block counter on the free mul slot
        else:
            itof(r2, r2)
        itof(r0, r0).fmul(r2, r2, rDX)
        itof(r3, r3).fmul(r0, r0, rDX)
        itof(r1, r1).fmul(r3, r3, rDX)
        nop().fmul(r1, r1, rDX)
        nop().fmul(r2, r2, rSP.unpack("l"))
        fadd(acc[0], acc[0], r2).fmul(r0, r0, rSP.unpack("h"))
        fadd(acc[1], acc[1], r0).fmul(r3, r3, rSQ.unpack("l"))
        if not last:
            b(R.group1, cond="always").unif_addr(rBlk)
        elif rewind:
            b(R.block_top, cond="na0").unif_addr(rf57)
        else:
            b(R.block_top, cond="na0")
        fadd(acc[2], acc[2], r3).fmul(r1, r1, rSQ.unpack("h"))
        fadd(acc[3], acc[3], r1, sig=ldtmu(r0))
        nop(sig=ldtmu(r1))

    # per block, lookups in issue order: L3 @p0, L4 @p2, LS @p4, L1' @p5, L2' @p7;
    # prefetches (fifo-free) @p1 weights, @p3 scales; their pointers advance @p3 and @p6
    SCHED = {0: "W", 1: "PW", 2: "W", 3: "PS", 4: "S", 5: "W", 7: "W"}
    A15 = {3: lambda sg: add(rPw, rPw, rK1024, sig=sg), 6: lambda sg: add(rPs, rPs, rSS, sig=sg)}
    if not GEMVX4_PF:  # measured faster without (prefetches compete for TMU/uniform slots)
        SCHED = {0: "W", 2: "W", 4: "S", 5: "W", 7: "W"}
        A15 = {}

    L.item_top
    sub(null, rItem, rNI, cond="pushn")
    b(R.done, cond="allna")
    nop()
    nop()
    nop()
    shr(rRG, rItem, rSSH)  # 64-row group (128 with groups=2)
    band(rSL, rItem, rSmask)  # K slice
    umul24(r3, rItem, rIWB)
    add(r3, r3, rWB)
    add(rAw, r3, rL16)
    add(r2, r3, rL64)  # prologue prefetch of the first GEMVX4_PF blocks, then rPw runs ahead
    for _ in range(GEMVX4_PF):
        rec_pro("PW")
        mov(tmuau, r2)
        add(r2, r2, rK1024)
    mov(rPw, r2)
    umul24(r3, rItem, rISB)
    add(r3, r3, rSB)
    add(r3, r3, rL8)
    mov(r2, r3)
    for _ in range(GEMVX4_PF):
        rec_pro("PS")
        mov(tmuau, r2)
        add(r2, r2, rSS)
    mov(rPs, r2)
    sub(rAs, r3, rSS)  # every LS issue bumps the address first
    umul24(r3, rSL, rOSB)
    add(r3, r3, rOB)
    shl(r1, rRG, 8 if groups == 1 else 9)  # rg * (64 or 128) rows * 4 B
    add(r3, r3, r1)
    add(rOut, r3, rL4)
    for g in range(groups):
        for acc in rAccG[g]:
            mov(acc, 0)
    mov(rG, rNB)
    add(rBlk, rUS, rf57)
    # prologue: L1(0), L2(0) (each tmuau takes its config from the stream), then pop P0 Q0
    mov(tmuau, rAw)
    add(rAw, rAw, rSW)
    mov(tmuau, rAw)
    nop(sig=ldtmu(r0))
    nop(sig=ldtmu(r1))
    if rewind:
        mov(r2, 1)
        shl(r2, r2, 3)
        add(rf57, rUS, r2)  # stream start + the 2 prologue configs (prefetch off)

    L.block_top
    for g in range(groups):
        if g == 1:
            L.group1
        record[0] = g == 0
        for m in range(8):
            period(m, first=(m == 0), last=(m == 7), issue=SCHED.get(m), a15=A15.get(m))
        boundary(g)
    record[0] = False

    # drain the read-ahead: L1(N) rest (2) + L2(N) (4)
    for _ in range(6):
        nop(sig=ldtmu(rDummy))
    mov(r1, rOut)
    for g in range(groups):
        for i in range(4):
            mov(tmud, rAccG[g][i])
            mov(tmua, r1)
            add(r1, r1, rC64)
    add(rItem, rItem, 8)
    band(r1, rItem, rSmask)
    umul24(r1, r1, rXSB)
    add(rUS, r1, rXS)
    b(R.item_top, cond="always").unif_addr(rUS)
    nop()
    nop()
    nop()

    L.done
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()

    assert len(pattern) == 34 + 5 + (2 if GEMVX4_PF else 0), len(pattern)
    assert prologue == ["PW"] * GEMVX4_PF + ["PS"] * GEMVX4_PF, prologue
    GEMVX4_PATTERN[:] = pattern


@qpu
def k_tmucfg(asm, use_unifa: int = 0) -> None:
    """TMU config-sequence probe.  uniforms: out, wbase, sbase, cfg(P).
    Lookups: tmuau A0=w+l*16 (vec4), tmua B0=w+256+l*16 (vec4), tmua S0=s+l*4 (u32), tmua A1=w+512+l*16 (vec4).
    out[l*16 + i] = i-th popped word (13 words)."""
    nop(sig=ldunifrf(rf10))
    nop(sig=ldunifrf(rf11))
    nop(sig=ldunifrf(rf12))
    nop(sig=ldunifrf(rf14))  # unifa stream (only used when use_unifa)
    if use_unifa:
        mov(unifa, rf14)
        nop()
        nop()
        nop()
    eidx(r0)
    shl(r1, r0, 4)
    add(rf11, rf11, r1)
    shl(r1, r0, 2)
    add(rf12, rf12, r1)
    shl(r1, r0, 6)
    add(rf10, rf10, r1)
    mov(r1, 1)
    shl(rf13, r1, 8)
    nop(sig=thrsw)
    nop()
    nop()
    mov(tmuau, rf11)
    add(rf11, rf11, rf13, sig=ldunifa) if use_unifa == 2 else add(rf11, rf11, rf13)
    mov(tmua, rf11)
    add(rf11, rf11, rf13, sig=ldunifa) if use_unifa == 2 else add(rf11, rf11, rf13)
    mov(tmua, rf12)
    mov(tmua, rf11)
    for i in range(13):
        nop(sig=ldtmu(rf[20 + i]))
    for i in range(13):
        mov(tmud, rf[20 + i])
        mov(tmua, rf10)
        add(rf10, rf10, 4)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()



@qpu
def k_fifo(asm, n: int = 2, vec: int = 4, wait: int = 600) -> None:
    """TMU output-fifo capacity probe: issue n lookups of `vec` words back to back, idle so all
    data arrives, then pop everything.  uniforms: out, src, cfg words (one per 4 lookups).
    Lane l, lookup i reads src + i*256 + l*16 (vec4) or src + i*64 + l*4 (scalar).
    out[l*64 + w] = w-th popped word."""
    nop(sig=ldunifrf(rf10))
    nop(sig=ldunifrf(rf11))
    eidx(r0)
    shl(r1, r0, 4 if vec == 4 else 2)
    add(rf11, rf11, r1)
    shl(r1, r0, 8)
    add(rf10, rf10, r1)
    mov(r1, 1)
    shl(rf13, r1, 8 if vec == 4 else 6)
    nop(sig=thrsw)
    nop()
    nop()
    for i in range(n):
        if vec == 4:
            mov(tmuau if i % 4 == 0 else tmua, rf11)
        else:
            mov(tmua, rf11)
        add(rf11, rf11, rf13)
    # idle: let every lookup land in the output fifo
    mov(r1, 15)
    shl(rf14, r1, 6)  # 960 idle iterations (~4k instructions)
    with loop as lp:
        sub(rf14, rf14, 1, cond="pushz")
        lp.b(cond="na0")
        nop()
        nop()
        nop()
    for i in range(n * vec):
        nop(sig=ldtmu(rf[16 + i % 40]))
        mov(tmud, rf[16 + i % 40])
        mov(tmua, rf10)
        add(rf10, rf10, 4)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()



@qpu
def k_tmurepl(asm) -> None:
    """Does a tmuau replace leftover config bytes or queue behind them?
    uniforms: out, src, C1, C2.  Lookups (lane l at src + i*256 + l*16): tmuau(C1), tmuau(C2), tmua.
    C1 = 0xFFFFFAFC (vec4, then vec2 left over), C2 = 0xFFFFFFFF (32-bit).
    replace -> pops 4 + 1 + 1 words; queue -> 4 + 2 + 1.  Pops 7 words, then writes them and the
    count of nonzero ones (src words are nonzero, a pop of an empty fifo would hang instead)."""
    nop(sig=ldunifrf(rf10))
    nop(sig=ldunifrf(rf11))
    eidx(r0)
    shl(r1, r0, 4)
    add(rf11, rf11, r1)
    shl(r1, r0, 5)
    add(rf10, rf10, r1)
    mov(r1, 1)
    shl(rf13, r1, 8)
    nop(sig=thrsw)
    nop()
    nop()
    mov(tmuau, rf11)
    add(rf11, rf11, rf13)
    mov(tmuau, rf11)
    add(rf11, rf11, rf13)
    mov(tmua, rf11)
    for i in range(6):
        nop(sig=ldtmu(rf[20 + i]))
    for i in range(6):
        mov(tmud, rf[20 + i])
        mov(tmua, rf10)
        add(rf10, rf10, 4)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()



@qpu
def k_prefetch(asm, n_pf: int = 4) -> None:
    """Does a TMU prefetch (op 0) lookup put words in the output fifo?
    uniforms: out, src, cfg_pf, cfg_rd.  n_pf prefetch lookups (tmuau each) at src + 4096 + i*256,
    then one regular vec4 read at src; pops 4 words -> out[l*4..].  If prefetches returned data
    the pops would come from src+4096 (or the fifo would overflow)."""
    nop(sig=ldunifrf(rf10))
    nop(sig=ldunifrf(rf11))
    eidx(r0)
    shl(r1, r0, 4)
    add(rf11, rf11, r1)
    add(rf10, rf10, r1)
    mov(r1, 1)
    shl(rf13, r1, 8)
    shl(rf14, r1, 12)
    nop(sig=thrsw)
    nop()
    nop()
    add(rf15, rf11, rf14)
    for _ in range(n_pf):
        mov(tmuau, rf15)
        add(rf15, rf15, rf13)
    mov(tmuau, rf11)
    for i in range(4):
        nop(sig=ldtmu(rf[20 + i]))
    for i in range(4):
        mov(tmud, rf[20 + i])
        mov(tmua, rf10)
        add(rf10, rf10, 4)
    tmuwt()
    barrierid(syncb, sig=thrsw)
    nop()
    nop()
    end_program()


KERNELS = {
    "ident": k_ident,
    "probe": k_probe,
    "flag": k_flag,
    "sum": k_sum,
    "sum2": lambda asm: k_sum(asm, reqs=2),
    "sum3": lambda asm: k_sum(asm, reqs=3),
    "gemv_q4": k_gemv_q4,
    "gemv_q4_dbg": lambda asm: k_gemv_q4(asm, debug=True),
    "gemv_q4x4": k_gemv_q4x4,
    "gemv_q4x4g2": lambda asm: k_gemv_q4x4(asm, groups=2),
    "gemv_q4x4_rw": lambda asm: k_gemv_q4x4(asm, rewind=True),
    "gemv_q4_u2": lambda asm: k_gemv_q4(asm, upw=2),
    "gemv_q4_u1": lambda asm: k_gemv_q4(asm, upw=1),
    "gemv_q4_u0": lambda asm: k_gemv_q4(asm, upw=0),
    "tmucfg": k_tmucfg,
    "tmurepl": k_tmurepl,
    "prefetch4": lambda asm: k_prefetch(asm, n_pf=4),
    "prefetch12": lambda asm: k_prefetch(asm, n_pf=12),
    "fifo_v4_2": lambda asm: k_fifo(asm, n=2, vec=4),
    "fifo_v4_3": lambda asm: k_fifo(asm, n=3, vec=4),
    "fifo_v4_4": lambda asm: k_fifo(asm, n=4, vec=4),
    "fifo_s_8": lambda asm: k_fifo(asm, n=8, vec=1),
    "fifo_s_10": lambda asm: k_fifo(asm, n=10, vec=1),
    "fifo_s_12": lambda asm: k_fifo(asm, n=12, vec=1),
    "fifo_s_16": lambda asm: k_fifo(asm, n=16, vec=1),
    "tmucfg_ua1": lambda asm: k_tmucfg(asm, use_unifa=1),
    "tmucfg_ua2": lambda asm: k_tmucfg(asm, use_unifa=2),
}


def main(out_path: str) -> None:
    lines = ["/* Generated by kernels/gen.py - do not edit. */", "#pragma once", "#include <stdint.h>", "",
             f"#define GEMV_CFG_P 0x{GEMV_CFG_P:08x}u",
             "#define GEMV_CFG_L0 0x%08xu" % GEMV_CFG_L[0],
             "#define GEMV_CFG_L1 0x%08xu" % GEMV_CFG_L[1],
             "#define GEMV_CFG_L2 0x%08xu" % GEMV_CFG_L[2], ""]
    codes = {name: assemble(fn) for name, fn in KERNELS.items()}
    # x-stream consumption order of one 4-block group: k*64 + j (x), k*64+32 (dx), k*64+33 (C'),
    # 1000+n (TMU config word Ln)
    enc = []
    for ev in GEMV_PATTERN:
        if ev[0] == "x":
            enc.append(ev[1] * 64 + ev[2])
        elif ev[0] == "dx":
            enc.append(ev[1] * 64 + 32)
        elif ev[0] == "c":
            enc.append(ev[1] * 64 + 33)
        else:
            enc.append(1000 + ev[1])
    for upw, pat in sorted(GEMV_PATTERNS.items()):
        if upw == 4:
            continue
        pos = [i for i, ev in enumerate(pat) if ev[0] == "cfg"]
        lines.append(f"#define GEMV_U{upw}_PATTERN_LEN {len(pat)}u")
        lines.append(f"static const uint16_t GEMV_U{upw}_CFG_POS[3] = {{{', '.join(map(str, pos))}}};")
    enc4 = []
    for ev in GEMVX4_PATTERN:  # j (x), 32 (dx), 33 (C'), 1000 vec4 cfg, 1001 vec2 cfg, 1002 prefetch
        if ev[0] == "x":
            enc4.append(ev[1])
        elif ev[0] == "dx":
            enc4.append(32)
        elif ev[0] == "c":
            enc4.append(33)
        else:
            enc4.append({"W": 1000, "S": 1001, "PW": 1002, "PS": 1002}[ev[1]])
    lines.append(f"#define GEMVX4_CFG_V4 0x{GEMVX4_CFG_V4:08x}u")
    lines.append(f"#define GEMVX4_CFG_V2 0x{GEMVX4_CFG_V2:08x}u")
    lines.append(f"#define GEMVX4_CFG_PF 0x{GEMVX4_CFG_PF:08x}u")
    lines.append(f"#define GEMVX4_PF {GEMVX4_PF}u")
    lines.append(f"#define GEMVX4_PATTERN_LEN {len(enc4)}u")
    lines.append("static const uint16_t GEMVX4_PATTERN[%d] = {%s};" % (len(enc4), ", ".join(map(str, enc4))))
    lines.append(f"#define GEMV_PATTERN_LEN {len(enc)}u")
    lines.append("static const uint16_t GEMV_PATTERN[%d] = {%s};" % (len(enc), ", ".join(map(str, enc))))
    lines.append("")
    for name, fn in KERNELS.items():
        code = codes[name]
        body = ",\n".join("  0x%016xull" % c for c in code)
        lines.append(f"static const uint64_t K_{name.upper()}[{len(code)}] = {{\n{body}\n}};")
        lines.append(f"#define K_{name.upper()}_LEN {len(code)}u")
        lines.append("")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}: " + ", ".join(f"{n}={len(c)}" for n, c in codes.items()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "kernels_gen.h")
