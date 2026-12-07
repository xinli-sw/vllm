#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""frecv unit test on ONE GPU: every fake EP rank's dispatch runs concurrently on its own stream against one
shared workspace (all slices in one allocation), several rounds with varying T, buffers and ids sets.

Checks per rank and round:
  - landed payload / scale rows (src*T + t) == FlashInfer's canonical rows of the sources that target the rank;
  - recv_source_mask, the re-arm mask, received ids rows (invalid where nothing was sent), weights rows,
    topk_target_ranks of the rank's own tokens, weights landing rows re-armed;
  - with a slot: equal to FlashInfer's populate on the received rows (totals, CTA maps, counts; e2p local pattern,
    permuted rows inside each expert's range and distinct; p2t consistent; padding -1; weights);
  - after the close: the round's buffer rows and ids rows are armed again, the epoch advanced.
Needs CUDA_DEVICE_MAX_CONNECTIONS >= ranks (set below before CUDA init).
"""
import argparse
import os

os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")

import torch  # noqa: E402

H = 6144
PAY = H // 2
SC = H // 16


def canon_fp4(words: torch.Tensor) -> torch.Tensor:
    w = words.to(torch.int64) & 0xFFFFFFFF
    mag = w & 0x77777777
    nz = (mag | (mag >> 1) | (mag >> 2)) & 0x11111111
    return (w & (0x77777777 | (nz << 3))) & 0xFFFFFFFF


def canon_word(words: torch.Tensor) -> torch.Tensor:
    w = words.to(torch.int64) & 0xFFFFFFFF
    return torch.where(w == 0xFFFFFFFF, torch.full_like(w, 0x7FFFFFFF), w)


def as_words(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF


class FakeFI:
    """FlashInfer-like Lamport state per rank: round state + masks, topk_target_ranks, 2 ids sets, weights rows."""

    def __init__(self, ep, tmax, k, dev):
        rows = ep * tmax
        al = lambda n: (n + 255) // 256 * 256  # noqa: E731
        self.state = 0
        self.mask = 128
        self.ttr = al(128 + 8 * tmax)
        self.ids = al(self.ttr + tmax * k * 4)
        self.ids_set = al(rows * 32)
        self.w = self.ids + 2 * self.ids_set
        self.wbytes = al(rows * 32)
        self.slice = al(self.w + self.wbytes)
        self.ws = torch.zeros((ep, self.slice), dtype=torch.uint8, device=dev)
        self.ws[:, self.ids: self.ids + 2 * self.ids_set] = 0x88
        self.ws[:, self.w: self.w + self.wbytes] = 0xFF
        self.ep, self.tmax, self.k = ep, tmax, k

    def epoch(self, r):
        return int(self.ws[r, 0:4].view(torch.int32)[0])

    def recv_mask(self, r, T):
        return self.ws[r, self.mask: self.mask + 8 * T].view(torch.int64)

    def ttr_rows(self, r, n):
        return self.ws[r, self.ttr: self.ttr + n * self.k * 4].view(torch.int32).view(n, self.k)


def make_inputs(ep, T, k, n_exp, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ins = []
    for r in range(ep):
        n = int(torch.randint(0, T + 1, (1,), generator=g)) if r % 3 else T  # some ranks with fewer tokens
        x = torch.randint(0, 256, (n, PAY), generator=g, dtype=torch.int32).to(torch.uint8)
        if n:
            x[0, :64] = 0x88  # all -0 nibbles: canonicalized to 0
            x[-1, 64:128] = 0xFF
        sf = torch.randint(0, 256, (n, SC), generator=g, dtype=torch.int32).to(torch.uint8)
        if n:
            sf[0, :8] = 0xFF  # a 0xFFFFFFFF scale word
        ids = torch.stack([torch.randperm(n_exp, generator=g)[:k] for _ in range(n)]).to(torch.int32) if n else \
            torch.empty((0, k), dtype=torch.int32)
        if n > 2:  # skewed rows: several experts of one rank
            ids[1] = torch.arange(k, dtype=torch.int32) + (n_exp // ep) * (r % ep)
        w = torch.rand(n, k, generator=g)
        ins.append(tuple(t.to(dev).contiguous() for t in (x, sf, ids, w)))
    return ins


def run(args):
    import tvm_ffi
    from flashinfer.fused_moe import (
        populate_trtllm_moe_routing_metadata_,
        trtllm_moe_allocate_routing_metadata_multi_tile,
    )
    from flashinfer.tllm_enums import RoutingInputMode

    from vllm.models.deepseek_v32.nvidia.ops import frecv

    dev = torch.device("cuda", 0)
    ep, k, n_exp = args.ep, 8, args.experts
    nl = n_exp // ep
    tmax = args.tmax
    fi = FakeFI(ep, tmax, k, dev)
    nbytes = frecv.Buffers.nbytes(ep, tmax, H)
    frws = torch.empty((ep, nbytes), dtype=torch.uint8, device=dev)
    bufs = [frecv.Buffers(frws, ep, r, tmax, H, k) for r in range(ep)]
    for b in bufs:
        b.arm()
    mod = frecv._module()
    streams = [torch.cuda.Stream(device=dev) for _ in range(ep)]
    torch.cuda.synchronize()
    fails = 0
    for rnd, (T, beta, tile) in enumerate(zip(args.T, args.beta, args.tile)):
        ins = make_inputs(ep, T, k, n_exp, 1000 + rnd, dev)
        m = ep * T
        slots = []
        for r in range(ep):
            if tile <= 0:
                slots.append(None)
                continue
            dummy_ids = torch.zeros((m, k), dtype=torch.int32, device=dev)
            dummy_w = torch.zeros((m, k), dtype=torch.float32, device=dev)
            meta = trtllm_moe_allocate_routing_metadata_multi_tile(
                dummy_ids, num_experts=n_exp, top_k=k, local_expert_offset=r * nl, num_local_experts=nl,
                tile_ns=(tile,), routing_input_mode=RoutingInputMode.UnpackedPrecomputed, topk_weights=dummy_w)
            for t in meta.slots[0].tensors():
                if t.dtype == torch.int32:
                    t.fill_(12345)
            slots.append(meta.slots[0])
        epoch0 = fi.epoch(0)
        torch.cuda.synchronize()
        for r in range(ep):
            x, sf, ids, w = ins[r]
            s = slots[r]
            b = bufs[r]
            with tvm_ffi.use_torch_stream(torch.cuda.stream(streams[r])):
                mod.frecv_dispatch(
                    x, sf, ids, w, fi.ws, fi.ids, fi.ids_set, fi.w, fi.state, fi.mask, fi.ttr, frws,
                    b.pay_off[beta], b.sc_off[beta], b.recv_ids, b.recv_w, b.rearm, b.scratch,
                    None if s is None else s.total_num_padded_tokens,
                    None if s is None else s.expanded_idx_to_permuted_idx,
                    None if s is None else s.permuted_idx_to_token_idx,
                    None if s is None else s.expert_weights,
                    None if s is None else s.num_tokens_per_expert,
                    None if s is None else s.cta_idx_xy_to_batch_idx,
                    None if s is None else s.cta_idx_xy_to_mn_limit,
                    None if s is None else s.num_non_exiting_ctas,
                    max(tile, 0), r, T, n_exp, r * nl, nl, -1, 4 * 2_000_000_000, False)
        torch.cuda.synchronize()
        # ---------------------------------------------------------------- expected
        bad = []
        target = []  # target[s][t] = set of ranks
        for s_ in range(ep):
            ids = ins[s_][2].cpu()
            target.append([set(int(e) // nl for e in ids[t].tolist() if 0 <= e < n_exp) for t in range(ids.shape[0])])
        for r in range(ep):
            b = bufs[r]
            mine = frws[r]
            pay = mine[b.pay_off[beta]: b.pay_off[beta] + m * PAY].view(m, PAY)
            scl = mine[b.sc_off[beta]: b.sc_off[beta] + m * SC].view(m, SC)
            exp_mask = [0] * T
            for s_ in range(ep):
                x, sf, ids, w = ins[s_]
                for t in range(x.shape[0]):
                    if r not in target[s_][t]:
                        continue
                    exp_mask[t] |= 1 << s_
                    row = s_ * T + t
                    if not torch.equal(as_words(pay[row]), canon_fp4(as_words(x[t]))):
                        bad.append(f"r{r} payload row ({s_},{t})")
                    if not torch.equal(as_words(scl[row]), canon_word(as_words(sf[t]))):
                        bad.append(f"r{r} scale row ({s_},{t})")
                    if not torch.equal(b.recv_ids[row], ids[t]):
                        bad.append(f"r{r} ids row ({s_},{t})")
                    if not torch.equal(as_words(b.recv_w[row]), canon_word(as_words(w[t]))):
                        bad.append(f"r{r} weights row ({s_},{t})")
            for s_ in range(ep):
                n_s = ins[s_][0].shape[0]
                for t in range(T):
                    if not ((exp_mask[t] >> s_) & 1) and not bool((b.recv_ids[s_ * T + t] == -1).all()):
                        bad.append(f"r{r} ids row ({s_},{t}) not invalid")
                        break
                _ = n_s
            got_mask = fi.recv_mask(r, T).cpu().tolist()
            want = [v if v < (1 << 63) else v - (1 << 64) for v in exp_mask]
            if got_mask != want:
                bad.append(f"r{r} recv_source_mask {got_mask[:4]} vs {want[:4]}")
            if b.rearm[:T].cpu().tolist() != want:
                bad.append(f"r{r} rearm mask")
            n_r = ins[r][0].shape[0]
            if n_r:
                ids = ins[r][2].cpu()
                exp_ttr = []
                for t in range(n_r):
                    seen, row_ = set(), []
                    for e in ids[t].tolist():
                        rk = e // nl
                        row_.append(rk if rk not in seen else -1)
                        seen.add(rk)
                    exp_ttr.append(row_)
                if fi.ttr_rows(r, n_r).cpu().tolist() != exp_ttr:
                    bad.append(f"r{r} topk_target_ranks")
            wl = fi.ws[r, fi.w: fi.w + fi.wbytes]
            if not bool((wl == 0xFF).all()):
                bad.append(f"r{r} weights landing not re-armed")
            s = slots[r]
            if s is not None:
                ref = trtllm_moe_allocate_routing_metadata_multi_tile(
                    b.recv_ids[:m].contiguous(), num_experts=n_exp, top_k=k, local_expert_offset=r * nl,
                    num_local_experts=nl, tile_ns=(tile,), routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
                    topk_weights=b.recv_w[:m].contiguous())
                populate_trtllm_moe_routing_metadata_(ref, b.recv_ids[:m].contiguous(), b.recv_w[:m].contiguous())
                torch.cuda.synchronize()
                rs = ref.slots[0]
                tp = int(rs.total_num_padded_tokens.flatten()[0])
                nne = int(rs.num_non_exiting_ctas.flatten()[0])
                if int(s.total_num_padded_tokens.flatten()[0]) != tp or int(s.num_non_exiting_ctas.flatten()[0]) != nne:
                    bad.append(f"r{r} slot totals")
                if not torch.equal(rs.num_tokens_per_expert.flatten()[:n_exp], s.num_tokens_per_expert.flatten()[:n_exp]):
                    bad.append(f"r{r} slot ntpe")
                for name in ("cta_idx_xy_to_batch_idx", "cta_idx_xy_to_mn_limit"):
                    if not torch.equal(getattr(rs, name).flatten()[:nne], getattr(s, name).flatten()[:nne]):
                        bad.append(f"r{r} slot {name}")
                e2p_r = rs.expanded_idx_to_permuted_idx.flatten()[: m * k].long()
                e2p_s = s.expanded_idx_to_permuted_idx.flatten()[: m * k].long()
                if not torch.equal(e2p_r < 0, e2p_s < 0):
                    bad.append(f"r{r} slot e2p local pattern")
                loc = e2p_s >= 0
                le = b.recv_ids[:m].flatten().long() - r * nl
                cnt = rs.num_tokens_per_expert.flatten()[r * nl: r * nl + nl].long()
                ctas = (cnt + tile - 1) // tile
                base = torch.cumsum(torch.cat([torch.zeros(1, device=dev, dtype=torch.long), ctas[:-1]]), 0) * tile
                lo = base[le[loc]]
                hi = lo + cnt[le[loc]]
                if not bool(((e2p_s[loc] >= lo) & (e2p_s[loc] < hi)).all()):
                    bad.append(f"r{r} slot e2p outside the expert range")
                if e2p_s[loc].unique().numel() != int(loc.sum()):
                    bad.append(f"r{r} slot e2p not distinct")
                p2t = s.permuted_idx_to_token_idx.flatten().long()
                tok = torch.arange(m * k, device=dev) // k
                if not torch.equal(p2t[e2p_s[loc]], tok[loc]):
                    bad.append(f"r{r} slot p2t inconsistent")
                real = torch.zeros(tp, dtype=torch.bool, device=dev)
                real[e2p_s[loc]] = True
                if not bool((p2t[:tp][~real] == -1).all()):
                    bad.append(f"r{r} slot p2t padding")
                ws_s = s.expert_weights.flatten()[: m * k].view(torch.int32)
                ws_r = b.recv_w[:m].flatten().view(torch.int32)
                if not torch.equal(ws_s[loc], ws_r[loc]):
                    bad.append(f"r{r} slot weights")
        # ---------------------------------------------------------------- close
        for r in range(ep):
            b = bufs[r]
            with tvm_ffi.use_torch_stream(torch.cuda.stream(streams[r])):
                mod.frecv_close(fi.ws, fi.ids, fi.ids_set, fi.state, frws, b.pay_off[beta], b.sc_off[beta], b.rearm,
                                r, T, k, PAY, SC, False)
        torch.cuda.synchronize()
        for r in range(ep):
            b = bufs[r]
            mine = frws[r]
            if not bool((mine[b.pay_off[beta]: b.pay_off[beta] + b.pay_region] == 0x88).all()):
                bad.append(f"r{r} payload buffer not re-armed")
            if not bool((mine[b.sc_off[beta]: b.sc_off[beta] + b.sc_region] == 0xFF).all()):
                bad.append(f"r{r} scale buffer not re-armed")
            if not bool((fi.ws[r, fi.ids: fi.ids + 2 * fi.ids_set] == 0x88).all()):
                bad.append(f"r{r} ids rows not re-armed")
            if fi.epoch(r) != epoch0 + 1:
                bad.append(f"r{r} epoch {fi.epoch(r)} vs {epoch0 + 1}")
            if int(fi.ws[r, 4:8].view(torch.int32)[0]) != 0:
                bad.append(f"r{r} finished-block counter not reset")
            if int(b.scratch[64]) != 0 or bool((b.scratch[:64] != 0).any()):
                bad.append(f"r{r} scratch counters not reset")
        rows = sum(len(target[s_][t]) for s_ in range(ep) for t in range(len(target[s_])))
        print(f"round {rnd}: ep {ep} T {T} buffer {beta} tile {tile}: {rows} (src, target) rows; "
              f"{'PASS' if not bad else 'FAIL ' + '; '.join(bad[:8])}")
        fails += bool(bad)
    # ------------------------------------------------------------------------ timing (information only)
    if args.time and not fails:
        T, beta = args.T[0], args.beta[0]
        ins = make_inputs(ep, T, k, n_exp, 7, dev)
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        iters = 20
        torch.cuda.synchronize()
        ev[0].record()
        for _ in range(iters):
            for r in range(ep):
                x, sf, ids, w = ins[r]
                b = bufs[r]
                with tvm_ffi.use_torch_stream(torch.cuda.stream(streams[r])):
                    mod.frecv_dispatch(x, sf, ids, w, fi.ws, fi.ids, fi.ids_set, fi.w, fi.state, fi.mask, fi.ttr,
                                       frws, b.pay_off[beta], b.sc_off[beta], b.recv_ids, b.recv_w, b.rearm,
                                       b.scratch, None, None, None, None, None, None, None, None, 0, r, T, n_exp,
                                       r * nl, nl, -1, 4 * 2_000_000_000, False)
                    mod.frecv_close(fi.ws, fi.ids, fi.ids_set, fi.state, frws, b.pay_off[beta], b.sc_off[beta],
                                    b.rearm, r, T, k, PAY, SC, False)
        for s_ in streams:
            torch.cuda.current_stream().wait_stream(s_)
        ev[1].record()
        torch.cuda.synchronize()
        print(f"timing (one GPU, all {ep} ranks, dispatch + close per round): "
              f"{ev[0].elapsed_time(ev[1]) * 1000 / iters:.1f} us per round")
    print("ALL PASS" if not fails else f"{fails} ROUND(S) FAILED")
    return 0 if not fails else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=8)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--tmax", type=int, default=64)
    ap.add_argument("--T", type=int, nargs="+", default=[16, 9, 16, 5, 12, 16])
    ap.add_argument("--beta", type=int, nargs="+", default=[0, 1, 2, 0, 1, 0])
    ap.add_argument("--tile", type=int, nargs="+", default=[8, 0, 8, 16, 128, 8])
    ap.add_argument("--time", action="store_true")
    raise SystemExit(run(ap.parse_args()))
