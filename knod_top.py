#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""knod-top: what an AMD GPU's units are doing, in detail, live.

Three sources, none of which needs ROCm:

  waves   debugfs amdgpu_wave: every wave slot of every SIMD, sampled over
          and over.  Each SIMD's occupancy, the share of its waves' lanes
          EXEC has on, how many are stalled, held or in a barrier; each
          lane's share; which VMID and queue the waves belong to.
  grbm    debugfs amdgpu_regs: GRBM_STATUS, _STATUS2 and _STATUS_SE<n>
          sampled fast, for each block's busy share, the whole GPU and each
          shader engine.
  smu     sysfs gpu_metrics and friends: GFX and memory controller (UMC)
          activity, clocks, power, temperatures, VRAM in use.

Run as root on the machine with the GPU.  Keys: q quit, v the per-SIMD
view, c colours, a auto scale, +/- the interval, p pause.
"""

import argparse
import ctypes
import curses
import fcntl
import glob
import json
import locale
import os
import struct
import sys
import threading
import time

AMD = "0x1002"
# A share, 0..1, as a cell: a background from a ramp of the 256 colours,
# or a glyph - bars where the terminal takes UTF-8 - in a colour.
RAMPS = {
    "heat": [16, 52, 88, 124, 160, 196, 202, 208, 214, 220, 226, 227, 228,
             229, 230, 231],
    "grey": list(range(232, 256)),
}
BARS = " \u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"
ASCII = " .:-=+*#@"
BAR_COLORS_256 = [240, 25, 31, 37, 71, 142, 178, 208, 196]
BAR_COLORS_8 = ["BLUE", "BLUE", "CYAN", "GREEN", "GREEN", "YELLOW", "YELLOW",
                "RED", "RED"]
CELL = 2

# GRBM_STATUS (gc 10.3 and 11 alike), bit: name
GRBM_STATUS_BITS = {31: "GUI", 29: "CP", 22: "SPI", 14: "TA", 30: "CB",
                    26: "DB", 20: "SX", 21: "GE", 15: "GDS"}
GRBM_STATUS2_BITS = {16: "EA", 27: "TCP", 29: "CPC", 30: "CPG", 28: "CPF",
                     26: "RLC", 21: "SDMA"}
GRBM_SE_BITS = {27: "SPI", 25: "TA", 4: "TCP", 26: "SX", 21: "RMI",
                31: "CB", 30: "DB"}
REG_GRBM_STATUS = 0x0da4
REG_GRBM_STATUS2 = 0x0da2
REG_GRBM_SE = [0x0da5, 0x0da6, 0x0dae, 0x0daf, 0x0db0, 0x0db1]

# DRM_IOCTL_AMDGPU_INFO and AMDGPU_INFO_DEV_INFO's struct drm_amdgpu_info_device
DRM_IOCTL_AMDGPU_INFO = 0x40206445
AMDGPU_INFO_DEV_INFO = 0x16
DEV_INFO_SIZE = 440
DEV_INFO_CU_ACTIVE = 48
DEV_INFO_CU_BITMAP = 56
DEV_INFO_NUM_TCC = 252

# gfx12's wave registers, through SQ_IND (GC, BASE_IDX 0): STATUS, then
# PC, EXEC, HW_ID1, HW_ID2, GPR_ALLOC and IB_STS.  Read from a running
# gfx12 wave, any of them cuts it off from memory; so the waves are halted
# for the scan, as umr does: SQ_CMD SETHALT broadcast, then resumed.
SQ_IND_INDEX, SQ_IND_DATA, SQ_CMD = 0x1118, 0x1119, 0x111b
SQ_CMD_SETHALT, SQ_CMD_BROADCAST, SQ_CMD_DATA = 1, 1 << 4, 8
SQ12_STATUS = 0x102
SQ12_REGS = [0x140, 0x141, 0x27e, 0x27f, 0x117, 0x118, 0x105, 0x107]

# Performance counters: BASE_IDX 1 registers of gc 10.3, 11 and 12.
# CP_PERFMON_CNTL starts and stops every block's counters;
# RLC_PERFMON_CLK_CNTL keeps their clock on (gc 10.3), gc 11 and 12
# override its gating instead.  RLC_RLCS_PERFMON_CLK_CNTL_UCODE is gc 11's
# alone: gc 12 has it at 0x4ed5, and 0x4ed9 is something else there.
REG_CP_PERFMON_CNTL = 0x3808
REG_RLC_PERFMON_CLK_CNTL = 0x3ce4
REG_RLC_CGTT_MGCG_OVERRIDE = 0x4c48
MGCG_OVERRIDE_PERFMON_CLOCK = 1 << 10
REG_RLC_RLCS_PERFMON_CLK_CNTL_UCODE = 0x4ed9
# Never DISABLE_AND_RESET (0): it clears what running waves took at launch,
# and they count nothing after.  Counts are taken as deltas anyway.
PERFMON_START, PERFMON_STOP = 1, 2
PERFMON_SAMPLE = 1 << 10        # CP_PERFMON_CNTL.PERFMON_SAMPLE_ENABLE
# GRBM_COUNT: the GPU clock's cycles, what the others are shares of.
REG_GRBM_SELECT, REG_GRBM_COUNTER, GRBM_COUNT = 0x3840, 0x3040, 0
# Each block: its counters' SELECT and LO registers, which instances to sum
# ("cu": every present CU of every SA, "sa": @n per SA, "se": one per SE,
# "tcc": one per L2 channel) and its events, gc 10.3 and gc 11, from
# GPUPerfAPI and rocprofiler.  A wave's requests count only if it launched
# with SQ CS_EN set (and on gc 11 its queue has PERFCOUNT_ENABLE).
# GCEA's IO requests are those to system memory; the MALL (Infinity Cache)
# sits in the data fabric, out of GC's reach.
BLOCKS = {
    # TCP_LATENCY: cycles summed over the vector memory instructions the
    # L0 takes from the TA (TA_REQ), each from entering to leaving - the
    # whole path, misses down to memory included.  gc 11's numbers are
    # soc21_enum.h's less one past REQ, as GPUPerfAPI has them; gc 10.3's
    # TCP_LATENCY is the event before TCP_TA_REQ_STALL there too (36), a
    # guess.
    "l0": dict(select=[0x3b40, 0x3b42, 0x3b44, 0x3b45],
               counter=[0x3340, 0x3342, 0x3344, 0x3346], inst="cu",
               names=["req", "miss", "latency", "ta_req"],
               events={10: [9, 18, 35, 2], 11: [9, 17, 38, 2]}),
    # GL2_REQ_READ_LATENCY: cycles summed over the reads the L1 sends the
    # L2 (GL2_REQ_READ), each until its data is back: the L2 and below.
    "l1": dict(select=[0x3ba0, 0x3ba2, 0x3ba3, 0x3ba4],
               counter=[0x33a0, 0x33a2, 0x33a4, 0x33a6],
               inst="sa", n=4, names=["req", "miss", "l2_latency", "l2_rd"],
               events={10: [14, 18, 8, 4], 11: [14, 18, 8, 4]}),
    "l2": dict(select=[0x3b80, 0x3b82, 0x3b84, 0x3b85],
               counter=[0x3380, 0x3382, 0x3384, 0x3386], inst="tcc",
               names=["hit", "miss", "mem_rd", "mem_wr"],
               # gc 12: GPUPerfAPI's and rocprofiler's numbers (HIT, MISS,
               # EA_RDREQ, EA_WRREQ); soc24_enum.h's differ.
               events={10: [42, 43, 96, 83], 11: [42, 43, 96, 83],
                       12: [41, 42, 140, 108]}),
    "ea": dict(select=[0x3a00], counter=[0x3260], inst="tcc",
               names=["io"], events={10: [57], 11: [57]}),
    # gc 10.3's SQ_PERFCOUNTERn, gc 11's SQG_PERFCOUNTERn, both per SE.
    "sq": dict(select=[0x39c0 + i for i in range(8)],
               counter=[0x31c0 + 2 * i for i in range(8)], inst="se",
               names=["waves", "wave_cycles", "busy_cycles", "wait_any",
                      "wait_inst_any", "insts_valu", "insts_salu",
                      "vmem_cycles"],
               events={10: [4, 26, 3, 37, 28, 64, 60, 120],
                       11: [4, 24, 3, 35, 26, 62, 58, 106],
                       12: [4, 0x18, 3, 0x1b, 0x1a, 0x32, 0x2e, 0x66]},
               gc11=dict(select=[0x39d0 + i for i in range(8)],
                         counter=[0x31e4 + 2 * i for i in range(8)]),
               # gc 12's SQG has none of the wait or instruction events: the
               # WGPs' SQs, an even SELECT to each 32-bit LO.
               gc12=dict(select=[0x39c0 + 2 * i for i in range(8)],
                         counter=[0x31c0 + 2 * i for i in range(8)],
                         inst="wgp", wrap32=True)),
}
# SQ CS_EN, which a wave takes when it launches: set, and left set on exit,
# so that waves launched once knod-top has run count.  On gc 11 both the
# SQG's and the WGPs' SQs', and their CTRL2 VMID_EN for every VMID.
# On gc 12 CTRL2's FORCE_EN too, as aqlprofile sets it.
SQ_CTRL = {10: [0x39e0], 11: [0x39d8, 0x39e0], 12: [0x39e0]}
SQ_CTRL_CS_EN = 1 << 6
SQ_CTRL2 = {10: [], 11: [0x39da, 0x39e2], 12: [0x39e2]}
SQ_CTRL2_VAL = {11: 0xffff << 1, 12: 1 | 0xffff << 1}

def rd(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def popcount(v):
    return bin(v).count("1")


class Device:
    """The card: its sysfs and debugfs, KFD topology and GC register base."""

    def __init__(self, card=None):
        cards = sorted(glob.glob("/sys/class/drm/card[0-9]*/device/vendor"))
        cards = [c for c in cards if rd(c) == AMD and "-" not in c]
        if card is not None:
            cards = [c for c in cards if f"/card{card}/" in c]
        if not cards:
            sys.exit("knod-top: no AMD GPU found")
        self.sys = os.path.dirname(cards[0])
        self.card = cards[0].split("/")[4]
        self.bdf = os.path.basename(os.path.realpath(self.sys))
        self.debugfs = self._debugfs()
        self.topo = self._kfd_topology()
        self.gc_bases = self._gc_bases()
        self.gc_base = self.gc_bases[0] if self.gc_bases else None

        t = self.topo
        self.gfx = int(t.get("gfx_target_version", 0))
        self.num_sa = int(t.get("array_count", 0))
        self.sa_per_se = max(1, int(t.get("simd_arrays_per_engine", 1)))
        self.num_se = max(1, self.num_sa // self.sa_per_se)
        self.cu_per_sa = int(t.get("cu_per_simd_array", 0))
        self.simd_per_cu = int(t.get("simd_per_cu", 2))
        self.max_waves = int(t.get("max_waves_per_simd", 16))
        self.wgp_per_sa = max(1, self.cu_per_sa // 2)
        self.simd_per_wgp = 2 * self.simd_per_cu
        self.cu_count = int(t.get("simd_count", 0)) // max(1, self.simd_per_cu)
        if self.gfx < 100000:
            sys.exit(f"knod-top: gfx{self.gfx} - only gfx10 and later")
        self.num_tcc = 0
        self.cu_active, self.cu_mask = self._cu_masks()

    def _cu_masks(self):
        """Each SA's active CUs, from AMDGPU_INFO_DEV_INFO: None for all.

        cu_bitmap is 4x4; gfx11 puts SE 4..7 in its last two columns.
        """
        nodes = glob.glob(self.sys + "/drm/renderD*")
        if not nodes:
            return None, None
        out = ctypes.create_string_buffer(DEV_INFO_SIZE)
        req = struct.pack("<QII16x", ctypes.addressof(out), DEV_INFO_SIZE,
                          AMDGPU_INFO_DEV_INFO)
        try:
            fd = os.open("/dev/dri/" + os.path.basename(nodes[0]), os.O_RDWR)
            try:
                fcntl.ioctl(fd, DRM_IOCTL_AMDGPU_INFO, req)
            finally:
                os.close(fd)
        except OSError:
            return None, None
        raw = out.raw
        bm = struct.unpack_from("<16I", raw, DEV_INFO_CU_BITMAP)
        masks = {}
        for se in range(self.num_se):
            for sa in range(self.sa_per_se):
                row, col = se % 4, sa + (se // 4) * 2
                masks[se, sa] = bm[row * 4 + col] if col < 4 else 0
        self.num_tcc = struct.unpack_from("<I", raw, DEV_INFO_NUM_TCC)[0]
        return struct.unpack_from("<I", raw, DEV_INFO_CU_ACTIVE)[0], masks

    def present(self, se, sa, wgp):
        """Whether WGP @wgp of SE @se, SA @sa is there, not harvested."""
        if self.cu_mask is None:
            return True
        return (self.cu_mask.get((se, sa), 0) >> (2 * wgp)) & 3 != 0

    def se_present(self, se):
        return any(self.present(se, sa, w) for sa in range(self.sa_per_se)
                   for w in range(self.wgp_per_sa))

    def _debugfs(self):
        for d in glob.glob("/sys/kernel/debug/dri/*/"):
            name = rd(d + "name", "")
            if self.bdf in name:
                return d
        return None

    def _kfd_topology(self):
        b, rest = self.bdf.split(":")[1:]
        dev, fn = rest.split(".")
        loc = (int(b, 16) << 8) | (int(dev, 16) << 3) | int(fn, 16)
        for p in glob.glob("/sys/class/kfd/kfd/topology/nodes/*/properties"):
            props = {}
            for line in (rd(p, "") or "").splitlines():
                k, _, v = line.partition(" ")
                props[k] = v
            if props.get("location_id") == str(loc) and \
               int(props.get("simd_count", 0)):
                return props
        return {}

    def _gc_bases(self):
        v = rd(self.sys + "/ip_discovery/die/0/GC/0/base_addr")
        return [int(x, 16) for x in v.splitlines()] if v else []


class Smu:
    """gpu_metrics and the plain sysfs files."""

    def __init__(self, dev):
        self.dev = dev
        hw = glob.glob(dev.sys + "/hwmon/hwmon*")
        self.hwmon = hw[0] if hw else None

    def metrics(self):
        m = {}
        try:
            with open(self.dev.sys + "/gpu_metrics", "rb") as f:
                b = f.read()
        except OSError:
            b = b""
        if len(b) >= 4:
            size, frev, crev = struct.unpack_from("<HBB", b, 0)
            m["metrics"] = f"v{frev}.{crev}"
            if frev == 1 and crev == 0 and len(b) >= 76:
                o = 16
                temps = struct.unpack_from("<6H", b, o)
                act = struct.unpack_from("<3H", b, o + 12)
                power = struct.unpack_from("<H", b, o + 18)[0]
                cur = struct.unpack_from("<7H", b, 62)
            elif frev == 1 and len(b) >= 72:
                temps = struct.unpack_from("<6H", b, 4)
                act = struct.unpack_from("<3H", b, 16)
                power = struct.unpack_from("<H", b, 22)[0]
                cur = struct.unpack_from("<7H", b, 54)
            else:
                temps = act = cur = None
                power = 0xffff
            if act:
                ok = lambda v: None if v == 0xffff else v
                m["gfx_act"], m["umc_act"], m["mm_act"] = map(ok, act)
                m["power_w"] = ok(power)
                t = [ok(v) for v in temps]
                t = [v / 100 if v is not None and v > 1000 else v for v in t]
                m["t_edge"], m["t_hot"], m["t_mem"] = t[0], t[1], t[2]
                m["gfxclk"], m["socclk"], m["uclk"] = map(ok, cur[:3])
        m["gpu_busy"] = rd(self.dev.sys + "/gpu_busy_percent")
        m["mem_busy"] = rd(self.dev.sys + "/mem_busy_percent")
        used = rd(self.dev.sys + "/mem_info_vram_used")
        total = rd(self.dev.sys + "/mem_info_vram_total")
        if used and total:
            m["vram"] = (int(used) >> 20, int(total) >> 20)
        if self.hwmon and m.get("power_w") is None:
            p = rd(self.hwmon + "/power1_average") or \
                rd(self.hwmon + "/power1_input")
            if p:
                m["power_w"] = int(p) // 1000000
        return m


class KnodGda:
    """knod's GDA queues, where knod is loaded: each queue's packets and
    rounds over a window from debugfs knod/gda.  A round near the
    workgroup's lanes means the shader always had a full batch waiting."""

    def __init__(self, dev):
        self.path = dev.debugfs + "knod/gda" if dev.debugfs else None
        self.last = None

    def ok(self):
        return self.path is not None and os.path.exists(self.path)

    def _read(self):
        q = {}
        for line in (rd(self.path, "") or "").splitlines():
            f = line.split()
            if len(f) > 6 and f[0].startswith("q") and f[1] == "live":
                kv = dict(zip(f[1::2], f[2::2]))
                try:
                    q[int(f[0][1:])] = (int(kv["rounds"]), int(kv["packets"]))
                except (KeyError, ValueError):
                    pass
        return time.monotonic(), q

    def take(self):
        if not self.ok():
            return None
        now = self._read()
        last, self.last = self.last, now
        if not last:
            return None
        dt = max(1e-6, now[0] - last[0])
        rows = []
        for q, (r, p) in sorted(now[1].items()):
            r0, p0 = last[1].get(q, (r, p))
            dr, dp = r - r0, p - p0
            rows.append({"q": q, "mpps": dp / dt / 1e6,
                         "krounds": dr / dt / 1e3,
                         "per_round": dp / dr if dr else 0.0})
        tp = sum(x["mpps"] for x in rows)
        tr = sum(x["krounds"] for x in rows)
        return {"mpps": tp, "krounds": tr,
                "per_round": 1e3 * tp / tr if tr else 0.0, "queues": rows}


class Perf:
    """The GPU's own performance counters, through debugfs amdgpu_regs:
    each block of BLOCKS summed over its instances, with GRBM_COUNT for the
    clock.  It takes the counters, which rocprof would want too, and gives
    the clocks it changed back on close()."""

    def __init__(self, dev):
        self.dev, self.err, self.fd, self.last = dev, None, None, None
        self.saved, self.check = {}, {}
        self.gen = 12 if dev.gfx >= 120000 else \
            11 if dev.gfx >= 110000 else 10
        self.blocks = {}
        self.lock = threading.Lock()
        for name, b in BLOCKS.items():
            if self.gen not in b["events"]:
                continue
            b = dict(b, **b.get(f"gc{self.gen}", {}))
            b["events"] = b["events"][self.gen]
            b["where"] = self._instances(b)
            if b["where"]:
                self.blocks[name] = b
        if dev.debugfs is None or len(dev.gc_bases) < 2:
            self.err = "no debugfs or GC base"
            return
        self.base = dev.gc_bases[1]
        try:
            self.fd = os.open(dev.debugfs + "amdgpu_regs", os.O_RDWR)
            if self.gen == 10:
                self._keep(REG_RLC_PERFMON_CLK_CNTL, 1)
            else:
                self._keep(REG_RLC_CGTT_MGCG_OVERRIDE,
                           self._plain(REG_RLC_CGTT_MGCG_OVERRIDE) |
                           MGCG_OVERRIDE_PERFMON_CLOCK)
                if self.gen == 11:
                    self._keep(REG_RLC_RLCS_PERFMON_CLK_CNTL_UCODE, 1)
            self._write(REG_CP_PERFMON_CNTL, PERFMON_STOP)
            self._write(REG_GRBM_SELECT, GRBM_COUNT)
            for reg in SQ_CTRL[self.gen]:
                self._write(reg, SQ_CTRL_CS_EN)
            for reg in SQ_CTRL2[self.gen]:
                self._write(reg, SQ_CTRL2_VAL[self.gen])
            for b in self.blocks.values():
                for reg, ev in zip(b["select"], b["events"]):
                    self._write(reg, ev)
            self._write(REG_CP_PERFMON_CNTL, PERFMON_START)
            self.check = {"cntl": self._plain(REG_CP_PERFMON_CNTL),
                          "clock": {hex(r): f"{self._plain(r):#x}"
                                    for r in self.saved}}
            for name, b in self.blocks.items():
                self.check[name + "_select"] = [
                    self._read(r, *b["where"][0]) & 0x3ff for r in b["select"]]
            self.acc = {}
            for name, b in self.blocks.items():
                if b.get("wrap32"):
                    self.acc[name] = [[0, 0] for _ in b["counter"]
                                      for _ in b["where"]]
            if self.acc:
                self._poll()
                threading.Thread(target=self._poller, daemon=True).start()
        except OSError as e:
            self.err, self.fd = f"counters: {e}", None

    def _poll(self):
        """The 32-bit counters into 64-bit totals: [last read, total]."""
        self._write(REG_CP_PERFMON_CNTL, PERFMON_START | PERFMON_SAMPLE)
        for name, acc in self.acc.items():
            b = self.blocks[name]
            i = 0
            for reg in b["counter"]:
                for w in b["where"]:
                    v = self._read(reg, *w)
                    acc[i][1] += (v - acc[i][0]) & 0xffffffff
                    acc[i][0] = v
                    i += 1

    def _poller(self):
        # A WGP's wave cycles pass 2^32 in under a second.
        while self.fd is not None:
            time.sleep(0.1)
            try:
                with self.lock:
                    if self.fd is not None:
                        self._poll()
            except OSError:
                return

    def _instances(self, b):
        """(se, sa, instance) of each instance to read; None broadcasts."""
        d = self.dev
        if b["inst"] == "tcc":
            return [(None, None, i) for i in range(d.num_tcc)]
        if b["inst"] == "se":
            return [(se, None, None) for se in range(d.num_se)
                    if d.se_present(se)]
        if b["inst"] == "wgp":
            return [(se, sa, w << 2) for se in range(d.num_se)
                    for sa in range(d.sa_per_se) for w in range(d.wgp_per_sa)
                    if d.present(se, sa, w)]
        out = []
        for se in range(d.num_se):
            for sa in range(d.sa_per_se):
                if b["inst"] == "sa":
                    if any(d.present(se, sa, w) for w in range(d.wgp_per_sa)):
                        out += [(se, sa, i) for i in range(b["n"])]
                    continue
                for w in range(d.wgp_per_sa):
                    if d.present(se, sa, w):
                        out += [(se, sa, 2 * w), (se, sa, 2 * w + 1)]
        return out

    def _pos(self, reg, se=None, sa=None, inst=None):
        # 0x3ff in a bank field broadcasts: every SE, SA or instance.
        pos = (self.base + reg) * 4 | 1 << 62
        pos |= (0x3ff if se is None else se) << 24
        pos |= (0x3ff if sa is None else sa) << 34
        return pos | (0x3ff if inst is None else inst) << 44

    def _write(self, reg, v):
        os.pwrite(self.fd, struct.pack("<I", v), self._pos(reg))

    def _read(self, reg, se=None, sa=None, inst=None):
        return struct.unpack(
            "<I", os.pread(self.fd, 4, self._pos(reg, se, sa, inst)))[0]

    def _read64(self, reg, *where):
        return self._read(reg, *where) | \
            (self._read(reg + 1, *where) & 0xffff) << 32

    def _plain(self, reg):
        return struct.unpack("<I", os.pread(self.fd, 4,
                                            (self.base + reg) * 4))[0]

    def _keep(self, reg, v):
        self.saved[reg] = self._plain(reg)
        self._write(reg, v)

    def _counts(self):
        with self.lock:
            if self.acc:
                self._poll()
            # The counts reach LO/HI only when sampled.
            self._write(REG_CP_PERFMON_CNTL, PERFMON_START | PERFMON_SAMPLE)
            c = {"grbm": self._read64(REG_GRBM_COUNTER)}
            for name, b in self.blocks.items():
                if name in self.acc:
                    n = len(b["where"])
                    a = self.acc[name]
                    c[name] = [sum(a[k * n + j][1] for j in range(n))
                               for k in range(len(b["counter"]))]
                    continue
                c[name] = [sum(self._read64(reg, *w) for w in b["where"])
                           for reg in b["counter"]]
        return time.monotonic(), c

    def take(self):
        """Each block's counts a second, and what follows from them, for
        the window since the last call."""
        if self.fd is None:
            return {}
        try:
            now = self._counts()
        except OSError as e:
            self.err, self.fd = f"counters: {e}", None
            return {}
        last, self.last = self.last, now
        if not last:
            return {}
        dt = max(1e-6, now[0] - last[0])
        W = 1 << 48
        cycles = (now[1]["grbm"] - last[1]["grbm"]) % W
        raw, rate = {}, {}
        for name, b in self.blocks.items():
            raw[name] = [(n - o) % W for o, n in zip(last[1][name],
                                                     now[1][name])]
            rate[name] = {k: v / dt for k, v in zip(b["names"], raw[name])}
        out = {"raw": raw}

        def hit(req, miss):
            return 100 * (req - miss) / req if req > 0 else 0.0

        if "l0" in rate:
            r = rate["l0"]
            out["l0"] = {"req": r["req"], "hit_pct": hit(r["req"], r["miss"]),
                         "latency_cycles": r["latency"] / r["ta_req"]
                         if r["ta_req"] else 0.0}
        if "l1" in rate:
            r = rate["l1"]
            out["l1"] = {"req": r["req"], "hit_pct": hit(r["req"], r["miss"]),
                         "l2_latency_cycles": r["l2_latency"] / r["l2_rd"]
                         if r["l2_rd"] else 0.0}
        if "l2" in rate:
            r = rate["l2"]
            req = r["hit"] + r["miss"]
            out["l2"] = {"req": req, "hit_pct": hit(req, r["miss"]),
                         "mem_rd": r["mem_rd"], "mem_wr": r["mem_wr"],
                         "channels": self.dev.num_tcc}
        if "ea" in rate:
            out["ea"] = {"io": rate["ea"]["io"]}
        if "sq" in rate:
            s, n = rate["sq"], len(self.blocks["sq"]["where"])
            wc = raw["sq"][1]
            out["sq"] = {
                "waves_launched": s["waves"],
                "resident": wc / cycles if cycles else 0.0,
                "wait_pct": 100 * raw["sq"][3] / wc if wc else 0.0,
                "wait_issue_pct": 100 * raw["sq"][4] / wc if wc else 0.0,
                "busy_pct": 100 * raw["sq"][2] / (cycles * n)
                if cycles else 0.0,
                "valu": s["insts_valu"], "salu": s["insts_salu"],
                "vmem_cycles": s["vmem_cycles"]}
        if any(not any(v) for v in raw.values()):
            out["check"] = dict(self.check, cycles=cycles)
        return out

    def close(self):
        if self.fd is None:
            return
        with self.lock:
            self._close()

    def _close(self):
        try:
            self._write(REG_CP_PERFMON_CNTL, PERFMON_STOP)
            for reg, v in self.saved.items():
                self._write(reg, v)
        except OSError:
            pass
        os.close(self.fd)
        self.fd = None


class Grbm(threading.Thread):
    """GRBM busy bits sampled as fast as the reads go, in the background."""

    def __init__(self, dev):
        super().__init__(daemon=True)
        self.ok = dev.debugfs is not None and dev.gc_base is not None
        self.err = None
        self.lock = threading.Lock()
        self.num_se = min(dev.num_se, len(REG_GRBM_SE))
        self._reset()
        if not self.ok:
            self.err = "no debugfs or GC base"
            return
        try:
            self.fd = os.open(dev.debugfs + "amdgpu_regs", os.O_RDONLY)
        except OSError as e:
            self.ok, self.err = False, str(e)
            return
        base = dev.gc_base
        self.regs = [(base + REG_GRBM_STATUS) * 4,
                     (base + REG_GRBM_STATUS2) * 4] + \
                    [(base + r) * 4 for r in REG_GRBM_SE[:self.num_se]]

    def _reset(self):
        self.n = 0
        self.top = {k: 0 for k in list(GRBM_STATUS_BITS.values()) +
                    list(GRBM_STATUS2_BITS.values())}
        self.se = [{k: 0 for k in GRBM_SE_BITS.values()}
                   for _ in range(self.num_se)]

    def run(self):
        while self.ok:
            try:
                v = [struct.unpack("<I", os.pread(self.fd, 4, r))[0]
                     for r in self.regs]
            except OSError as e:
                self.ok, self.err = False, str(e)
                return
            with self.lock:
                self.n += 1
                for bit, name in GRBM_STATUS_BITS.items():
                    self.top[name] += (v[0] >> bit) & 1
                for bit, name in GRBM_STATUS2_BITS.items():
                    self.top[name] += (v[1] >> bit) & 1
                for i in range(self.num_se):
                    for bit, name in GRBM_SE_BITS.items():
                        self.se[i][name] += (v[2 + i] >> bit) & 1
            time.sleep(0.0002)

    def take(self):
        with self.lock:
            n = max(1, self.n)
            out = {"samples": self.n,
                   "top": {k: 100.0 * v / n for k, v in self.top.items()},
                   "se": [{k: 100.0 * v / n for k, v in s.items()}
                          for s in self.se]}
            self._reset()
        return out


class Waves:
    """Every wave slot, read through amdgpu_wave, folded into per-SIMD stats.

    gfx10 and later take the SIMD in the instance: wgp << 2 | simd.  Where a
    wave says it is (HW_ID1) is what places it, not the loop's indices.
    """

    def __init__(self, dev, max_waves=None):
        self.dev = dev
        self.err = None
        self.gfx11 = dev.gfx >= 110000
        # gfx12: amdgpu_wave reads registers that cut a running wave off
        # from memory; read only these, by SQ_IND through amdgpu_regs.
        self.sqind = dev.gfx >= 120000
        self.slots = min(dev.max_waves, max_waves or dev.max_waves)
        self.fd = None
        self.reset()
        if dev.debugfs is None or (self.sqind and not dev.gc_bases):
            self.err = "no debugfs for the card"
            return
        try:
            if self.sqind:
                self.base = dev.gc_bases[0]
                self.fd = os.open(dev.debugfs + "amdgpu_regs", os.O_RDWR)
            else:
                self.fd = os.open(dev.debugfs + "amdgpu_wave", os.O_RDONLY)
        except OSError as e:
            self.err = str(e)

    def _sqind(self, se, sa, inst, w, reg):
        bank = 1 << 62 | se << 24 | sa << 34 | inst << 44
        os.pwrite(self.fd, struct.pack("<I", w | reg << 16),
                  (self.base + SQ_IND_INDEX) * 4 | bank)
        return struct.unpack("<I", os.pread(
            self.fd, 4, (self.base + SQ_IND_DATA) * 4 | bank))[0]

    def _read(self, pos):
        """A slot as amdgpu_wave gives it, gfx11's layout (type 3).  On
        gfx12 made up of the registers read one by one, its IB_STS and
        wave64 put where gfx11 has them."""
        if not self.sqind:
            return os.pread(self.fd, 64, pos)
        se, sa = pos >> 7 & 0xff, pos >> 15 & 0xff
        inst, w = pos >> 23 & 0xff, pos >> 31 & 0x3f
        status = self._sqind(se, sa, inst, w, SQ12_STATUS)
        if not status >> 16 & 1:
            return struct.pack("<16I", *([3, 0] + [0] * 14))
        f = [self._sqind(se, sa, inst, w, r) for r in SQ12_REGS]
        pclo, pchi, elo, ehi, hw1, hw2, gpr, ib = f
        # LOAD_CNT, DS_CNT, STORE_CNT as gfx11's VM_CNT, LGKM_CNT, VS_CNT.
        ib11 = (ib >> 9 & 0x3f) << 10 | (ib >> 3 & 0x3f) << 4 | \
            (ib >> 24 & 0x3f) << 26
        ib2 = (status >> 29 & 1) << 11
        # No barrier bit (12) on gfx12.
        return struct.pack("<16I", 3, status & ~(1 << 12), pclo, pchi,
                           elo, ehi, hw1, hw2, gpr, 0, 0, ib11, ib2, 0, 0, 0)

    def reset(self):
        d = self.dev
        self.scans = 0
        self.scan_s = 0.0
        self.torn = 0
        n = d.num_se * d.sa_per_se * d.wgp_per_sa * d.simd_per_wgp
        self.waves = [0] * n
        self.lanes = [0] * n
        self.width = [0] * n
        self.infl = [0] * n
        self.stall = [0] * n
        self.held = [0] * n
        self.barrier = [0] * n
        self.lane_hist = [0] * 64
        self.lane_waves = [0, 0]
        self.owners = {}
        self.vgprs = 0

    def idx(self, se, sa, wgp, simd):
        d = self.dev
        return ((se * d.sa_per_se + sa) * d.wgp_per_sa + wgp) * \
            d.simd_per_wgp + simd

    def _halt(self, on):
        bank = 1 << 62 | 0x3ff << 24 | 0x3ff << 34 | 0x3ff << 44
        os.pwrite(self.fd, struct.pack(
            "<I", SQ_CMD_SETHALT | SQ_CMD_BROADCAST | on << SQ_CMD_DATA),
            (self.base + SQ_CMD) * 4 | bank)

    def scan(self):
        if self.fd is None:
            return
        if not self.sqind:
            return self._scan()
        try:
            self._halt(1)
            self._scan()
        finally:
            if self.fd is not None:
                self._halt(0)

    def _scan(self):
        d = self.dev
        t0 = time.monotonic()
        seen = set()
        for se in range(d.num_se):
            for sa in range(d.sa_per_se):
                for wgp in range(d.wgp_per_sa):
                    if not d.present(se, sa, wgp):
                        continue
                    for simd in range(d.simd_per_wgp):
                        inst = (wgp << 2) | simd
                        for w in range(self.slots):
                            pos = (se << 7) | (sa << 15) | (inst << 23) | \
                                  (w << 31)
                            try:
                                pair = self._settle(pos)
                                if pair:
                                    live = self._one(pair[0], seen)
                                    # Halted, a wave's PC does not move.
                                    if live and not self.sqind:
                                        self._again(live, pair[1])
                            except OSError as e:
                                self.err = str(e)
                                self.fd = None
                                return
        self.scans += 1
        self.scan_s += time.monotonic() - t0

    def _ids(self, b):
        """What stays the same while a wave lives - HW_ID1, HW_ID2, its
        GPR allocation, wave64 - or None for no wave."""
        if len(b) < 56:
            return None
        f = struct.unpack_from("<14I", b, 0)
        if not (f[1] >> 16) & 1:
            return None
        if self.gfx11:
            return f[6], f[7], f[8], (f[12] >> 11) & 1
        return f[6], f[7], f[9], (f[13] >> 11) & 1

    def _settle(self, pos):
        """A slot read twice in a row, the two agreeing on the wave: a
        running wave read without halting it can come back torn, another
        wave's fields mixed in.  None for no wave, or one that never
        settled."""
        b = self._read(pos)
        ids = self._ids(b)
        if ids is None:
            return None
        for _ in range(3):
            b2 = self._read(pos)
            ids2 = self._ids(b2)
            if ids2 is None:
                return None
            if ids2 == ids:
                return b, b2
            b, ids = b2, ids2
        self.torn += 1
        return None

    def _again(self, live, b):
        """The same wave read again at once: a PC that has not moved is a
        wave stalled, on memory if it has some outstanding, else held - in
        s_sleep, a barrier or one long instruction."""
        i, pc, busy = live
        if len(b) < 16:
            return
        f = struct.unpack_from("<4I", b, 0)
        if not (f[1] >> 16) & 1 or (f[2] | f[3] << 32) != pc:
            return
        if busy:
            self.stall[i] += 1
        else:
            self.held[i] += 1

    def _one(self, b, seen):
        """A wave slot's read: folded in if a wave is there.  Returns where
        it went, its PC and whether it has memory outstanding."""
        if len(b) < 52:
            return
        f = struct.unpack_from("<16I", b, 0)
        status = f[1]
        if not (status >> 16) & 1:
            return
        exec_lo, exec_hi, hw1, hw2 = f[4], f[5], f[6], f[7]
        if self.gfx11:
            gpr, ib, ib2 = f[8], f[11], f[12]
            vm = (ib >> 10) & 0x3f
            lgkm = (ib >> 4) & 0x3f
            vgpr = (gpr >> 12) & 0xff
            se = (hw1 >> 18) & 7
        else:
            gpr, ib, ib2 = f[9], f[12], f[13]
            vm = (ib & 0xf) | (((ib >> 22) & 3) << 4)
            lgkm = (ib >> 8) & 0xf
            vgpr = (gpr >> 8) & 0xff
            se = (hw1 >> 18) & 3
        wave_id = hw1 & 0x1f
        simd = (hw1 >> 8) & 3
        wgp = (hw1 >> 10) & 0xf
        sa = (hw1 >> 16) & 1
        key = (se, sa, wgp, simd, wave_id)
        if key in seen:
            return
        seen.add(key)
        d = self.dev
        if se >= d.num_se or sa >= d.sa_per_se or wgp >= d.wgp_per_sa or \
           not d.present(se, sa, wgp):
            return
        i = self.idx(se, sa, wgp, simd)
        wave64 = (ib2 >> 11) & 1
        width = 64 if wave64 else 32
        ex = exec_lo | (exec_hi << 32) if wave64 else exec_lo
        self.waves[i] += 1
        self.lanes[i] += popcount(ex)
        self.width[i] += width
        busy = bool(vm or lgkm or (ib >> 26) & 0x3f)
        self.infl[i] += busy
        self.barrier[i] += (status >> 12) & 1
        self.lane_waves[wave64] += 1
        for lane in range(width):
            if (ex >> lane) & 1:
                self.lane_hist[lane] += 1
        owner = ((hw2 >> 24) & 0xf, (hw2 >> 8) & 3, (hw2 >> 4) & 3, hw2 & 0xf)
        self.owners[owner] = self.owners.get(owner, 0) + 1
        self.vgprs += vgpr
        return i, f[2] | f[3] << 32, busy

    def take(self):
        d = self.dev
        s = max(1, self.scans)
        n = len(self.waves)
        out = {"scans": self.scans,
               "scan_ms": 1000.0 * self.scan_s / s,
               "torn": self.torn / s,
               "occ": [self.waves[i] / s / self.slots for i in range(n)],
               "lanes": [self.lanes[i] / self.width[i] if self.width[i]
                         else 0.0 for i in range(n)],
               "infl": [self.infl[i] / self.waves[i] if self.waves[i]
                        else 0.0 for i in range(n)],
               "stall": [self.stall[i] / self.waves[i] if self.waves[i]
                         else 0.0 for i in range(n)],
               "held": [self.held[i] / self.waves[i] if self.waves[i]
                        else 0.0 for i in range(n)],
               "barrier": [self.barrier[i] / self.waves[i] if self.waves[i]
                           else 0.0 for i in range(n)],
               "avg_waves": [self.waves[i] / s for i in range(n)]}
        tw = sum(self.waves)
        out["waves"] = tw / s
        out["lane_hist"] = [v / tw if tw else 0.0 for v in self.lane_hist]
        out["wave64_share"] = self.lane_waves[1] / tw if tw else 0.0
        out["owners"] = sorted(((k, v / s) for k, v in self.owners.items()),
                               key=lambda kv: -kv[1])
        out["vgprs"] = self.vgprs / tw if tw else 0.0
        simd_busy = [w > 0 for w in out["avg_waves"]]
        out["simds_used"] = sum(simd_busy)
        per_wgp = d.simd_per_wgp
        present = [d.present(se, sa, w) for se in range(d.num_se)
                   for sa in range(d.sa_per_se) for w in range(d.wgp_per_sa)]
        out["wgps"] = sum(present)
        out["simds"] = out["wgps"] * per_wgp
        out["wgps_used"] = sum(any(simd_busy[j:j + per_wgp])
                               for j in range(0, n, per_wgp))
        self.reset()
        return out


def summarise(dev, w, g, m):
    """One window's numbers, per SE and in all."""
    d = dev
    per = d.sa_per_se * d.wgp_per_sa * d.simd_per_wgp
    se = []
    for s in range(d.num_se):
        sl = slice(s * per, (s + 1) * per)
        occ = w["occ"][sl] if w else []
        avg = w["avg_waves"][sl] if w else []
        tot = sum(avg) or 1
        nsimd = d.simd_per_wgp * sum(d.present(s, sa, x)
                                     for sa in range(d.sa_per_se)
                                     for x in range(d.wgp_per_sa))
        row = {"present": nsimd > 0,
               "occ": 100 * sum(occ) / max(1, nsimd),
               "lanes": 100 * sum(a * l for a, l in
                                  zip(avg, w["lanes"][sl])) / tot if w else 0,
               "infl": 100 * sum(a * x for a, x in
                                 zip(avg, w["infl"][sl])) / tot if w else 0,
               "stall": 100 * sum(a * x for a, x in
                                  zip(avg, w["stall"][sl])) / tot if w else 0,
               "held": 100 * sum(a * x for a, x in
                                 zip(avg, w["held"][sl])) / tot if w else 0,
               "barrier": 100 * sum(a * x for a, x in
                                    zip(avg, w["barrier"][sl])) / tot
               if w else 0,
               "simds_used": sum(1 for a in avg if a > 0)}
        if g and s < len(g["se"]):
            row.update(g["se"][s])
        se.append(row)
    return {"device": dev.card, "bdf": dev.bdf, "gfx": dev.gfx,
            "smu": m, "grbm": g and {"samples": g["samples"],
                                     "top": g["top"]},
            "se": se,
            "waves": w and {k: w[k] for k in
                            ("scans", "scan_ms", "torn", "waves", "simds_used",
                             "simds", "wgps_used", "wgps", "wave64_share",
                             "vgprs", "lane_hist")},
            "owners": w and [{"vmid": k[0], "me": k[1], "pipe": k[2],
                              "queue": k[3], "waves": v}
                             for k, v in w["owners"][:16]]}


class Sampler:
    """Wave scans in a thread of their own, as many as fit in a window."""

    def __init__(self, dev, args):
        self.dev = dev
        self.smu = Smu(dev)
        self.knod = KnodGda(dev)
        if self.knod.ok():
            self.knod.take()
        self.perf = Perf(dev)
        if self.perf:
            self.perf.take()
        self.grbm = Grbm(dev) if not args.no_grbm else None
        self.waves = Waves(dev, args.max_waves) if not args.no_waves else None
        self.lock = threading.Lock()
        self.stop = False
        if self.grbm and self.grbm.ok:
            self.grbm.start()
        if self.waves and self.waves.fd is not None:
            threading.Thread(target=self._scan, daemon=True).start()

    def _scan(self):
        # A lock taken straight back once let go starves take(): Python's
        # is not fair, and the screen never drew.  A breath between scans.
        while not self.stop and self.waves.fd is not None:
            with self.lock:
                self.waves.scan()
            # gfx12's scan halts every wave while it reads: once a second.
            time.sleep(1.0 if self.waves.sqind else 0.001)

    def take(self):
        w = None
        if self.waves and (self.waves.fd is not None or self.waves.scans):
            with self.lock:
                w = self.waves.take()
        g = self.grbm.take() if self.grbm and self.grbm.ok else None
        m = self.smu.metrics()
        k = self.knod.take()
        if k:
            m["knod"] = k
        if self.perf:
            m.update(self.perf.take())
        return w, g, m

    def close(self):
        self.stop = True
        if self.perf:
            self.perf.close()


def fmt(v, unit="", none="-"):
    return none if v is None else f"{v}{unit}"


class Paint:
    """How shares are drawn: c cycles the ways, a stretches the scale to
    what is on screen."""

    def __init__(self):
        self.glyphs = ASCII
        self.bar = [0] * len(ASCII)
        self.ramp = {}
        self.modes = ["bars"]
        self.mode = "bars"
        self.auto = False
        # Section labels, item names, their values, table headings.
        self.label = curses.A_BOLD
        self.key = 0
        self.value = curses.A_BOLD
        self.head = curses.A_UNDERLINE

    def setup(self, mono=False, style=None):
        locale.setlocale(locale.LC_ALL, "")
        if "utf" in (locale.getpreferredencoding(False) or "").lower():
            self.glyphs = BARS
        if mono or not curses.has_colors():
            return
        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        pair = 1
        for name, fg, extra in (("label", curses.COLOR_CYAN, curses.A_BOLD),
                                ("value", curses.COLOR_YELLOW, curses.A_BOLD),
                                ("head", curses.COLOR_CYAN, curses.A_UNDERLINE)):
            curses.init_pair(pair, fg, bg)
            setattr(self, name, curses.color_pair(pair) | extra)
            pair += 1
        self.key = curses.A_DIM if curses.COLORS >= 16 else 0
        for i in range(len(self.glyphs)):
            fg = BAR_COLORS_256[i] if curses.COLORS >= 256 else \
                getattr(curses, "COLOR_" + BAR_COLORS_8[i])
            curses.init_pair(pair, fg, bg)
            self.bar[i] = curses.color_pair(pair) | \
                (curses.A_BOLD if i >= len(self.glyphs) - 3 else 0)
            pair += 1
        if curses.COLORS >= 256:
            for name, ramp in RAMPS.items():
                if pair + len(ramp) > curses.COLOR_PAIRS:
                    break
                self.ramp[name] = []
                for c in ramp:
                    curses.init_pair(pair, 0, c)
                    self.ramp[name].append(curses.color_pair(pair))
                    pair += 1
            self.modes = list(self.ramp) + ["bars"]
        self.mode = style if style in self.modes else self.modes[0]

    def cycle(self):
        self.mode = self.modes[(self.modes.index(self.mode) + 1) %
                               len(self.modes)]

    def cell(self, x, lo=0.0, hi=1.0):
        if self.auto and hi > lo:
            x = (x - lo) / (hi - lo)
        x = min(1.0, max(0.0, x))
        ramp = self.ramp.get(self.mode)
        if ramp:
            return " " * CELL, ramp[int(x * (len(ramp) - 1) + 0.5)]
        n = int(x * (len(self.glyphs) - 1) + 0.5)
        return self.glyphs[n] * CELL, self.bar[n]

    def span(self, vals):
        """The scale's ends for these values: 0..1, or theirs with auto."""
        if not self.auto or not vals:
            return 0.0, 1.0
        return min(vals), max(vals)

    def legend(self, lo, hi):
        steps = 12
        return [(f"{100 * lo:.0f}% ", 0)] + \
            [self.cell(lo + (hi - lo) * i / (steps - 1), lo, hi)
             for i in range(steps)] + [(f" {100 * hi:.0f}%", 0)]


PAINT = Paint()


VIEWS = ["occ", "lanes", "stall", "held", "infl", "barrier"]
VIEW_NAMES = {"occ": "occupancy (waves / slots)",
              "lanes": "lanes on (EXEC) of resident waves",
              "stall": "waves stalled on memory (PC still, cnt > 0)",
              "held": "waves held (PC still, nothing outstanding)",
              "infl": "waves with memory in flight (vm/lgkm/vs cnt > 0)",
              "barrier": "waves in a barrier"}


def draw(scr, dev, samp, w, g, m, view, interval, paused):
    scr.erase()
    H, W = scr.getmaxyx()
    y = 0

    def put(text, attr=0):
        nonlocal y
        if y < H - 1:
            scr.addnstr(y, 0, text, W - 1, attr)
        y += 1

    def put_cells(parts):
        """A line of (text, attr) pieces."""
        nonlocal y
        x = 0
        if y < H - 1:
            for text, attr in parts:
                if x >= W - 1:
                    break
                scr.addnstr(y, x, text, W - 1 - x, attr)
                x += len(text)
        y += 1

    LBL = 14

    def section(label, items):
        """A label, then its items two spaces apart - (name, value) pairs,
        (name, value, the name's attribute), or a value alone - wrapped under
        one another past the screen's width."""
        nonlocal y
        pieces = []
        for it in items:
            it = it if isinstance(it, tuple) else ("", it)
            k, v = it[0], it[1]
            ka = it[2] if len(it) > 2 else PAINT.key
            pieces.append([(k + " ", ka)] if k else [])
            pieces[-1].append((v, PAINT.value))
        lines, cur, width = [], [], 0
        for pc in pieces:
            n = sum(len(s) for s, _ in pc)
            if cur and LBL + width + 2 + n >= W - 1:
                lines.append(cur)
                cur, width = [], 0
            if cur:
                cur.append(("  ", 0))
                width += 2
            cur += pc
            width += n
        lines.append(cur)
        for i, line in enumerate(lines):
            if y < H - 1:
                scr.addnstr(y, 0, (label if not i else "").ljust(LBL), W - 1,
                            PAINT.label)
                x = LBL
                for s, a in line:
                    if x >= W - 1:
                        break
                    scr.addnstr(y, x, s, W - 1 - x, a)
                    x += len(s)
            y += 1

    def num(v, f, unit="", none="-"):
        return none if v is None else f"{v:{f}}{unit}"

    put(f"knod-top  {dev.card}  {dev.bdf}  gfx{dev.gfx}   "
        f"[{interval:.1f}s{' paused' if paused else ''}]", curses.A_BOLD)
    section("topology", [("SE x SA x WGP x SIMD",
                          f"{dev.num_se} x {dev.sa_per_se} x "
                          f"{dev.wgp_per_sa} x {dev.simd_per_wgp}"),
                         ("waves/SIMD", f"{dev.max_waves}"),
                         ("CU active", fmt(dev.cu_active))])
    y += 1
    vram = m.get("vram")
    section("activity", [("gfx", num(m.get('gfx_act'), '3d', '%')),
                         ("mem(UMC)", num(m.get('umc_act'), '3d', '%')),
                         ("power", num(m.get('power_w'), '3d', ' W')),
                         ("edge", num(m.get('t_edge'), '3.0f', 'C')),
                         ("hotspot", num(m.get('t_hot'), '3.0f', 'C')),
                         ("mem", num(m.get('t_mem'), '3.0f', 'C'))])
    section("clocks", [("gfx", num(m.get('gfxclk'), '4d', ' MHz')),
                       ("soc", num(m.get('socclk'), '4d', ' MHz')),
                       ("mem", num(m.get('uclk'), '4d', ' MHz')),
                       ("VRAM", f"{vram[0] if vram else '-'} / "
                                f"{vram[1] if vram else '-'} MiB")])
    if g:
        t = g["top"]
        section("GRBM busy", [(f"{k:<4}", f"{t[k]:3.0f}%") for k in
                              ("GUI", "CP", "CPC", "SPI", "TA", "TCP", "EA",
                               "SX", "GDS", "SDMA", "RLC")])
    elif samp.grbm:
        section("GRBM busy", [samp.grbm.err])
    caches = [(lvl.upper(), f"{c['req'] / 1e9:5.2f} G/s {c['hit_pct']:3.0f}% hit")
              for lvl in ("l0", "l1", "l2") for c in [m.get(lvl)] if c]
    if caches:
        section("caches", caches)
    lat = []
    mhz = m.get("gfxclk")

    def cyc(c):
        return f"{c:5.0f} cyc" + (f" {1e3 * c / mhz:5.0f} ns" if mhz else "")

    if "l0" in m:
        lat.append(("vector memory (L0 in to out)",
                    cyc(m["l0"]["latency_cycles"])))
    if "l1" in m:
        lat.append(("L1 read from L2", cyc(m["l1"]["l2_latency_cycles"])))
    if lat:
        section("latency", lat)
    l2, ea, sq = m.get("l2"), m.get("ea"), m.get("sq")
    if l2:
        mem = [("reads", f"{l2['mem_rd'] / 1e6:5.0f} M/s"),
               ("writes", f"{l2['mem_wr'] / 1e6:5.0f} M/s")]
        if ea:
            mem.append(("system memory", f"{ea['io'] / 1e6:5.0f} M/s"))
        mem.append(("L2 channels", f"{l2['channels']}"))
        section("memory", mem)
    if sq:
        section("SQ", [("resident", f"{sq['resident']:.1f}"),
                       ("waiting", f"{sq['wait_pct']:4.1f}%"),
                       ("no issue", f"{sq['wait_issue_pct']:4.1f}%"),
                       ("busy", f"{sq['busy_pct']:4.1f}%"),
                       ("VALU", f"{sq['valu'] / 1e9:.2f} G/s"),
                       ("SALU", f"{sq['salu'] / 1e9:.2f} G/s")])
    k = m.get("knod")
    if k and k["mpps"] > 0.01 and (caches or sq):
        pk = k["mpps"] * 1e6
        per = [(lvl.upper(), f"{m[lvl]['req'] / pk:.1f}")
               for lvl in ("l0", "l1", "l2") if lvl in m]
        if l2:
            per += [("mem rd", f"{l2['mem_rd'] / pk:.1f}"),
                    ("mem wr", f"{l2['mem_wr'] / pk:.1f}")]
        if ea:
            per.append(("sys", f"{ea['io'] / pk:.1f}"))
        if sq:
            per += [("VALU", f"{sq['valu'] / pk:.1f}"),
                    ("SALU", f"{sq['salu'] / pk:.1f}"),
                    ("VMEM cyc", f"{sq['vmem_cycles'] / pk:.1f}")]
        section("per packet", per)
    if samp.perf and samp.perf.err:
        section("counters", [samp.perf.err])
    c = m.get("check")
    if c:
        zero = [n.upper() for n, v in m.get("raw", {}).items() if not any(v)]
        section("counter check", [("all 0", " ".join(zero)),
                                  ("CP_PERFMON_CNTL", f"{c['cntl']:#x}")])
        if sq and not sq["resident"]:
            section("", [("no waves counted",
                          "relaunch them (knod: re-attach) with knod-top "
                          "running once")])
    if w:
        section("waves", [("resident", f"{w['waves']:.1f}"),
                          ("SIMD", f"{w['simds_used']:3d}/{w['simds']}"),
                          ("WGP", f"{w['wgps_used']:3d}/{w['wgps']}"),
                          ("wave64", f"{100 * w['wave64_share']:3.0f}%"),
                          ("VGPR blocks", f"{w['vgprs']:4.1f}"),
                          ("scans", f"{w['scans']} x {w['scan_ms']:.0f} ms"),
                          ("torn", f"{w['torn']:.1f}")])
    elif samp.waves:
        section("waves", [samp.waves.err])
    k = m.get("knod")
    if k:
        rows = k["queues"]
        per = [x["per_round"] for x in rows if x["krounds"]]
        section("knod GDA", [("throughput", f"{k['mpps']:.2f} Mpps"),
                             ("queues", f"{len(rows)}"),
                             ("rounds", f"{k['krounds']:5.0f} k/s"),
                             ("packets/round", f"{k['per_round']:5.1f}"
                              + (f" ({min(per):.0f}..{max(per):.0f})"
                                 if per else ""))])
        section("packets/round", [(f"q{x['q']:<2}", f"{x['per_round']:3.0f}",
                                   PAINT.label) for x in rows])
    y += 1

    s = summarise(dev, w, g, m)
    put(" SE  occ%  lanes%  stall%  held%  barr%  infl%  SIMDs  " +
        "  ".join(f"{k:>4}" for k in GRBM_SE_BITS.values()), PAINT.head)
    for i, row in enumerate(s["se"]):
        if not row["present"]:
            put_cells([(f" {i:2d}", PAINT.label), ("  harvested", PAINT.key)])
            continue
        busy = "  ".join(f"{row.get(k, 0):4.0f}" if k in row else "   -"
                         for k in GRBM_SE_BITS.values())
        put_cells([(f" {i:2d}", PAINT.label),
                   (f"  {row['occ']:4.0f}  {row['lanes']:6.0f}  "
                    f"{row['stall']:6.0f}  {row['held']:5.0f}  "
                    f"{row['barrier']:5.0f}  {row['infl']:5.0f}  "
                    f"{row['simds_used']:5d}  {busy}", PAINT.value)])
    y += 1

    if w:
        vals = w[view]
        shown = [vals[samp.waves.idx(se, sa, wgp, k)]
                 for se in range(dev.num_se) for sa in range(dev.sa_per_se)
                 for wgp in range(dev.wgp_per_sa)
                 if dev.present(se, sa, wgp) for k in range(dev.simd_per_wgp)]
        lo, hi = PAINT.span(shown)
        put_cells([(f"per SIMD, {VIEW_NAMES[view]}  ", PAINT.head)] +
                  PAINT.legend(lo, hi) +
                  [(f"   [{PAINT.mode}{', auto' if PAINT.auto else ''}] "
                    "v view, c colours, a auto scale", 0)])
        absent = " " + "-" * (CELL * dev.simd_per_wgp) + " "
        for se in range(dev.num_se):
            if not dev.se_present(se):
                put_cells([(f" SE{se}    ", PAINT.label),
                           (" harvested", PAINT.key)])
                continue
            for sa in range(dev.sa_per_se):
                parts = [(f" SE{se} SA{sa}", PAINT.label), (" ", 0)]
                for wgp in range(dev.wgp_per_sa):
                    if not dev.present(se, sa, wgp):
                        parts.append((absent + " ", curses.A_DIM))
                        continue
                    i = samp.waves.idx(se, sa, wgp, 0)
                    parts.append(("[", 0))
                    parts += [PAINT.cell(vals[i + k], lo, hi)
                              for k in range(dev.simd_per_wgp)]
                    parts.append(("] ", 0))
                put_cells(parts)
        y += 1
        hist = w["lane_hist"]
        rows = [hist[:32]] + ([hist[32:]] if w["wave64_share"] else [])
        lo, hi = PAINT.span([v for r in rows for v in r])
        put_cells([("lane on share: of all resident waves, those with the "
                    "lane in EXEC  ", PAINT.head)] +
                  PAINT.legend(lo, hi))
        for n, r in enumerate(rows):
            put_cells([(f" {32 * n:2d}-{32 * n + 31:2d}", PAINT.label),
                       (" ", 0)] +
                      [PAINT.cell(v, lo, hi) for v in r] +
                      [("   min ", PAINT.key),
                       (f"{100 * min(r):.0f}%", PAINT.value),
                       ("  max ", PAINT.key),
                       (f"{100 * max(r):.0f}%", PAINT.value)])
        put("       " + "".join(f"{i:<{CELL * 8}d}" for i in range(0, 32, 8)),
            PAINT.key)
        y += 1
        put("waves by owner:  vmid me pipe queue  waves", PAINT.head)
        for (vmid, me, pipe, q), n in w["owners"][:max(0, H - y - 1)]:
            put_cells([(" " * 18, 0), (f"{vmid:4d}", PAINT.label),
                       (f" {me:2d} {pipe:4d} {q:5d}  {n:6.1f}", PAINT.value)])
    scr.refresh()


def ui(scr, dev, samp, args):
    curses.curs_set(0)
    PAINT.setup(args.mono, args.colors)
    PAINT.auto = args.auto
    scr.nodelay(True)
    interval, view, paused = args.interval, "occ", False
    w = g = None
    m = {}
    nxt = time.monotonic()
    while True:
        now = time.monotonic()
        if now >= nxt:
            nxt = now + interval
            if not paused:
                w, g, m = samp.take()
            draw(scr, dev, samp, w, g, m, view, interval, paused)
        c = scr.getch()
        if c in (ord("q"), 27):
            return
        if c == ord("v"):
            view = VIEWS[(VIEWS.index(view) + 1) % len(VIEWS)]
            draw(scr, dev, samp, w, g, m, view, interval, paused)
        elif c == ord("+"):
            interval = min(10.0, interval * 2)
        elif c == ord("-"):
            interval = max(0.25, interval / 2)
        elif c == ord("p"):
            paused = not paused
        elif c in (ord("c"), ord("a")):
            if c == ord("c"):
                PAINT.cycle()
            else:
                PAINT.auto = not PAINT.auto
            draw(scr, dev, samp, w, g, m, view, interval, paused)
        time.sleep(0.05)


def set_gfxoff(dev, on):
    """0 to amdgpu_gfxoff keeps GFX powered, so register reads see it."""
    if not dev.debugfs:
        return False
    try:
        with open(dev.debugfs + "amdgpu_gfxoff", "wb") as f:
            f.write(struct.pack("<I", 1 if on else 0))
        return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-c", "--card", type=int, help="DRM card number")
    ap.add_argument("-i", "--interval", type=float, default=1.0,
                    help="seconds a window lasts (1)")
    ap.add_argument("--max-waves", type=int,
                    help="wave slots to read per SIMD (all)")
    ap.add_argument("--no-waves", action="store_true")
    ap.add_argument("--no-grbm", action="store_true")
    ap.add_argument("--keep-gfxoff", action="store_true",
                    help="leave GFXOFF as it is (reads may see zeros)")
    ap.add_argument("--colors", choices=["heat", "grey", "bars"],
                    help="how shares are drawn (heat)")
    ap.add_argument("--auto", action="store_true",
                    help="stretch the scale to the values shown")
    ap.add_argument("--mono", action="store_true", help="no colours")
    ap.add_argument("--json", action="store_true",
                    help="print a window's numbers as JSON lines")
    ap.add_argument("-n", "--count", type=int, default=0,
                    help="with --json, windows to print (0: forever)")
    args = ap.parse_args()

    dev = Device(args.card)
    if os.geteuid() != 0:
        print("knod-top: debugfs needs root; showing SMU numbers only",
              file=sys.stderr)
        args.no_waves = args.no_grbm = True
    gfxoff = not args.keep_gfxoff and set_gfxoff(dev, False)
    samp = Sampler(dev, args)
    try:
        if args.json:
            i = 0
            while not args.count or i < args.count:
                time.sleep(args.interval)
                w, g, m = samp.take()
                print(json.dumps(summarise(dev, w, g, m)), flush=True)
                i += 1
        else:
            curses.wrapper(ui, dev, samp, args)
    except KeyboardInterrupt:
        pass
    finally:
        samp.close()
        if gfxoff:
            set_gfxoff(dev, True)


if __name__ == "__main__":
    main()
