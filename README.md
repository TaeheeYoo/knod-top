# knod-top

What an AMD GPU's units are doing, in detail, live. Where amdgpu_top shows a GPU's busy share as one number, knod-top shows each SIMD, each lane, and each shader engine's blocks.

```
sudo ./install-deps.sh        # python3 with curses, 256-colour terminfo; checks debugfs and the GPU
sudo ./knod_top.py            # curses view
sudo ./knod_top.py --json -n 5 -i 2   # five 2 s windows as JSON lines
```

The tool needs root, because it reads debugfs. gfx10 and gfx11 are supported (RDNA2, RDNA3). ROCm is not needed.

On gfx12 (RDNA4) the counters are the L2's (GPUPerfAPI's event numbers) and the SQ's, from the WGPs' SQs - gfx12's SQG has no wait or instruction events - whose 32-bit counters are read every 100 ms into 64-bit totals; no L0, L1 or GCEA yet, their gfx12 events unconfirmed. Their clock is kept on through RLC_CGTT_MGCG_OVERRIDE alone: RLC_RLCS_PERFMON_CLK_CNTL_UCODE is at 0x4ed5 on gfx12, and writing gfx11's 0x4ed9 there is what an earlier knod-top did, with a 9060 XT going down. Reading a running gfx12 wave's registers at all - `amdgpu_wave`, or one by one through `amdgpu_regs` - cuts it off from memory (knod's engine fell from 98 Mpps to 20 and would not stop). So on gfx12 knod-top halts every wave for the scan, as umr does (`SQ_CMD` SETHALT, broadcast), reads STATUS, PC, EXEC, HW_ID1, HW_ID2, GPR_ALLOC and IB_STS one by one through `amdgpu_regs`, and resumes them: once a second, since the waves stand still while it reads. Halted, a wave's PC does not move, so stall and held are not shown there, nor barrier, which gfx12's STATUS does not have. Do not use `amdgpu_wave` on gfx12 while knod runs.

## Sources

| source | what | how |
|---|---|---|
| waves | Per SIMD: occupancy (resident waves / slots), lanes EXEC has on, the share of waves stalled on memory, held, with memory in flight, or in a barrier. The share of each lane. Waves by VMID / ME / pipe / queue. SIMDs and WGPs in use. | `debugfs amdgpu_wave`. Every wave slot of every SIMD is read over and over. A wave is placed where its `HW_ID1` says it is. |
| grbm | Busy share of each block: GUI, CP, CPC, SPI, TA, TCP, EA (memory arbiter), SX, … for the whole GPU, and SPI / TA / TCP / SX / … for each SE. | `debugfs amdgpu_regs`: `GRBM_STATUS`, `GRBM_STATUS2`, `GRBM_STATUS_SE<n>` sampled in a thread. The GC base address comes from sysfs `ip_discovery`. |
| caches | L0 (TCP, per CU), L1 (GL1C, per SA) and L2 (GL2C, per channel): requests a second and hit rate. **latency**: the average vector memory instruction from entering the L0 to leaving it (misses down to memory included), and the average read the L1 sends the L2 until its data is back, in cycles and ns at the current GFX clock. gc 10.3's L0 latency event is inferred from the gc 11 layout and may be wrong. | The GPU's performance counters, programmed through `debugfs amdgpu_regs` with `GRBM_COUNT` for the clock. Events for gc 10.3 and 11 come from GPUPerfAPI and rocprofiler. knod-top takes the counters while it runs, so do not run it together with rocprof. |
| memory | Reads and writes the L2 sends to memory, and the GCEA's requests to system memory (over PCIe). The MALL (Infinity Cache) sits in the data fabric, where GC's counters do not reach. | GL2C, GCEA counters. |
| SQ | Resident waves (wave cycles / clock), the share of wave cycles waiting on anything and with nothing to issue, the SQ's busy share, VALU and SALU instructions a second, cycles in VMEM instructions. Unlike the wave scan, they see busy waves too. | SQ counters (gc 10.3 `SQ_PERFCOUNTERn`, gc 11 `SQG_PERFCOUNTERn`), per SE. |
| per packet | With knod, each of the above per packet. | |
| smu | GFX and memory-controller (UMC) activity, clocks, power, temperatures, VRAM in use. | sysfs `gpu_metrics`, `gpu_busy_percent`, `mem_busy_percent`, `mem_info_vram_*`, hwmon. |

Where knod is loaded, a **knod GDA** line also shows. It reads debugfs `knod/gda` and gives each queue's packets a second, rounds a second, and packets a round. A round near the workgroup's lanes means the shader always had a full batch waiting.

All numbers are shares of samples within a window (`-i`, 1 s by default), not hardware counters. A share is as fine as the number of samples taken. The status line shows how many scans and GRBM reads a window had.

## Reading it

Each share is a cell coloured on a scale from 0% to 100%. The legend above each block shows the scale.

- `heat` (the default on 256 colours): black, dark red, red, orange, yellow, white.
- `grey`: black to white.
- `bars`: `▁▂▃▄▅▆▇█` in colour; this is used where there are no 256 colours.

With auto scale (`a`, or `--auto`), the scale runs from the lowest value on screen to the highest, so that close values such as 82% and 87% end up far apart. The legend then shows that range.

## Keys

`q` quit · `v` per-SIMD view (occupancy, lanes, stall, held, in flight, barrier) · `c` colours · `a` auto scale · `+`/`-` window length · `p` pause

## Notes

- While running, knod-top writes 0 to `amdgpu_gfxoff`, so that register reads see a powered GFX block. It restores the setting on exit. `--keep-gfxoff` leaves GFXOFF alone.
- Which SEs and WGPs a part has, and which are harvested (shown as `harvested` and `----`), comes from the `AMDGPU_INFO_DEV_INFO` CU bitmap on the card's render node. Without it, every slot the KFD topology allows is drawn.
- A full wave scan reads every slot through the kernel, about 2–3 thousand reads on a large part. `--max-waves N` reads only the first N slots of each SIMD.
- "Lanes on" counts EXEC bits of resident waves. A wave that is waiting still has its lanes on; read it together with "stall".
- On a GPU whose waves never pause, the wave scan misses most of them: a wave executing when read comes back as no wave (gc 10.3) or torn (gc 11). The SQ counters see them.
- A wave's work counts, in the SQ and in the caches, only if it launched with SQ `CS_EN` set, and on gc 11 only if its queue has `PERFCOUNT_ENABLE`. knod-top sets `CS_EN` and leaves it set on exit, so long-running waves, such as knod's, must be launched once after knod-top first runs: start knod-top, then re-attach knod (or take its interface down and up). A GPU reset clears it again.
- knod-top never resets the counters (`CP_PERFMON_CNTL` 0): that clears what running waves took at launch. It starts and stops them and takes deltas.
- A running wave read without halting it can come back torn, with fields of another wave mixed in. A wave is counted only when two reads in a row agree on what stays the same while it lives: HW_ID1, HW_ID2, its GPR allocation and wave64. It is read up to three more times; a wave that never settles is counted as torn in the status line.
- Each live wave is read twice in a row, some tens of µs apart. If its PC has not moved and it has memory outstanding, it counts as **stall**: it is stopped on an `s_waitcnt`, waiting for memory. If its PC has not moved and nothing is outstanding, it counts as **held**: it is in `s_sleep`, a barrier, or one long instruction. **infl** is the share of waves with memory requests in flight (`vm`/`lgkm`/`vs` counters > 0), whether or not they wait on them. It is an upper bound on stall, not a stall.
