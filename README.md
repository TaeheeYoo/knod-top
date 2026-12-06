# knod-top

What an AMD GPU's units are doing, in detail, live. Where amdgpu_top shows a GPU's busy share as one number, knod-top shows each SIMD, each lane, and each shader engine's blocks.

```
sudo ./install-deps.sh        # python3 with curses, 256-colour terminfo; checks debugfs and the GPU
sudo ./knod_top.py            # curses view
sudo ./knod_top.py --json -n 5 -i 2   # five 2 s windows as JSON lines
```

The tool needs root, because it reads debugfs. gfx10 and later are supported (RDNA2, RDNA3). ROCm is not needed.

## Sources

| source | what | how |
|---|---|---|
| waves | Per SIMD: occupancy (resident waves / slots), lanes EXEC has on, the share of waves stalled on memory, held, with memory in flight, or in a barrier. The share of each lane. Waves by VMID / ME / pipe / queue. SIMDs and WGPs in use. | `debugfs amdgpu_wave`. Every wave slot of every SIMD is read over and over. A wave is placed where its `HW_ID1` says it is. |
| grbm | Busy share of each block: GUI, CP, CPC, SPI, TA, TCP, EA (memory arbiter), SX, … for the whole GPU, and SPI / TA / TCP / SX / … for each SE. | `debugfs amdgpu_regs`: `GRBM_STATUS`, `GRBM_STATUS2`, `GRBM_STATUS_SE<n>` sampled in a thread. The GC base address comes from sysfs `ip_discovery`. |
| l2 (`--l2`) | L2 requests, hit rate, misses, reads sent to memory, and the share of cycles its writes to memory stall, summed over every channel. With knod, the same per packet. | The GL2C performance counters, programmed through `debugfs amdgpu_regs` (events 42, 43, 96, 88; gc 10.3 and 11). knod-top takes the GPU's performance counters while it runs, so do not run it together with rocprof. It puts them back on exit. |
| sq (`--sq`) | Counts only waves launched while `CS_EN` was set and whose queue has `PERFCOUNT_ENABLE`: `CS_EN` stays set after exit, so relaunch long-running waves (re-attach knod) once with `--sq` running. Per SE, summed: resident waves (wave cycles / clock), the share of wave cycles waiting on anything and with nothing to issue, the SQ's busy share, VALU and SALU instructions a second, cycles in VMEM instructions. With knod, per packet. Unlike the wave scan, they see busy waves too. | The SQ performance counters (gc 10.3 `SQ_PERFCOUNTERn`, gc 11 `SQG_PERFCOUNTERn`) with `CS_EN`, and `GRBM_COUNT` for the clock, programmed as for `--l2`. |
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
- On a GPU whose waves never pause, the wave scan misses most of them: a wave executing when read comes back as no wave (gc 10.3) or torn (gc 11). Use `--sq` there.
- A running wave read without halting it can come back torn, with fields of another wave mixed in. A wave is counted only when two reads in a row agree on what stays the same while it lives: HW_ID1, HW_ID2, its GPR allocation and wave64. It is read up to three more times; a wave that never settles is counted as torn in the status line.
- Each live wave is read twice in a row, some tens of µs apart. If its PC has not moved and it has memory outstanding, it counts as **stall**: it is stopped on an `s_waitcnt`, waiting for memory. If its PC has not moved and nothing is outstanding, it counts as **held**: it is in `s_sleep`, a barrier, or one long instruction. **infl** is the share of waves with memory requests in flight (`vm`/`lgkm`/`vs` counters > 0), whether or not they wait on them. It is an upper bound on stall, not a stall.
