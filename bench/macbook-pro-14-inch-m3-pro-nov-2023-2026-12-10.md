# Apple MacBook Pro (14-inch, M3 Pro, Nov 2023)

| | |
|---|---|
| Date | 2026-12-10 |
| GPU | Apple M3 Pro (G15S B1) |
| Vulkan driver | Mesa 26.3.0-devel (git-73256d5c5e), Borealis, derived from Honeykrisp |
| RAM (usable, MemTotal) | 17 GiB |
| GPU budget at start | 5692 MiB |
| OS, kernel | Aurora Fedora Remix 44, 7.3.0-57.fc44.aurora.aarch64 |
| Port | patches up to `624d3d2` |
| Settings | expert cache 768 MiB, routers `stock`, `-t 4 -c 4096 -ub 512`, direct I/O |

| Measurement | Result |
|---|---:|
| Prompt processing, 512 tokens | 44.71 tok/s |
| Decode, 128 tokens after a 64-token prompt (warm run) | 5.54 tok/s |
| Decode, same, first run after loading | 5.61 tok/s |
| Flash read per token (warm decode run) | 85.3 MiB |
| Hottest sensor during the runs | 70 °C |
