# Contributors

TurboFit is Apache-2.0 and it takes contributions from strangers seriously. This file exists
because it did not exist: work was merged here and its authors were never named, which is a real
harm to a real person's record. Everyone below has merged work in this repository, listed from the
merge history rather than from memory.

| Contributor | Merged PRs | PRs | What they added |
|---|---|---|---|
| **Christophe Rudyj** ([@kuipou](https://github.com/kuipou)) | 7 | #16, #19, #20, #22, #23, #26, #28 | Improve Windows native setup reliability; hide Turbofit scheduled task launchers; accept Vulkan 8 GB reporting delta; +4 more |
| **Sahil Saghir** ([@Sahil-SS9](https://github.com/Sahil-SS9)) | 5 | #34, #35, #36, #37, #127 | Turbofit Linux runtime: streaming usage, reasoning budgets…; expire abandoned lifecycle leases instead of orphaning every…; clamp persisted monotonic waits on load; +2 more |
| **LewfKrad** ([@lEWFkRAD](https://github.com/lEWFkRAD)) | 3 | #83, #117, #118 | Strata IQ3_S runtime profile for 1x96 + verified TPS evidence…; Basalt IQ3_S runtime profile for 1x96 + verified evidence…; vLLM Inkling 2 Mini runtime profile for 1x96 + spec-7… |
| **Kyle Durepos** ([@mojomast](https://github.com/mojomast)) | 3 | #40, #41, #42 | Keep the Hermes plugin installable (remove critical…; make runtime patches apply on core.autocrlf=true checkouts…; Windows native installer gateway health check (10-minute… |
| **nacho** ([@zorroukk](https://github.com/zorroukk)) | 2 | #38, #50 | Restrict browser CORS to loopback origins; gateway file logging + runtime status fallback to published… |
| **3x3xX3N0N** ([@3x3xX3N0N](https://github.com/3x3xX3N0N)) | 1 | #32 | Read system RAM without raising or returning a negative… |
| **Steve Baker** ([@5tevebaker](https://github.com/5tevebaker)) | 1 | #30 | Add managed Apple MLX runtime for Qwen 3.8 27B |
| **quick** ([@awknode](https://github.com/awknode)) | 1 | #2 | Windows native support — shim, downloader, hardware fix… |
| **Gille** ([@helix4u](https://github.com/helix4u)) | 1 | #4 | Add hardened native Apple Silicon runtime |
| **joo00der** ([@jihtsan](https://github.com/jihtsan)) | 1 | #52 | Keep Hermes profile settings when publishing Turbofit |
| **Jim Northrup** ([@jnorthrup](https://github.com/jnorthrup)) | 1 | #88 | Hf-aria2-mcp, MCP bridge for pinned HF downloads via… |
| **KeyArgo** ([@KeyArgo](https://github.com/KeyArgo)) | 1 | #5 | Handle unified-memory GPUs (DGX Spark / GB10) in NVIDIA… |
| **Richard Ahlquist** ([@rahlquist](https://github.com/rahlquist)) | 1 | #11 | Clear Hermes plugin-guard security scan (dangerous → safe)… |
| **Rui He** ([@rhCat](https://github.com/rhCat)) | 1 | #3 | Treat an unreadable status as still-resident, not as unloaded |
| **ryphez** ([@ryphez](https://github.com/ryphez)) | 1 | #25 | Explain remote Mac model servers |
| **topbronson** ([@topbronson](https://github.com/topbronson)) | 1 | #43 | Accept shared-memory machines at their installed RAM class |


## Also owed

- **[@5tebaker](https://github.com/5tebaker)** — the MTPLX runtime adapter for Apple Silicon
  (PR #31), still an open draft, and still the most complete Apple-lane work anyone has sent us.
- **[@Sahil-SS9](https://github.com/Sahil-SS9)** — issue #39, "main is red after 86a3f40": filed
  against a broken build instead of worked around. A bug report that names the commit is a
  contribution.
- **[@rmorgan15](https://github.com/rmorgan15)** — PR #97, runtime catalog and profile updates,
  closed over scope rather than quality.

## How credit works here

- A merged PR lands with its author's commit preserved; `git log --format='%an <%ae>'` is the
  record and `.mailmap` keeps one person from appearing as three.
- If your work is merged and you are not in this file, that is a defect in this file. Open a PR
  against it — the fix is one line.
- Benchmark data, hardware reports and bug reports are credited here too. Evidence is the product.
