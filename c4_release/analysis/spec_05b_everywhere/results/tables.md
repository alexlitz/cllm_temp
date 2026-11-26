### corpus1096 lanes (GPU)

| weights | programs | exact | tokens | config | wall | tok/s | VM steps/s |
|---|---|---|---|---|---|---|---|
| v2 `8306321d` | 1053 | **1053/1053** | 1,282,018 | B=64 S=140 rowblock=off graph=True | 161 s | 7,939 | 226.6 | `q05b_v2_c1096_le9000_norb_b64`
| v2 `8306321d` | 1053 | **1053/1053** | 1,282,018 | B=32 S=140 rowblock=140 graph=True | 352 s | 3,638 | 103.9 | `q05b_v2_c1096_le9000_rb140_b32`
| v2 `8306321d` | 35 | **29/35** | 507,430 | B=8 S=140 rowblock=140 graph=True | 10,964 s | 46 | 1.3 | `q05b_v2_c1096_long_rb140_b8`
| v3 `e7aad237` | 1053 | **1053/1053** | 1,282,018 | B=64 S=140 rowblock=off graph=True | 214 s | 5,990 | 171.0 | `q05b_v3_c1096_le9000_norb_b64`
| v3 `e7aad237` | 1053 | **1053/1053** | 1,282,018 | B=32 S=140 rowblock=140 graph=True | 514 s | 2,494 | 71.2 | `q05b_v3_c1096_le9000_rb140_b32`
| v3 `e7aad237` | 35 | **35/35** | 507,010 | B=8 S=140 rowblock=140 graph=True | 686 s | 739 | 21.1 | `q05b_v3_c1096_long_rb140_b8`
| v3v4b `3528187f` | 1053 | **1053/1053** | 1,282,018 | B=64 S=140 rowblock=off graph=True | 329 s | 3,893 | 111.1 | `q05b_v3v4b_c1096_le9000_norb_b64`
| v3v4b `3528187f` | 1053 | **1053/1053** | 1,282,018 | B=64 S=140 rowblock=140 graph=True | 301 s | 4,264 | 121.7 | `q05b_v3v4b_c1096_le9000_rb140_b64`
| v3v4b `3528187f` | 35 | **35/35** | 507,010 | B=4 S=140 rowblock=140 graph=True | 1,359 s | 373 | 10.7 | `q05b_v3v4b_c1096_long_rb140_b4`

### DIV/MOD shape sweep, no rowblock (64 shortest DIV/MOD programs)

| weights | B×S | exact |
|---|---|---|
| v1 | 16×35 | 3/64 |
| v1 | 32×140 | 3/64 |
| v1 | 64×140 | 3/64 |
| v2 | 16×35 | 64/64 |
| v2 | 32×140 | 64/64 |
| v2 | 64×70 | 64/64 |
| v3 | 16×35 | 64/64 |
| v3 | 32×140 | 64/64 |
| v3 | 64×70 | 64/64 |
| v3v4b | 16×35 | 64/64 |
| v3v4b | 32×140 | 64/64 |
| v3v4b | 64×70 | 64/64 |

### compaction (spec_longrun, GPU host engine B=1)

| weights | programs | exact | tokens | compactions | wall | tok/s |
|---|---|---|---|---|---|---|
| v2 | 8 | **8/8** | 1,030,408 | 151 | 2,754 s | 374 | `q05b_v2_c1096_beyondwindow_longrun_gpu`
| v2 | 6 | **6/6** | 144,696 | 16 | 190 s | 763 | `q05b_v2_c1096_recfib6_longrun_gpu`
| v3 | 8 | **8/8** | 1,030,408 | 151 | 2,776 s | 371 | `q05b_v3_c1096_beyondwindow_longrun_gpu`
| v3v4b | 8 | **8/8** | 1,030,408 | 151 | 1,511 s | 682 | `q05b_v3v4b_c1096_beyondwindow_longrun_gpu`

### GPU B=1 vs package run_ar / lean one-token loop (3 programs)

* v2: spec 5,183 tokens in 4.7 s = **1,096 tok/s**, 3/3 == reference; package run_ar 22.5 tok/s (231 s), spec == package 3/3; lean graph-less one-token loop 31.1 tok/s, spec == lean 3/3
* v3: spec 5,183 tokens in 7.4 s = **704 tok/s**, 3/3 == reference; package run_ar 22.8 tok/s (227 s), spec == package 3/3; lean graph-less one-token loop 31.6 tok/s, spec == lean 3/3
* v3v4b: spec 5,183 tokens in 10.1 s = **515 tok/s**, 3/3 == reference; package run_ar 18.6 tok/s (278 s), spec == package 3/3; lean graph-less one-token loop 30.8 tok/s, spec == lean 3/3

### queue jobs (TEST)

| job | where | verdict | wall | detail |
|---|---|---|---|---|
| `spec05b-adv-cpu-v2` | local | PROVEN | 1,931 s | 0.5B speculative decoding: 96/96 (program, draft, engine) runs emit exactly the plain greedy stream (lean one-token loop, package run_ar) for honest and 7 wrong drafts; device cpu, S=70 |
| `spec05b-adv-cpu-v3` | local | PROVEN | 1,890 s | 0.5B speculative decoding: 96/96 (program, draft, engine) runs emit exactly the plain greedy stream (lean one-token loop, package run_ar) for honest and 7 wrong drafts; device cpu, S=70 |
| `spec05b-adv-cpu-v3v4b` | local | PROVEN | 1,890 s | 0.5B speculative decoding: 96/96 (program, draft, engine) runs emit exactly the plain greedy stream (lean one-token loop, package run_ar) for honest and 7 wrong drafts; device cpu, S=70 |
| `spec05b-bench-cpu-v2` | local | PROVEN | 230 s | bench corpus88 weights 8306321d cpu: 8/8 spec == reference, 8/8 spec == plain lean; plain 40.5 tok/s, spec 125.0 tok/s, S=140 |
| `spec05b-bench-cpu-v3` | local | PROVEN | 240 s | bench corpus88 weights e7aad237 cpu: 8/8 spec == reference, 8/8 spec == plain lean; plain 39.0 tok/s, spec 119.9 tok/s, S=140 |
| `spec05b-bench-cpu-v3v4b` | local | PROVEN | 230 s | bench corpus88 weights 3528187f cpu: 8/8 spec == reference, 8/8 spec == plain lean; plain 38.0 tok/s, spec 144.4 tok/s, S=140 |
| `spec05b-evict-v2-adv` | local | PROVEN | 360 s | ev-v2-adv: 3/3 exact (every token vs reference), 1298 tokens, spec 72.4 tok/s, 3/3 spec == plain evicting loop, plain 33.1 tok/s, adversarial 24/24 == plain; weights 8306321d, mode drop, spec=True |
| `spec05b-evict-v2-c88-s0of2` | local | PROVEN | 3,221 s | ev-v2-c88-s0: 44/44 exact (every token vs reference), 68574 tokens, spec 81.7 tok/s, 44/44 spec == plain evicting loop, plain 29.3 tok/s; weights 8306321d, mode drop, spec=True |
| `spec05b-evict-v2-c88-s1of2` | local | PROVEN | 2,831 s | ev-v2-c88-s1: 44/44 exact (every token vs reference), 61644 tokens, spec 85.6 tok/s, 44/44 spec == plain evicting loop, plain 29.7 tok/s; weights 8306321d, mode drop, spec=True |
| `spec05b-evict-v2-long` | local | PROVEN | 1,850 s | ev-v2-loopsum37: 1/1 exact (every token vs reference), 30906 tokens, spec 51.0 tok/s, 1/1 spec == plain evicting loop, plain 25.1 tok/s; weights 8306321d, mode drop, spec=True |
| `spec05b-evict-v2-mutant-age70` | local | PROVEN | 30 s | ev-v2-mutant: mis-evicting mutant age70 under speculation is caught: 1/3 programs leave the reference stream [[1046, 321, None]] |
| `spec05b-evict-v3-adv` | local | PROVEN | 400 s | ev-v3-adv: 3/3 exact (every token vs reference), 1298 tokens, spec 89.1 tok/s, 3/3 spec == plain evicting loop, plain 28.5 tok/s, adversarial 24/24 == plain; weights e7aad237, mode drop, spec=True |
| `spec05b-evict-v3-c88-s0of2` | local | PROVEN | 2,921 s | ev-v3-c88-s0: 44/44 exact (every token vs reference), 68574 tokens, spec 90.7 tok/s, 44/44 spec == plain evicting loop, plain 32.1 tok/s; weights e7aad237, mode drop, spec=True |
| `spec05b-evict-v3-c88-s1of2` | local | PROVEN | 2,831 s | ev-v3-c88-s1: 44/44 exact (every token vs reference), 61644 tokens, spec 87.7 tok/s, 44/44 spec == plain evicting loop, plain 29.5 tok/s; weights e7aad237, mode drop, spec=True |
| `spec05b-evict-v3-long` | local | PROVEN | 1,860 s | ev-v3-loopsum37: 1/1 exact (every token vs reference), 30906 tokens, spec 48.7 tok/s, 1/1 spec == plain evicting loop, plain 25.7 tok/s; weights e7aad237, mode drop, spec=True |
| `spec05b-io-v2-argv` | queue | PROVEN | 1,800 s | tool argv on cpu (spec, csr), weights 61f0c8ad: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 15856 tokens, S=140 |
| `spec05b-io-v2-asm-adv` | local | PROVEN | 270 s | neural asm on cpu (spec, csr), weights c188dc7f: 5/5 programs pass (every token vs reference, stdout vs reference and gcc), 1230 tokens, S=140 |
| `spec05b-io-v2-hello-adv2` | local | PROVEN | 7,422 s | neural print on cpu (spec, csr), weights c188dc7f: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 16836 tokens, S=140 |
| `spec05b-io-v2-tool-small-adv2` | local | PROVEN | 4,711 s | tool tool on cpu (spec, csr), weights 61f0c8ad: 2/2 programs pass (every token vs reference, stdout vs reference and gcc), 20827 tokens, S=140 |
| `spec05b-io-v3-argv` | queue | PROVEN | 1,889 s | tool argv on cpu (spec, csr), weights b24ee1e3: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 15856 tokens, S=140 |
| `spec05b-io-v3-asm-adv` | local | PROVEN | 270 s | neural asm on cpu (spec, csr), weights cffb9405: 5/5 programs pass (every token vs reference, stdout vs reference and gcc), 1230 tokens, S=140 |
| `spec05b-io-v3-hello-adv2` | local | PROVEN | 7,532 s | neural print on cpu (spec, csr), weights cffb9405: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 16836 tokens, S=140 |
| `spec05b-io-v3-tool-small-adv2` | local | PROVEN | 4,751 s | tool tool on cpu (spec, csr), weights b24ee1e3: 2/2 programs pass (every token vs reference, stdout vs reference and gcc), 20827 tokens, S=140 |
| `spec05b-io-v3v4b-argv` | queue | PROVEN | 1,890 s | tool argv on cpu (spec, csr), weights decd848c: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 15856 tokens, S=140 |
| `spec05b-io-v3v4b-asm-adv` | local | PROVEN | 280 s | neural asm on cpu (spec, csr), weights 4e34b665: 5/5 programs pass (every token vs reference, stdout vs reference and gcc), 1230 tokens, S=140 |
| `spec05b-io-v3v4b-hello-adv2` | local | PROVEN | 7,281 s | neural print on cpu (spec, csr), weights 4e34b665: 1/1 programs pass (every token vs reference, stdout vs reference and gcc), 16836 tokens, S=140 |
| `spec05b-io-v3v4b-tool-small-adv2` | local | PROVEN | 4,771 s | tool tool on cpu (spec, csr), weights decd848c: 2/2 programs pass (every token vs reference, stdout vs reference and gcc), 20827 tokens, S=140 |
