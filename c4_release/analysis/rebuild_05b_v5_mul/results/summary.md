| gate | build | programs exact | tokens |
|---|---|---|---|
| c_c1096 | 78075c1e | 1096/1096 | 2,819,436 |
| c_edge_a | 78075c1e | 10200/10200 | 1,795,200 |
| c_edge_b | 78075c1e | 10202/10202 | 1,795,552 |
| c_f464 | 78075c1e | 464/464 | 81,664 |
| c_fresh5200 | 78075c1e | 5200/5200 | 915,200 |
| c_jump14000000 | 78075c1e | 184/184 | 478,879 |
| cmp_corpus88_cpu | 33e904b6 | 88/88 | 130,218 |
| i_c1096 | 380633b4 | 1096/1096 | 2,819,436 |
| i_f464 | 380633b4 | 464/464 | 81,664 |
| i_jump16700000 | 380633b4 | 182/184 | 478,879 |
| icmp_corpus88_cpu | 7621d7b1 | 88/88 | 130,218 |
| icmp_io_asm_argv |  | 6/6 | 24,331 |
| io_argv |  | 1/1 | 23,101 |
| io_asm |  | 5/5 | 1,230 |
| io_print_hello |  | 1/1 | 16,836 |
| io_print_print_chars |  | 1/1 | 68,251 |
| io_print_print_ints |  | 1/1 | 161,841 |
| io_print_print_loop_sum |  | 1/1 | 77,071 |
| io_print_print_strings |  | 1/1 | 53,481 |
| io_print_print_widths |  | 1/1 | 249,096 |
| io_stdin_count_lines |  | 1/1 | 68,671 |
| io_stdin_echo |  | 1/1 | 39,271 |
| io_stdin_interactive |  | 1/1 | 88,341 |
| io_stdin_read_buffer |  | 1/1 | 36,191 |
| io_stdin_sum_numbers |  | 1/1 | 81,166 |
| io_stdin_upper |  | 1/1 | 73,116 |
| m_c1096 | 33e904b6 | 1096/1096 | 2,819,436 |
| m_f464 | 33e904b6 | 464/464 | 81,664 |
| m_fresh5200 | 33e904b6 | 5200/5200 | 915,200 |
| m_jump12000000 | 33e904b6 | 92/92 | 238,337 |
| n_c1096 | 7621d7b1 | 1096/1096 | 2,819,436 |
| n_f464 | 7621d7b1 | 464/464 | 81,664 |
| n_jump16700000 | 7621d7b1 | 91/92 | 238,337 |
| q_i-edge-0of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-1of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-2of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-3of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-4of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-5of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-6of8 | 380633b4 | 2552/2552 | 449,152 |
| q_i-edge-7of8 | 380633b4 | 2538/2538 | 446,688 |
| q_i-fresh5200-0of4 | 380633b4 | 1300/1300 | 228,800 |
| q_i-fresh5200-1of4 | 380633b4 | 1300/1300 | 228,800 |
| q_i-fresh5200-2of4 | 380633b4 | 1300/1300 | 228,800 |
| q_i-fresh5200-3of4 | 380633b4 | 1300/1300 | 228,800 |
| tf_mem_c | 78075c1e | 11/11 | 4,981 |
| tf_mem_i | 380633b4 | 11/11 | 4,981 |
| tf_mul_c | 78075c1e | 482/482 | 85,147 |
| tf_mul_cc | 33e904b6 | 482/482 | 85,147 |
| tf_mul_i | 380633b4 | 482/482 | 85,147 |

| job | verdict | wall s | detail |
|---|---|---|---|
| `v5mul-c-tf-mem` | PROVEN | 10.2 | TEST PASS teacher-forced mem (n 256, seed 20261125, shard 0/1) on 78075c1e bounded KV, device cpu: 11 programs, 4981 positions, wrong programs 0 [], 6 s |
| `v5mul-c-tf-mul` | PROVEN | 107.8 | TEST PASS teacher-forced mul (n 256, seed 20261125, shard 0/1) on 78075c1e bounded KV, device cpu: 482 programs, 85147 positions, wrong programs 0 [], 104 s |
| `v5mul-cc-tf-mul` | PROVEN | 92.4 | TEST PASS teacher-forced mul (n 256, seed 20261125, shard 0/1) on 33e904b6 bounded KV, device cpu: 482 programs, 85147 positions, wrong programs 0 [], 87 s |
| `v5mul-cif-divgate-0of4` | PROVEN | 718.9 | set divgate shard 0/4 (max_tokens 0, min_tokens 0, bounded KV True): 9 programs, 1584 emitted tokens, every token certified for every execution in F(A1-A8) with |
| `v5mul-cif-divgate-1of4` | PROVEN | 780.5 | set divgate shard 1/4 (max_tokens 0, min_tokens 0, bounded KV True): 9 programs, 1689 emitted tokens, every token certified for every execution in F(A1-A8) with |
| `v5mul-cif-divgate-2of4` | PROVEN | 667.5 | set divgate shard 2/4 (max_tokens 0, min_tokens 0, bounded KV True): 8 programs, 1408 emitted tokens, every token certified for every execution in F(A1-A8) with |
| `v5mul-cif-divgate-3of4` | PROVEN | 682.8 | set divgate shard 3/4 (max_tokens 0, min_tokens 0, bounded KV True): 8 programs, 1408 emitted tokens, every token certified for every execution in F(A1-A8) with |
| `v5mul-cif-mem` | PROVEN | 2801.4 | set mem shard 0/1 (max_tokens 0, min_tokens 0, bounded KV True): 11 programs, 4981 emitted tokens, every token certified for every execution in F(A1-A8) with th |
| `v5mul-i-edge-0of8` | PROVEN | 503.8 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-1of8` | PROVEN | 509.2 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-2of8` | PROVEN | 511.2 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-3of8` | PROVEN | 505.8 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-4of8` | PROVEN | 428.9 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-5of8` | PROVEN | 418.7 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-6of8` | PROVEN | 418.7 | TEST PASS 2552/2552 exact, 449152 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-edge-7of8` | PROVEN | 423.7 | TEST PASS 2538/2538 exact, 446688 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div edge --s |
| `v5mul-i-fresh5200-0of4` | PROVEN | 219.6 | TEST PASS 1300/1300 exact, 228800 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div battery  |
| `v5mul-i-fresh5200-1of4` | PROVEN | 219.5 | TEST PASS 1300/1300 exact, 228800 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div battery  |
| `v5mul-i-fresh5200-2of4` | PROVEN | 230.1 | TEST PASS 1300/1300 exact, 228800 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div battery  |
| `v5mul-i-fresh5200-3of4` | PROVEN | 240.3 | TEST PASS 1300/1300 exact, 228800 tokens, weights 380633b4, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --spec --max-steps 100000 --div battery  |
| `v5mul-i-io-argv` | PROVEN | 76.7 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 23101 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-asm` | PROVEN | 5.0 | TEST PASS 5/5 token-exact, stdout == reference 5/5, skipped 0, gcc mismatches [], 1230 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --set |
| `v5mul-i-io-print-hello` | PROVEN | 46.1 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 16836 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-print-print_chars` | PROVEN | 87.0 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 68251 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-print-print_ints` | PROVEN | 163.7 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 161841 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --s |
| `v5mul-i-io-print-print_loop_sum` | PROVEN | 97.0 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 77071 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-print-print_strings` | PROVEN | 97.2 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 53481 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-print-print_widths` | PROVEN | 291.9 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 249096 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --s |
| `v5mul-i-io-print` | KILLED_MEMORY | 486.4 |  |
| `v5mul-i-io-stdin-count_lines` | PROVEN | 117.6 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 68671 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin-echo` | PROVEN | 35.9 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 39271 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin-interactive` | PROVEN | 148.5 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 88341 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin-read_buffer` | PROVEN | 51.3 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 36191 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin-sum_numbers` | PROVEN | 112.7 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 81166 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin-upper` | PROVEN | 66.5 | TEST PASS 1/1 token-exact, stdout == reference 1/1, skipped 0, gcc mismatches [], 73116 tokens, args --npz /home/alexlitz/c4_runs/v5_mul/v5i_mul.sparse.npz --se |
| `v5mul-i-io-stdin` | KILLED_MEMORY | 107.5 |  |
| `v5mul-i-tf-mem` | PROVEN | 10.2 | TEST PASS teacher-forced mem (n 256, seed 20261125, shard 0/1) on 380633b4 bounded KV, device cpu: 11 programs, 4981 positions, wrong programs 0 [], 5 s |
| `v5mul-i-tf-mul` | PROVEN | 102.6 | TEST PASS teacher-forced mul (n 256, seed 20261125, shard 0/1) on 380633b4 bounded KV, device cpu: 482 programs, 85147 positions, wrong programs 0 [], 98 s |
| `v5mul-v5c-memcam` | PROVEN | 5.0 | v5 memcam: live hit wins by >= 13230 nats and the zero sink by >= 13168 nats (need 29.1) at every query position < 2^24, every key age, every cache of <= 2^40 r |
| `v5mul-v5c-mul-order-free` | PROVEN | 96.7 | every MUL accumulator of 78075c1e (L8 enable, 528 L10 products, L11-L18 digit/carry banks: gate dot products, silu regimes, ON products, down rows, residual add |
| `v5mul-v5c-npz-provenance` | PROVEN | 40.7 | v5c_mul.sparse.npz == sparse export of a fresh build(version=5, fixes=('mul',)), state-dict sha256 78075c1eb939a27af5b8b5abad7306f741bf1fe9a10b4a8c6cfc2cf6bd721 |
| `v5mul-v5c-readout-fetch-0of4` | PROVEN | 291.8 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-fetch-1of4` | PROVEN | 307.4 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-fetch-2of4` | PROVEN | 317.7 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-fetch-3of4` | PROVEN | 296.2 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-memory-0of4` | PROVEN | 285.8 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-memory-1of4` | PROVEN | 275.5 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-memory-2of4` | PROVEN | 280.4 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-readout-memory-3of4` | PROVEN | 285.4 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5c-selbank-00of16` | PROVEN | 106.8 | selector-bank positional margin min 0.7334 G^2 (need 0.0968) over N in [0,1048576), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-01of16` | PROVEN | 117.1 | selector-bank positional margin min 0.6817 G^2 (need 0.0968) over N in [1048576,2097152), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-02of16` | PROVEN | 112.0 | selector-bank positional margin min 0.6605 G^2 (need 0.0968) over N in [2097152,3145728), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-03of16` | PROVEN | 112.1 | selector-bank positional margin min 0.5890 G^2 (need 0.0968) over N in [3145728,4194304), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-04of16` | PROVEN | 112.1 | selector-bank positional margin min 0.5485 G^2 (need 0.0968) over N in [4194304,5242880), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-05of16` | PROVEN | 112.1 | selector-bank positional margin min 0.5485 G^2 (need 0.0968) over N in [5242880,6291456), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-06of16` | PROVEN | 127.3 | selector-bank positional margin min 0.4325 G^2 (need 0.0968) over N in [6291456,7340032), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-07of16` | PROVEN | 153.4 | selector-bank positional margin min 0.3838 G^2 (need 0.0968) over N in [7340032,8388608), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-08of16` | PROVEN | 148.1 | selector-bank positional margin min 0.3838 G^2 (need 0.0968) over N in [8388608,9437184), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-09of16` | PROVEN | 163.9 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [9437184,10485760), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-10of16` | PROVEN | 153.4 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [10485760,11534336), d in 0..68, competitors delta <= 104 |
| `v5mul-v5c-selbank-11of16` | PROVEN | 148.1 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [11534336,12582912), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-cif-c88fail` | PROVEN | 3197.4 | set corpus88 shard 0/1 (max_tokens 0, min_tokens 0, bounded KV True): 5 programs, 2770 emitted tokens, every token certified for every execution in F(A1-A8) wit |
| `v5mul-v5cc-cif-divgate` | PROVEN | 2054.4 | set divgate shard 0/1 (max_tokens 0, min_tokens 0, bounded KV True): 34 programs, 6089 emitted tokens, every token certified for every execution in F(A1-A8) wit |
| `v5mul-v5cc-cmp-enable` | PROVEN | 5.0 | NFLG (lane 746) of 33e904b6 is exactly 1 on rows with OPB[op] = MID[AX] = 1 (op in CMP_OPS) and exactly 0 (up to an A5 leak below SNAP) otherwise, in every fp32 |
| `v5mul-v5cc-memcam` | PROVEN | 5.2 | v5 memcam: live hit wins by >= 13230 nats and the zero sink by >= 13168 nats (need 29.1) at every query position < 2^24, every key age, every cache of <= 2^40 r |
| `v5mul-v5cc-mul-order-free` | PROVEN | 91.9 | every MUL accumulator of 33e904b6 (L8 enable, 528 L10 products, L11-L18 digit/carry banks: gate dot products, silu regimes, ON products, down rows, residual add |
| `v5mul-v5cc-npz-provenance` | PROVEN | 35.6 | v5c_mulcmp.sparse.npz == sparse export of a fresh build(version=5, fixes=('mul', 'cmp')), state-dict sha256 33e904b6a8b342632a25162512badefddd376c2db2f67ab6f47c |
| `v5mul-v5cc-readout-fetch-0of4` | PROVEN | 230.2 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-fetch-1of4` | PROVEN | 235.5 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-fetch-2of4` | PROVEN | 240.5 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-fetch-3of4` | PROVEN | 235.6 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-memory-0of4` | PROVEN | 235.6 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-memory-1of4` | PROVEN | 230.6 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-memory-2of4` | PROVEN | 210.1 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-readout-memory-3of4` | PROVEN | 210.1 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5cc-selbank-00of16` | PROVEN | 123.1 | selector-bank positional margin min 0.7334 G^2 (need 0.0968) over N in [0,1048576), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-01of16` | PROVEN | 122.9 | selector-bank positional margin min 0.6817 G^2 (need 0.0968) over N in [1048576,2097152), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-02of16` | PROVEN | 112.6 | selector-bank positional margin min 0.6605 G^2 (need 0.0968) over N in [2097152,3145728), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-03of16` | PROVEN | 117.9 | selector-bank positional margin min 0.5890 G^2 (need 0.0968) over N in [3145728,4194304), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-04of16` | PROVEN | 112.6 | selector-bank positional margin min 0.5485 G^2 (need 0.0968) over N in [4194304,5242880), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-05of16` | PROVEN | 107.3 | selector-bank positional margin min 0.5485 G^2 (need 0.0968) over N in [5242880,6291456), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-06of16` | PROVEN | 107.5 | selector-bank positional margin min 0.4325 G^2 (need 0.0968) over N in [6291456,7340032), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-07of16` | PROVEN | 107.3 | selector-bank positional margin min 0.3838 G^2 (need 0.0968) over N in [7340032,8388608), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-08of16` | PROVEN | 117.8 | selector-bank positional margin min 0.3838 G^2 (need 0.0968) over N in [8388608,9437184), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-09of16` | PROVEN | 117.8 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [9437184,10485760), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-10of16` | PROVEN | 117.8 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [10485760,11534336), d in 0..68, competitors delta <= 104 |
| `v5mul-v5cc-selbank-11of16` | PROVEN | 112.5 | selector-bank positional margin min 0.2796 G^2 (need 0.0968) over N in [11534336,12582912), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-l0g0-veto` | PROVEN | 5.0 | v5i L0 g0 veto: the veto changes only L0 g0 selector-lane keys of the in-class tokens; every live query of role heads 0..3 puts its design target >= 40926 nats  |
| `v5mul-v5i-memcam` | PROVEN | 5.2 | v5 memcam: live hit wins by >= 13230 nats and the zero sink by >= 13168 nats (need 29.1) at every query position < 2^24, every key age, every cache of <= 2^40 r |
| `v5mul-v5i-mul-order-free` | PROVEN | 96.6 | every MUL accumulator of 380633b4 (L8 enable, 528 L10 products, L11-L18 digit/carry banks: gate dot products, silu regimes, ON products, down rows, residual add |
| `v5mul-v5i-npz-provenance` | PROVEN | 45.7 | v5i_mul.sparse.npz == sparse export of a fresh build_io('neural', version=5) [signed, SELW 2,0.5,1,2, fixes=mul], state-dict sha256 380633b4ddbdf1b8f4768a9d3c18 |
| `v5mul-v5i-readout-fetch-0of4` | PROVEN | 295.7 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-fetch-1of4` | PROVEN | 300.8 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-fetch-2of4` | PROVEN | 290.8 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-fetch-3of4` | PROVEN | 285.5 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-memory-0of4` | PROVEN | 370.9 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-memory-1of4` | PROVEN | 354.8 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-memory-2of4` | PROVEN | 360.0 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-readout-memory-3of4` | PROVEN | 344.6 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5i-selbank-00of16` | PROVEN | 137.8 | selector-bank positional margin min 1.1389 G^2 (need 0.0968) over N in [0,1048576), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-01of16` | PROVEN | 137.6 | selector-bank positional margin min 1.0789 G^2 (need 0.0968) over N in [1048576,2097152), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-02of16` | PROVEN | 132.5 | selector-bank positional margin min 1.0445 G^2 (need 0.0968) over N in [2097152,3145728), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-03of16` | PROVEN | 147.6 | selector-bank positional margin min 0.9455 G^2 (need 0.0968) over N in [3145728,4194304), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-04of16` | PROVEN | 147.8 | selector-bank positional margin min 0.9083 G^2 (need 0.0968) over N in [4194304,5242880), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-05of16` | PROVEN | 147.6 | selector-bank positional margin min 0.9083 G^2 (need 0.0968) over N in [5242880,6291456), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-06of16` | PROVEN | 142.7 | selector-bank positional margin min 0.8740 G^2 (need 0.0968) over N in [6291456,7340032), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-07of16` | PROVEN | 147.8 | selector-bank positional margin min 0.7186 G^2 (need 0.0968) over N in [7340032,8388608), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-08of16` | PROVEN | 147.9 | selector-bank positional margin min 0.7186 G^2 (need 0.0968) over N in [8388608,9437184), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-09of16` | PROVEN | 147.8 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [9437184,10485760), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-10of16` | PROVEN | 147.7 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [10485760,11534336), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-11of16` | PROVEN | 147.6 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [11534336,12582912), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-12of16` | PROVEN | 152.8 | selector-bank positional margin min 0.5400 G^2 (need 0.0968) over N in [12582912,13631488), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-13of16` | PROVEN | 147.6 | selector-bank positional margin min 0.5400 G^2 (need 0.0968) over N in [13631488,14680064), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-14of16` | PROVEN | 147.8 | selector-bank positional margin min 0.1802 G^2 (need 0.0968) over N in [14680064,15728640), d in 0..68, competitors delta <= 104 |
| `v5mul-v5i-selbank-15of16` | PROVEN | 122.1 | selector-bank positional margin min 0.1802 G^2 (need 0.0968) over N in [15728640,16777216), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-cmp-enable` | PROVEN | 5.2 | NFLG (lane 746) of 7621d7b1 is exactly 1 on rows with OPB[op] = MID[AX] = 1 (op in CMP_OPS) and exactly 0 (up to an A5 leak below SNAP) otherwise, in every fp32 |
| `v5mul-v5ic-l0g0-veto` | PROVEN | 5.0 | v5i L0 g0 veto: the veto changes only L0 g0 selector-lane keys of the in-class tokens; every live query of role heads 0..3 puts its design target >= 40926 nats  |
| `v5mul-v5ic-memcam` | PROVEN | 5.0 | v5 memcam: live hit wins by >= 13230 nats and the zero sink by >= 13168 nats (need 29.1) at every query position < 2^24, every key age, every cache of <= 2^40 r |
| `v5mul-v5ic-mul-order-free` | PROVEN | 97.7 | every MUL accumulator of 7621d7b1 (L8 enable, 528 L10 products, L11-L18 digit/carry banks: gate dot products, silu regimes, ON products, down rows, residual add |
| `v5mul-v5ic-npz-provenance` | PROVEN | 46.3 | v5i_mulcmp.sparse.npz == sparse export of a fresh build_io('neural', version=5) [signed, SELW 2,0.5,1,2, fixes=mul,cmp], state-dict sha256 7621d7b1787d249b6ea6f |
| `v5mul-v5ic-readout-fetch-0of4` | PROVEN | 357.4 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-fetch-1of4` | PROVEN | 383.6 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-fetch-2of4` | PROVEN | 384.1 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-fetch-3of4` | PROVEN | 394.6 | fetch readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-memory-0of4` | PROVEN | 394.6 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [33,4194304); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-memory-1of4` | PROVEN | 386.0 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [4194304,8388608); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-memory-2of4` | PROVEN | 354.0 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [8388608,12582912); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-readout-memory-3of4` | PROVEN | 338.6 | memory readout E_real=4.53e-05 E_robust=0.000274 <= 0.001 for every N in [12582912,16777216); non-anchor rows <= -188.2 nats for every age <= 900,000 |
| `v5mul-v5ic-selbank-00of16` | PROVEN | 148.8 | selector-bank positional margin min 1.1389 G^2 (need 0.0968) over N in [0,1048576), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-01of16` | PROVEN | 153.8 | selector-bank positional margin min 1.0789 G^2 (need 0.0968) over N in [1048576,2097152), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-02of16` | PROVEN | 158.8 | selector-bank positional margin min 1.0445 G^2 (need 0.0968) over N in [2097152,3145728), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-03of16` | PROVEN | 164.1 | selector-bank positional margin min 0.9455 G^2 (need 0.0968) over N in [3145728,4194304), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-04of16` | PROVEN | 164.1 | selector-bank positional margin min 0.9083 G^2 (need 0.0968) over N in [4194304,5242880), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-05of16` | PROVEN | 159.0 | selector-bank positional margin min 0.9083 G^2 (need 0.0968) over N in [5242880,6291456), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-06of16` | PROVEN | 159.0 | selector-bank positional margin min 0.8740 G^2 (need 0.0968) over N in [6291456,7340032), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-07of16` | PROVEN | 153.8 | selector-bank positional margin min 0.7186 G^2 (need 0.0968) over N in [7340032,8388608), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-08of16` | PROVEN | 153.7 | selector-bank positional margin min 0.7186 G^2 (need 0.0968) over N in [8388608,9437184), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-09of16` | PROVEN | 148.5 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [9437184,10485760), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-10of16` | PROVEN | 270.7 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [10485760,11534336), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-11of16` | PROVEN | 270.8 | selector-bank positional margin min 0.6507 G^2 (need 0.0968) over N in [11534336,12582912), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-12of16` | PROVEN | 271.0 | selector-bank positional margin min 0.5400 G^2 (need 0.0968) over N in [12582912,13631488), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-13of16` | PROVEN | 260.8 | selector-bank positional margin min 0.5400 G^2 (need 0.0968) over N in [13631488,14680064), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-14of16` | PROVEN | 260.9 | selector-bank positional margin min 0.1802 G^2 (need 0.0968) over N in [14680064,15728640), d in 0..68, competitors delta <= 104 |
| `v5mul-v5ic-selbank-15of16` | PROVEN | 138.7 | selector-bank positional margin min 0.1802 G^2 (need 0.0968) over N in [15728640,16777216), d in 0..68, competitors delta <= 104 |

corpus88 short (<= 5,033 v5 tokens): 79 programs; PROVEN 67, not proven 7, pending 5
positions certified in PROVEN programs: 26702
   ('376', 'if_lt_1: 86 < 87', 387, 'INCONCLUSIVE', [111], -28337833.50411783, 179.5)
   ('700', 'rec_factorial_0: 0!', 878, 'INCONCLUSIVE', [356], -28080108.423161604, 790.1)
   ('701', 'rec_factorial_1: 0!', 878, 'INCONCLUSIVE', [356], -28080108.423161604, 785.1)
   ('675', 'func_min_0: min(13, 57)', 970, 'INCONCLUSIVE', [461], -28280747.821427092, 938.4)
   ('676', 'func_min_1: min(13, 68)', 970, 'INCONCLUSIVE', [461], -28152815.178878255, 913.0)
   ('725', 'rec_fib_0: fib(2)', 2229, 'INCONCLUSIVE', [846, 1511], -28081438.420798786, 2813.8)
   ('525', 'loop_pow2_0: 2^2', 2649, 'INCONCLUSIVE', [496, 1301], -28080965.790904418, 2776.9)
  pending: ['901', '476', '726', '775', '751']
