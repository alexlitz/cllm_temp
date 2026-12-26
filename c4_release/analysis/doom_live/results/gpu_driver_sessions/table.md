# session_report.py on the GPU driver's real live sessions (wave15-live-input, /dev/shm/llmvm_live/w15, 2026-12-24; loaded machine, not speed measurements)

*[draft — AI-written, pending review]*

| session | role, lead | key source | frames | fps whole | excl. 1 s | 30 s windows first / last / worst | frame time p50 / p95 / p99 / max ms | 1 % low | gaps >100 / >250 / >1000 ms (largest) | latency to frame k (the driver's definition) p50 / p95 / p99 / max ms (n) | latency by frames.tsv p50 / p95 / p99 / max ms | driver's summary.json: fps, latency p50 / max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b2 | solo, 1 | poisson:250:1 | 572 | 28.729 | 29.242 | 28.73 / 28.73 / 28.73 | 32.3 / 48.6 / 52.9 / 113.4 | 15.0 | 1 / 0 / 0 (113) | 125.7 / 20304.7 / 22784.2 / 23351.0 (192) | 182.5 / 20353.1 / 22832.6 / 23399.4 | 28.729, 125.7 / 23351.0 |
| c1_l1 | solo, 1 | poisson:250:1 | 463 | 23.380 | 23.662 | 23.38 / 23.38 / 23.38 | 42.8 / 53.5 / 61.9 / 131.4 | 12.6 | 1 / 0 / 0 (131) | 108.2 / 142.7 / 209.6 / 283.3 (80) | 154.0 / 192.5 / 260.4 / 334.2 | 23.38, 108.2 / 283.3 |
| c1_l2 | solo, 2 | poisson:250:1 | 409 | 20.531 | 20.676 | 20.53 / 20.53 / 20.53 | 49.1 / 63.7 / 70.4 / 132.4 | 11.5 | 1 / 0 / 0 (132) | 177.6 / 224.4 / 228.4 / 236.1 (79) | 225.8 / 280.7 / 283.4 / 284.8 | 20.531, 177.6 / 236.1 |
| c1_l3 | solo, 3 | poisson:250:1 | 322 | 19.487 | 24.893 | 19.49 / 19.49 / 19.49 | 40.3 / 54.4 / 72.4 / 3571.0 | 1.1 | 1 / 1 / 1 (3571) | 201.8 / 284.4 / 3751.3 / 3751.3 (51) | 245.0 / 335.4 / 3802.2 / 3802.2 | 19.487, 201.8 / 3751.3 |
| m1_e_p1000_l1 | solo, 1 | poisson:1000:1 | 1454 | 24.260 | 24.367 | 22.30 / 26.23 / 22.30 | 38.9 / 53.3 / 59.8 / 125.5 | 13.4 | 2 / 0 / 0 (125) | 110.1 / 150.0 / 169.6 / 206.7 (57) | 163.4 / 202.6 / 220.0 / 256.5 | 24.26, 110.1 / 206.7 |
| m1_e_p1000_l2 | solo, 2 | poisson:1000:1 | 1271 | 21.217 | 21.256 | 21.90 / 20.55 / 20.55 | 44.6 / 75.3 / 94.6 / 131.8 | 9.6 | 7 / 0 / 0 (132) | 179.6 / 269.3 / 287.8 / 332.7 (57) | 225.9 / 345.2 / 377.4 / 413.9 | 21.217, 179.6 / 332.7 |
| m1_e_p1000_l3 | solo, 3 | poisson:1000:1 | 1750 | 29.204 | 29.379 | 29.17 / 29.26 / 29.17 | 31.5 / 50.4 / 55.3 / 127.6 | 13.9 | 3 / 0 / 0 (128) | 189.5 / 228.2 / 246.5 / 268.8 (57) | 232.7 / 282.9 / 301.2 / 317.1 | 29.204, 189.5 / 268.8 |
| m1_e_p250_l1 | solo, 1 | poisson:250:1 | 1478 | 24.676 | 24.748 | 23.80 / 25.59 / 23.80 | 38.2 / 54.9 / 64.6 / 119.8 | 12.9 | 2 / 0 / 0 (120) | 97.5 / 145.3 / 173.2 / 180.5 (250) | 137.3 / 202.0 / 231.7 / 234.7 | 24.676, 97.7 / 180.5 |
| m1_e_p250_l2 | solo, 2 | poisson:250:1 | 1513 | 25.252 | 25.352 | 25.47 / 25.06 / 25.06 | 37.8 / 51.1 / 59.5 / 123.8 | 13.0 | 1 / 0 / 0 (124) | 137.5 / 190.5 / 221.0 / 238.0 (250) | 175.7 / 240.2 / 271.1 / 285.9 | 25.252, 138.0 / 238.0 |
| m1_e_p250_l3 | solo, 3 | poisson:250:1 | 1561 | 26.053 | 26.169 | 26.33 / 25.78 / 25.78 | 37.3 / 55.3 / 60.8 / 123.0 | 13.9 | 2 / 0 / 0 (123) | 177.8 / 253.4 / 292.8 / 326.8 (250) | 215.9 / 307.7 / 354.3 / 389.7 | 26.053, 178.4 / 326.8 |
| m1_f_p1000_l1 | solo, 1 | poisson:1000:1 | 1804 | 30.118 | 30.276 | 30.10 / 30.15 / 30.10 | 29.9 / 47.1 / 48.5 / 118.0 | 18.4 | 1 / 0 / 0 (118) | 90.0 / 132.6 / 137.2 / 142.4 (57) | 131.1 / 176.2 / 184.4 / 190.8 | 30.118, 90.0 / 142.4 |
| m1_f_p1000_l2 | solo, 2 | poisson:1000:1 | 1802 | 30.075 | 30.217 | 30.67 / 29.49 / 29.49 | 29.9 / 45.4 / 53.6 / 113.1 | 15.4 | 2 / 0 / 0 (113) | 126.0 / 171.6 / 172.3 / 173.9 (57) | 165.3 / 215.8 / 222.8 / 281.1 | 30.075, 126.0 / 173.9 |
| m1_f_p1000_l3 | solo, 3 | poisson:1000:1 | 1777 | 29.662 | 29.826 | 29.27 / 30.08 / 29.27 | 32.4 / 46.8 / 50.1 / 129.0 | 15.1 | 1 / 0 / 0 (129) | 155.5 / 215.3 / 222.3 / 245.9 (57) | 193.8 / 260.7 / 263.9 / 291.7 | 29.662, 155.5 / 245.9 |
| m1_f_p250_l1 | solo, 1 | poisson:250:1 | 1502 | 25.067 | 25.157 | 26.67 / 23.49 / 23.49 | 40.6 / 53.5 / 68.7 / 115.0 | 12.0 | 1 / 0 / 0 (115) | 100.2 / 144.4 / 184.3 / 201.5 (250) | 143.3 / 194.8 / 266.9 / 284.1 | 25.067, 100.3 / 201.5 |
| m1_f_p250_l2 | solo, 2 | poisson:250:1 | 1690 | 28.201 | 28.310 | 28.20 / 28.23 / 28.20 | 32.1 / 49.4 / 55.4 / 126.5 | 15.9 | 1 / 0 / 0 (127) | 120.8 / 187.3 / 206.0 / 245.5 (250) | 153.4 / 240.4 / 261.7 / 283.0 | 28.201, 121.0 / 245.5 |
| m1_f_p250_l3 | solo, 3 | poisson:250:1 | 1694 | 28.264 | 28.340 | 28.83 / 27.73 / 27.73 | 35.6 / 44.4 / 48.6 / 123.5 | 14.4 | 1 / 0 / 0 (123) | 168.1 / 211.1 / 248.2 / 268.3 (250) | 208.3 / 254.5 / 286.3 / 305.8 | 28.264, 168.9 / 268.3 |
| t1 | follower, 0 | poisson:250:1 | 478 | 15.965 | 15.883 | 15.97 / 15.97 / 15.97 | 62.4 / 86.4 / 113.6 / 265.0 | 5.8 | 11 / 1 / 0 (265) | 1886.2 / 3331.1 / 3443.2 / 3493.7 (124) | 1950.8 / 3396.6 / 3517.6 / 3559.9 | 15.965, 1886.2 / 3493.7 |
| t4 | follower, 0 | poisson:250:1 | 334 | 11.094 | 11.141 | 11.10 / 11.10 / 11.10 | 88.4 / 132.7 / 165.3 / 200.3 | 5.5 | 112 / 0 / 0 (200) | 201.8 / 354.9 / 418.6 / 426.6 (124) | 301.9 / 494.2 / 531.1 / 550.0 | 11.094, 201.8 / 426.6 |
| tb1 | solo, 1 | bot:1 | 459 | 23.038 | 23.491 | 23.04 / 23.04 / 23.04 | 41.0 / 62.7 / 76.3 / 142.6 | 10.4 | 1 / 0 / 0 (143) | 124.0 / 208.2 / 237.5 / 239.3 (177) | 167.5 / 275.2 / 288.3 / 312.9 | 23.038, 124.0 / 239.3 |

Differences from the interface text found in every one of these directories (`interface_differences` of each report):

- no keys.json: no front-end wrote keys in this session (the keys came from a source inside the driver)
- frames.tsv starts at k = 1, not 0 (frame 0 is the seed of the GPU driver's start checkpoint)
- frames.tsv row k carries the event_t of batch k - 1 (votes {'1': 96}); the interface reads row k's event_t as the newest event frame k shows. By frames.tsv an event of batch k is shown by frame k + 1; the driver's summary.json counts its latency to the verification of frame k. The two differ by 1 frame(s): p50 167.5 ms by frames.tsv, 124.0 ms to frame k
- key_commit "keys" lists the key names of the batch's EVENTS (with "types" 0 = down / 1 = up, "times", "srcs"), not the held set; a reader that wants the held set must replay the events
- events.jsonl also holds key_event records (one per event, with its source) and session_end; readers must skip unknown events
- key names outside the interface's list: [',']
- frames/ holds 0 raw frames of 459 rows (a bounded window, or cleaned after the session)
- summary.json has no measured.sustained (the front-end's reconciliation line is computed from frames.tsv instead)
