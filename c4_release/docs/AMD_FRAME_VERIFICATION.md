# Causal verification on AMD

*[draft, AI-written, pending review]*

Run from `c4_release` on a Linux x86-64 machine with one free gfx942 GPU. The measured setup used a MI325X, ROCm 7.2, Python 3.12, ROCm PyTorch 2.12, NumPy 2.3, GCC/G++, hipcc, ninja, 24 logical CPUs, 64 GiB of RAM and 8 GiB of shared memory. The build uses the HIPify interface in this PyTorch version. The first build can take several minutes. Select a device allocated to you.

```bash
export HIP_VISIBLE_DEVICES=0
python -m unittest analysis.doom_netspeed.test_verify_one
python -m analysis.doom_netspeed.verify_one --out timed-f
python -m analysis.doom_netspeed.verify_one --image e --hz 0 --out unpaced-e
```

Use a fresh output directory every time. The default run starts at boot and verifies 1,100 frames of walk_7 at 35 Hz. There is no future checkpoint, timeline split or persistent pair. The native drafter proposes tokens within each frame. Its next frame waits for an acknowledgement from the host after GPU verification. Hash folding can finish asynchronously. By default the tool reads previously pending keyboard data before queuing the newly released batch.

## Fresh input for a remote window

On the verifier, add `--fresh-input` (or set `LLMVM_FRESH_INPUT=1`) with `--push`, `--stdin` or `--sample`. The remote command passed to `play.py --remote` can run the following from the verifier's checkout.

```bash
python -m analysis.doom_netspeed.verify_one --image sl3 --frames 1100 --push --view --fresh-input --out fresh
```

The drafter stops just before answering the keyboard READ. The verifier finishes checking all tokens through the printed frame, then samples input and supplies the same batch to both tools. The verifier still checks the READ and its answer. The readiness clock stops at the accepted picture. The token offset includes the subsequent READ, as it does in the reference replay.

The input log keeps its batch indices. Replay a fresh capture with `--keys fresh/input.bin --fresh-input` on the same image and frame count. The rule changes the token stream. The report records `fresh_input`, and `input_effect` reads it automatically. Older reports default to the original rule. For `--view`, use a current bridge, which understands both the original `LLMVMFRM` and fresh `LLMVMFR1` headers. Each carries the cumulative count of input lines that could have affected that picture, even if earlier pictures were dropped from the view.

## Input selected during verification

```bash
python -m analysis.doom_netspeed.respond python -m analysis.doom_netspeed.verify_one --stdin --frames 180 --out sampled
```

The separate responder selects new event batches only after the corresponding request arrives. To use another producer, invoke the verifier directly with `--stdin`. Request lines on stderr contain a JSON object with a one-based `request` number. Answer each with a newline-terminated hex string of event pairs (00 for press or 01 for release, then the one-byte code). Send a blank line for an empty batch. The host adds the terminator. The initial batch is empty. An N-frame run asks for N−1 responses. The last response can still be pending when the run ends.

The verifier writes the received batches in the existing binary format to `input.bin`. After GPU execution it checks every frame against a separate CPU execution of those batches. This is a headless test. It measures the transport and compute path through verified frame availability. It excludes monitor scanout and hardware keyboard latency.

## Nonblocking input from another machine

Replace `--stdin` with `--sample` when a network round trip is longer than the frame budget. The responder must send one line per prompt in order. At each boundary the verifier polls the pipe, preserves any incomplete line, merges complete replies in order and supplies an empty batch if none arrived. The recording contains exactly the batches used. The responder can be outside the GPU machine if its command forwards standard input and stderr without buffering.

Check `replies_sampled`, `in_flight` and `request_to_sample_p99_ms`. Late replies can span several frames, and replies still in transit at shutdown are excluded. Frame throughput alone does not measure input responsiveness.

## Interpreting a run

Use `verified.json` after a successful exit. A raw `result.json` alone does not indicate that the CPU replay or comparisons passed. Full default runs check the reference frame hashes, network fingerprint and complete token digest against the earlier continuous AMD runs. The stream boundaries differ from the segmented runs in the original report.

* `first_ready_s` includes runtime setup and boot from the start of the command's main function. A cold extension build may dominate it.
* `service_p99_ms` measures the previous batch release to current frame readiness. Timing uses the monotonic clock.
* `missed` counts frames ready after their scheduled time, anchored at frame zero. `worst_late_ms` includes any accumulated delay. FPS after the first frame includes pacing waits. Set `--hz 0` for throughput.
* In stdin mode `input_wait_p99_ms` measures request through receipt of a batch. A remote producer's latency may exceed a full frame budget. Inspect `frames_verified` for per-frame times.

## Serial probe

For a short no-drafter probe use `python -m analysis.doom_netspeed.serial_latency gpu` with the original verifier's single-worker arguments, a prepared frame-zero checkpoint, and no `--pipe`. The seed can be ingested in large chunks. Each timed prediction consumes only the previous token. The probe checks the sample after timing and stops at a tool or halt boundary. The reported feed, commit and readback times are host elapsed times. They can include asynchronous device work from earlier calls. This is a microbenchmark, not a complete serial frame run.

## Timing independent inputs

```bash
python -m analysis.doom_netspeed.push_probe python -m analysis.doom_netspeed.verify_one --push --effects --frames 360 --out pushed
```

The producer starts when it receives the first frame notification. It sends a randomized event line every 150 ms, independently of frame requests. Keep stdin open until the process completes. Each nonblocking poll consumes complete lines in order. Several lines can form one batch. The two cumulative acknowledgements on stderr have different meanings.

* `sampled` indicates how many lines the verifier has accepted through frame k.
* `verified_after` is sent on reaching frame k+2 by default or k+1 with fresh input. It measures progress through the input pipeline. It does not establish that the frame changed.

The probe reports elapsed time from each send to each acknowledgement on the producer's clock. This includes both network directions when using a remote launcher. Check missing counts before interpreting percentiles. An event near shutdown may never reach the second acknowledgement.

With `--effects`, after the independent CPU check, the process repeats the reference with one nonempty batch omitted at a time, retaining every other input. It reports the first different frame hash within six frames of sampling. The time is from sampling to that frame's readiness in the original run, measured entirely on the verification host. `effect.json` separates batches with no change in the window from those with insufficient frames left. To use a different window on an existing run, run `python -m analysis.doom_netspeed.input_effect pushed --window 10`. The extra CPU work is outside the measured frame interval.

## 50,000 frame test

The fixed fp32 input table has 2,097,151 rows. Image f reaches the last row at frame 2,554 (zero based). This experiment checks one continuous CPU execution against three GPU segments. It preserves the original trace and uses the loader's empty batch after the last recorded input. The simulation keeps running. No further inputs are generated.

The first reference command below runs without any resets. The other produces seeds in a separate pass. Each seed drops consumed input bytes, moves the outstanding read to the start of the input area and resets the stub's read cursor. The original state is restored before the reference proceeds. The GPU starts at boot for the first segment. The next two segments use those seeds, including one CPU step to initialize the verifier. Each segment has its own token stream digest. There is no published digest for the whole 50,000 frames.

Run with a fresh output directory. The two CPU passes can run concurrently with GPU verification if spare CPU cores are available. Finish the seed pass through each boundary before starting its corresponding GPU segment. Use only locally generated checkpoints and prefix caches.

```bash
D=analysis.doom_netspeed
python -m "$D.long_reference" long50 --frames 50000 --seeds
python -m "$D.long_reference" long50 --frames 26000 --seeds 2000 26000
python -m "$D.long_segment" long50 0 2000
python -m "$D.long_segment" long50 2000 26000
python -m "$D.long_segment" long50 26000 50000
python -m "$D.long_report" long50 part-0-2000 part-2000-26000 part-26000-50000
```

Use verified-50000.json for the final result. The report requires every GPU segment to pass token verification and compares each frame's index, hash and step offset to the uninterrupted CPU run. It checks the first 1,100 frame hashes against the supplied record. Within-segment timing excludes the two transitions. The first-ready to last-release figure includes the transitions and excludes initial boot. The paced target is 35 Hz. Timing and scheduling depend on the CPU load from concurrent reference generation.

## Other images, replayed key logs, long single sessions

*[draft — AI-written, pending review]* `verify_one` also takes the long-session images `sl2` / `sl3` (`analysis/doom_session_length`) and the programs `brick`, `chip8`, `mzoom` (`analysis/doom_generality`). These have no default key log and no published stream digest: give `--keys FILE` and, to compare during the run, `--want` with the frame list of a CPU replay of the same log. Without `--want` the replay runs after the GPU run, as in the live input modes. A `--want` list that names its image or its key log (`session_reference` writes both hashes) is refused when they are not the run's; `verified.json` records the hashes of the key log and of the list. The list itself is trusted to be a CPU replay: make it with `session_reference`, and keep it with the result. Up to 70,000 frames; `e` and `f` keep their 1,100-frame limit.

```bash
D=analysis.doom_netspeed; K=analysis/doom_session_length/keys_god_70000.bin
python -m "$D.session_reference" --image sl3 --keys "$K" --frames 63000 --out ref-sl3.json
python -m "$D.verify_one" --image sl3 --keys "$K" --want ref-sl3.json --frames 63000 --out sl3-63000
python -m "$D.verify_one" --image sl3 --keys "$K" --want ref-sl3.json --frames 63000 --hz 0 --out sl3-63000-unpaced
```

Every run starts at boot and is one context: no seed, and no checkpoint is written or loaded at any point (`checkpoints: 0`). `step_offsets_equal` counts the frames detected at the same step as in the replay. `service_ms` and `late_ms` give percentiles next to the p99 figures. `--prefix-cache FILE` takes the boot fast path (the program prefix from a cache made on first use); `NS16_MAX_MERGE=65536` in the environment lets the level load's large reads ride inside chunks (`analysis/doom_boot_realtime/NOTES.md`). `--chunk` sets the chunk size in tokens.
