# Roadmap

Planned work for this repository. Each entry has a status, owned work and acceptance. Each entry keeps the pinned output lines and the pinned evidence-chain root unchanged.

## Device records, number cells, diagnostics and measurement controls (2026-12-01)

Based on recent research. Existing priorities do not change. No entry claims a performance number. The determinism claim of this repository names CPU, GPU, TPU and NPU. A substrate with no run record has the state UNVERIFIED. One changed output byte fails a check.

### Device records beside the evidence root (2026-12-01)

Status: Proposed; implementation and validation pending.

Owned work: a record for each substrate in the status table of `README.md` and in `METHODOLOGY.md`. The substrates are CPU on x86-64, CPU on AArch64, GPU, TPU and NPU. The table shows CPU records for x86-64 and AArch64 today and "Not measured" for GPU. A record holds the substrate, the driver, the compiler version and the root that the run printed. The root is the one in `results/expected.json`. No path exists in this repository that runs the program on a GPU, a TPU or an NPU. The shared library of the program comes from the MLIR backend and runs on the CPU. A device record needs a build of the program, or of its kernels, for that substrate. Until a record exists, the row has the state UNVERIFIED. A hash that a CPU computed never carries the name of a device. The hypothesis H3 of `METHODOLOGY.md` and its table of hardware targets gain TPU and NPU rows with the same state.

Acceptance: the status table shows one state for each of the five substrates. A record with a root that differs from the pinned root turns the row red. A planted wrong root in a test record turns the check red. A substrate with no record shows UNVERIFIED and never a pass.

### Evidence root as a regression control for number cells and function versions (2026-12-01)

Status: Proposed; implementation and validation pending.

Owned work: the program `src/bitnet.mind`, the oracle `reference/bitnet_ref.py`, the pinned file `results/expected.json` and the harness `tools/determinism.py`. The program shifts values that can be negative right after each fixed-point multiply. It takes a remainder one time, on a value that is not negative. So the pinned root guards the right shift of negative values today. It does not guard the remainder of a negative value. The entry adds a small set of integer cells as a separate pinned list. The cells cover shift counts, remainder of negative operands, division edges and the result of the most negative value divided by minus one. The set follows the section "One normative table of integer, conversion and evaluation-order results (2026-12-01)" of the compiler roadmap (2026-12-01). The oracle computes each cell with no shared code. The harness pins the cell lines beside the root. When the standard library ships more than one version of its SHA-256 function, the harness runs the program with each version. It requires one root. The section "Float fusion policy and bit-equal function versions (2026-12-01)" of the compiler roadmap (2026-12-01) describes those versions. The pinned root and the output lines do not change. If a compiler change moves the root, the control turns red. The compiler is then the part to change. The cell vectors go to the compiler repository as an outside regression set.

Acceptance: the oracle and the compiled program print the same cell lines. A planted change of one cell result turns the check red. Each version of the SHA-256 function gives the same root. The same root appears on CPU, GPU, TPU and NPU where a run record exists.

### Governance check on the diagnostic code field (2026-12-01)

Status: Proposed; implementation and validation pending.

Owned work: the function `check_governance` of `tools/determinism.py`. It looks for the code `determinism::nondeterministic_in_deterministic` as text in the joined standard output and standard error of the compiler. The same text match decides the control run of the unannotated copy. A text match also finds a code that a message only quotes. The compiler roadmap plans diagnostics as structured data (section "Trap site records and structured diagnostics (2026-12-01)", 2026-12-01). Each diagnostic has a code, a span, a reason class and one hint. The compiler that the CI pins already prints diagnostics as JSON with a code field, with the flag `--diagnostic-format json`. The first slice reads the code field of that output and no longer reads the text. The reason class comes later, with the compiler section. The pinned compiler already has an optional help field. The governance diagnostic leaves it empty and states its hint in the message. The report labels the check "code field" when it reads that output, and "text match" otherwise. With a compiler that offers neither form, the check fails. It never passes by default.

Acceptance: the refusal test passes when the code field of a diagnostic equals the governance code. A planted diagnostic that quotes the code in its message and has another code in its code field fails the check. The unannotated control passes only when no diagnostic has the governance code in its code field. The report states which form the check used.

### Overhead method on the measurement controls (2026-12-01)

Status: Proposed; implementation and validation pending.

Owned work: the measurement plan of `METHODOLOGY.md` for the hypotheses H1 and H2. The plan uses the shared measurement controls of the compiler roadmap (section "Measurement controls for performance gates (2026-12-01)", 2026-12-01). A control row runs one image against itself, and its interval must contain 1.00. Each image runs in several placements with interleaved runs. Each row records the page mode and the start-address alignment of each array. The harness discards warm-up runs. The gate reads the best time and the worst peak memory, with the payload bytes beside it. The paired ratio of each pair is the gate. The paired t-test stays as a reported column and is never a second gate. Each mean or percentile names its statistic in its label. Each number carries its label (smoke, provisional or gated), its host, its trials and its interval. The first check builds the program with and without the `#[deterministic]` annotations and compares the image bytes. Equal bytes mean that the annotation adds no run-time work. Timing runs then serve as the control of that result. Each configuration under test differs from the next by one mechanism only. No overhead run exists today.

Acceptance: a control of one image against itself gives an interval that contains 1.00. A planted slow-down fails the gate. No overhead claim comes from a run with a failed control. Each reported number shows its label, host, trials and interval.
