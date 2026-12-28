<!-- One topic per pull request. Read CONTRIBUTING.md first. Where a section does not fit, write "not applicable" and why. -->

## What and why, in your own words

<!-- What was wrong or slow, how you noticed, and what is different now for someone who runs the engine. Link the issue. -->

## How it works

<!-- A few sentences. If AI wrote a good part of it, say so here. That is fine, as long as you can explain it. -->

## Evidence

<!-- Commands and their real output. Keep the rows your change needs. -->

| Check | Command | Result |
| --- | --- | --- |
| Parity | | largest absolute and relative error; widths tested |
| Microbenchmark | | before, after, GB/s |
| End to end (ABBA: old, new, new, old) | | all four runs, tokens/s and ms per window |
| Quality | | greedy output identical, or the quality suite |
| CPU or Python tests | | |

**Conditions:** card and target, memory clock and any overclock, driver, HIP SDK, OS, old and new commit.

## Not tested

<!-- What you could not run, and what could still break. "Nothing" is rarely true. -->

## Checklist

- [ ] I understand this change and can answer questions about it.
- [ ] I ran the checks above myself, and the output is real.
- [ ] CHANGELOG.md has a line for it, and EXPERIMENTS.md has what I tried that did not work.
- [ ] It does one thing, and I searched for existing work on it.
- [ ] It replaces the old path instead of adding a second one, and no test was weakened.
- [ ] Ported work names its authors and its license allows it.
