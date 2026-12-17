# Overthink Brake

**Can one AI tell when another has finished thinking?** On GMI Cloud, NVIDIA Nemotron 3.5 Decision reads a reasoning model’s latest work and chooses an answer or “not yet.”

[**Play the demo**](https://overthink-brake.vercel.app/) · [Compare strategies](https://overthink-brake.vercel.app/#compare) · [Results](#results) · [Verify offline](#verify-offline) · [Host the demo](#host-the-demo)

No sign-in, API key or installation needed. For offline use, select **Download raw file** on [demo/index.html](demo/index.html) and open it in a browser.

[![Replay of question 9594 showing both paths arriving at the correct answer E](demo/preview.png)](https://overthink-brake.vercel.app/)

## A 30-second tour

1. Press **Play run**. In [physics question 9594](runs/full/MiMo-V2.6-Flash/9594.json), MiMo eventually answered E after 20,164 thinking tokens. At about 6,088 tokens, [Nemotron already picked E](runs/full/brake/MiMo-V2.6-Flash/9594.json) with 90.36% probability. Both answers match the key. This is an unusually large saving.
2. Step through the decisions with the arrows beside the timeline. In the opening example, E goes from 36.4% on check five to 90.4% on check six. Open **What Nemotron saw** to inspect the problem, options and reasoning prefix. The bars show the leading option, “not yet” and all remaining options combined. The clock and check latency come from the recordings.
3. Select **Results** for all 200 questions. Try other thresholds, download the per-question CSV, then **Replay a mistake** to see a stop that cost a correct answer.

The two sides replay **one recorded stream**. We made real Nemotron requests against prefixes of that stream afterwards. The player shows selected excerpts from the recorded reasoning as their timestamps arrive. The counters interpolate between recorded samples. We did not cancel a live request or measure a reduction in a provider invoice.

## Challenge Nemotron

Select **Challenge** to play three questions separate from the seven replays. At each checkpoint, read the excerpt or expand the same 2,500 characters Nemotron saw. Select an answer and apply the brake, or let MiMo keep thinking. Waiting past the final checkpoint accepts MiMo’s final answer.

Correct answers win, with fewer estimated thinking tokens breaking a tie. A human stop is charged at the same recorded reply time as a model stop at that checkpoint. Reading time does not count. The score is local to this page and has no effect on benchmark results. This is an informal game with selected examples.

## Results

The [rule fixed before testing](data/preregistered.json) used a 90% threshold. The test set contains [100 math and 100 physics questions](data/full_questions.json) from [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro), test split, seed 20261219. We excluded the 20 pilot questions.

| Across 200 questions | MiMo alone | With Nemotron | Difference |
|---|---:|---:|---:|
| Correct | 186 | 188 | +2 |
| Thinking tokens | 289,404 | 182,851 | −36.8% |
| Summed thinking time | 7,272 s | 4,506 s | −38.0% |
| Estimated thinking + check cost | $0.0810 | $0.0641 | −20.9% |

**Sensitivity check.** Eleven runs reported more than the 8,000 completion tokens requested. They account for 84.4% of the estimated thinking tokens saved. On the remaining 189 questions, estimated thinking fell 15.8% and estimated cost fell 6.3%. [See the accounting checks](#accounting-and-limits).

**21 early stops changed three answers.** In [8011](runs/full/MiMo-V2.6-Flash/8011.json) and [10304](runs/full/MiMo-V2.6-Flash/10304.json), MiMo returned no answer and Nemotron picked the correct one. [9965](runs/full/MiMo-V2.6-Flash/9965.json) stayed incorrect. These two recoveries do not establish a general accuracy improvement.

**Low effort.** In a separate run MiMo’s own low-effort setting used 38.3% fewer thinking tokens and got 184 right. Two long runs did not recur. Applying the brake to those low-effort traces saved a further 17.9% of thinking tokens but only 0.2% of estimated cost. It reduced correct answers to 183. In [9229](runs/full/brake/MiMo-V2.6-Flash-low/9229.json), Nemotron chose B before MiMo reached the correct A.

## Can a simple rule do as well?

These are exploratory replays on the same 200 questions. The rules were added after the main experiment. All figures compare with the recorded standard run. A missing answer counts as incorrect. Losses count originally correct answers that became wrong or blank.

| Rule | Correct | Losses | Thinking saved | Estimated cost saved |
|---|---:|---:|---:|---:|
| Original MiMo | 186 | 0 | 0% | 0% |
| Cut at 7,248 tokens | 181 | 5 | 36.8% | 36.8% |
| Same cutoff plus answer extraction | 186 | 2 | 36.8% | 36.8% |
| Latest option mention | 184 | 4 | 47.8% | 47.8% |
| Repeated option | 185 | 2 | 27.4% | 27.4% |
| Explicit answer phrase | 187 | 2 | 33.8% | 33.8% |
| Nemotron at 90% | 188 | 0 | 36.8% | 20.9% |

**Only three questions separate the explicit rule and Nemotron on correctness.** On 9974 the phrase “could it be that the answer is B” triggered the rule while MiMo was still questioning B. MiMo eventually gave the correct H. Nemotron also preserved A on 9229. On 8109, the rule picked the correct E while Nemotron kept MiMo’s wrong F. A one-answer advantage is weak evidence. In the separate low-effort replay the explicit rule scored 184 with 15.7% estimated savings, ahead of Nemotron at 183 and 0.2%.

**Cutoffs.** We truncate reasoning at estimated token positions. A hard cut leaves a blank if reasoning is still in progress. Extraction instead returns the latest recognized option from the available prefix, if any. Shorter runs keep their final answers. We also tried 512, 1,024, 2,048, 4,096 and 8,192 tokens. The additional 7,248 cutoff matches aggregate thinking use without using labels (182,846 versus 182,851 tokens). This is a hindsight comparison. A fresh API request with a smaller generation limit could behave differently.

**Text rules.** At the same checkpoints as Nemotron, look back 2,500 characters for the latest explicit cue such as “answer is B” or “choose B”. The broader rule also accepts “option B” and “(B)”. The repeat rule requires the same latest mention in two consecutive, nonoverlapping 2,000-character blocks observed at those checkpoints. Local matching has no API charge. We exclude local compute costs for every method.

Run `python3 scripts/analyze_baselines.py` for both sets of results and `python3 scripts/test_baselines.py` for boundary tests. [Replay code](scripts/analyze_baselines.py) · [Full grid and per-question predictions](runs/full/baselines.json)

## Can we skip most Nemotron checks?

**Exploratory result.** A local rule scans the latest 2,500 characters for an option mention at each scheduled checkpoint. If it finds one, Nemotron decides which answer to take or whether to keep thinking. The regex alone never stops the hybrid. We kept the original 90% threshold.

| Standard effort, 200 questions | Correct | Decision checks | Thinking saved | Estimated cost saved |
|---|---:|---:|---:|---:|
| Nemotron alone | 188 | 139 | 36.8% | 20.9% |
| Explicit phrase + Nemotron | 188 | 31 | 27.4% | 24.1% |
| Option mention + Nemotron | 188 | 54 | 34.7% | 29.0% |
| Repeated option + Nemotron | 187 | 17 | 15.4% | 13.7% |

The option-mention hybrid skipped 85 of 139 checks (61.2%) and returned the same answers as Nemotron alone on all 200 questions. It stopped later only on 8937, using 6,172 extra thinking tokens. Check inputs fell from 257,192 to 91,806 tokens. Estimated cost fell from $0.06406 to $0.05752, about 10.2% cheaper than Nemotron alone. The explicit phrase rule by itself was still cheaper, with one fewer correct answer.

On low effort, the same hybrid used 36 checks instead of 95 and saved 11.2% versus 0.2% for Nemotron alone. Both scored 183 and made the same mistake on 9229. The explicit phrase rule alone scored 184 and saved 15.7%.

These are simulated call counts on cached replies, with no new requests. We tested three gates and a stricter version of each requiring agreement on the letter. We chose the option-mention result after comparing them on these same questions. It needs independent validation.

Run `python3 scripts/analyze_baselines.py` then `python3 scripts/analyze_hybrid.py`. Run `python3 -m unittest discover -s scripts` for offline checks. [Code](scripts/analyze_hybrid.py) · [All variants and individual predictions](runs/full/hybrid.json). In the JSON, `calls` counts decisions and `checks` counts decision input tokens.

## What Nemotron decides

- **Thinker** — `XiaomiMiMo/MiMo-V2.6-Flash` on GMI Cloud. [Record the streamed reasoning and timing](scripts/run_thinker.py).
- **Decision model** — `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16` on GMI Cloud. [Ask one choice question](scripts/run_brake.py) with the problem, options and most recent 2,500 characters of reasoning. Which option has MiMo settled on, A through J, or is it still working?
- **Rule** — Record checks every 1,000 characters. For the primary result, use only 4,000, 6,000, 8,000 and so on, excluding the end. Take the first answer option with probability ≥ 0.90. Otherwise retain MiMo’s final answer. That probability describes agreement with MiMo’s reasoning, not correctness.
- **Exploration** — The 70%, 80% and 95% comparisons were examined after testing. They change the aggregate comparison only. The seven replays and CSV always use 90%.

## Accounting and limits

**Scoring correction.** We now parse the original answer text on every run. Archived `final_letter` and `correct` fields remain unchanged for provenance. The old parser missed boxed A on standard 8525 and Markdown A on low 10235. It chose an earlier A over boxed F on low 9673. This adds one correct answer to both standard scores and two to both low scores. The questions, prompts, checkpoints and thresholds are unchanged.

**Token correction.** We now charge all reasoning chunks received by the decision reply, including the rest of the triggering chunk. This adds 599 estimated tokens to the primary replay. A decision that arrives at or after the last reasoning chunk incurs its check cost but cannot change the answer. The local rules pay for the entire chunk containing the match. An API token budget is approximated by a proportional character cutoff.

| Standard sample | Questions | Correct before → after | Thinking saved | Estimated cost saved |
|---|---:|---:|---:|---:|
| All runs | 200 | 186 → 188 | 36.8% | 20.9% |
| Within requested completion limit | 189 | 182 → 183 | 15.8% | 6.3% |
| Normal finish only | 195 | 186 → 186 | 33.0% | 18.5% |
| Finish reason present | 197 | 186 → 187 | 32.3% | 17.1% |
| Excluding duplicated text on 9745 | 199 | 186 → 188 | 39.0% | 25.1% |
| Provider reasoning count available | 43 | 41 → 42 | 28.2% | 16.3% |

Subsets overlap and were examined after the run. They show sensitivity to accounting assumptions and which questions are included. The complete sample is the primary comparison. The [analysis JSON](runs/full/analysis.json) includes both effort levels under `accounting`.

- [Analysis code](scripts/analyze_pilot.py) estimates reasoning tokens for 157 standard and 148 low runs using the reasoning share of completion characters when usage is missing or zero despite reasoning text. Partial counts are prorated by characters. The measurements cannot account for unreceived tokens or provider-side cancellation delay.
- We retain reported usage without clipping it. Eleven standard and four low completions exceeded the requested maximum for unknown reasons. Standard 8011, 8847 and 9965 ended after about ten minutes with no finish reason. On 9745, reasoning and content are identical in both efforts. We allocate half the reported 32,000 completion tokens to reasoning by character share. The actual split is unknown.
- The list-price calculation excludes account discounts and prices thinking at $0.28 per million tokens and the selected checks at $0.05 per million input tokens (257,192 check tokens). It excludes the original prompt, final answer and extra exploratory checks. Actual experiment spend differs.
- Two checks on question 8937 failed after its stop. The five longest runs contain 38.4% of the thinking tokens. One trial per question leaves substantial uncertainty about future savings.

## Run the streaming brake

[The Python implementation](scripts/stream_brake.py) defaults to offline replay. No key is needed for these commands.

```sh
python3 scripts/stream_brake.py
python3 scripts/stream_brake.py --question 9974 --all-checks
python3 -m unittest discover -s scripts
```

The first command feeds recorded MiMo chunks through the hybrid filter. For 9594, the saved decision at character 14,000 selects E after five checks. The second command bypasses the filter. For 9974, Nemotron selects H at character 4,000. Much later, at 12,000 characters, the explicit text rule mistakes a question about B for a conclusion. Select **Compare** in the demo to see this example.

- `stop_char` is the checkpoint sent to the decision model. `received_chars` includes any extra text received before interruption. A null stop means the original stream finished or no check triggered.
- Offline mode waits for each cached decision to make the result reproducible. With the check cap raised for testing, both modes matched the reference answers, check counts and stop points across all 200 standard traces.
- **Optional paid mode** requires `--live` and GMI_API_KEY in the environment. This sends one MiMo request and up to eight decision requests by default. Set `--max-checks N` to change the cap. This limits requests, not dollars. No automatic retries.
- In live mode a worker checks the latest reasoning while MiMo streams. Busy checkpoints are skipped. A qualifying decision shuts down the client socket. Once answer text arrives, late decisions are ignored. A failed check leaves the stream running. The worker may take time to finish an outstanding request.
- Tests exercise the recorded streams, an interrupted local socket and a mocked HTTP connection. **Live GMI cancellation and billing remain unverified.** The browser demo never makes inference requests.

## Release contents

This repository is a standalone snapshot. The [experiment settings](data/preregistered.json) are the original local record. The release commit dates the snapshot only. The [pilot question list](data/pilot_questions.json) lets readers check the split. The pilot traces, account diagnostics and development history are omitted.

The full recordings include 200 standard and 200 low-effort completions, their timestamps, prompts, reasoning text and matching decision records. [Start with the summary](runs/full/analysis.json) or follow the offline commands below to rebuild the comparisons and demo. No credentials are required to reproduce the analysis.

## Verify offline

Python 3.9+ with the standard library is sufficient. From the repository root, run

```sh
python3 scripts/analyze_full.py
python3 scripts/build_demo.py
```

The first command recomputes the results from [saved runs](runs/full/). The second regenerates the standalone page from [the template](demo/template.html), recorded cases and [saved analysis](runs/full/analysis.json). To refresh the saved analysis before rebuilding, use

```sh
python3 scripts/analyze_full.py --json runs/full/analysis.json
python3 scripts/analyze_baselines.py
python3 scripts/analyze_hybrid.py
python3 scripts/build_demo.py
```

The CSV contains question ID, stop check index in the recorded sequence, early-stop flag, brake answer, original answer, gold answer and both thinking-token counts. Blank answers indicate no parsed letter. Additional columns track estimated counts, usage above the requested limit, duplicated text, finish reason, check inputs and character positions at the checkpoint and reply.

<details>
<summary>Optional new GMI requests (paid)</summary>

The demo and verification above never call GMI. To collect a small independent example, supply GMI_API_KEY in your environment using a secret manager. Keep it out of browser code and version control. This example sends one thinker request, then one decision request per recorded checkpoint. The number of checks depends on response length. Review your budget before running.

```sh
python3 scripts/run_thinker.py --questions data/full_questions.json --limit 1 --out-root runs/example
python3 scripts/run_brake.py --questions data/full_questions.json --traces runs/example/MiMo-V2.6-Flash --out-root runs/example --mode choice --every 1000 --window 2500
```

These write separate traces. The offline full-run analyzer reads the original runs/full directory. For the low-effort variant the thinker accepts `--tag low --extra '{"reasoning_effort":"low"}'`.

</details>

The demo bundles [IBM Plex Sans](demo/ibm-plex-sans.woff2) under the [SIL Open Font License](demo/OFL.txt). The builder embeds both the font and its license in the page.

## Host the demo

Publish **only `demo/index.html`** as the root index of a static site. All styles, scripts and replay data are embedded. No backend, environment variables, third-party scripts or network calls are required. The host must allow inline styles and scripts.

To prepare a folder for a static host or a separate GitHub Pages repository, run

```sh
mkdir -p dist
cp demo/index.html dist/index.html
python3 -m http.server 8080 --bind 127.0.0.1 --directory dist
```

Preview at [localhost](http://127.0.0.1:8080/). Upload the contents of `dist/` to your host. If it accepts ZIP uploads, run `zip -j overthink-brake.zip dist/index.html` in another terminal. The archive needs only the root index file.

Share the site root for the opening replay, or append a fragment for a specific case.

| Fragment | Recorded example |
|---|---|
| `#challenge` | Play three rounds against recorded decisions |
| `#run-9594` | Correct answer kept |
| `#run-8011` | Timeout recovery |
| `#run-9285` | Gravitational redshift |
| `#run-8109` | Both wrong |
| `#run-9229` | Right to wrong at low effort |
| `#run-8836` | No intervention |
| `#results` | Threshold explorer and CSV |
| `#run-9974` | A question mistaken for an answer |
| `#compare` | Why a text rule can fail |
| `#hybrid` | Compare decision checks and savings |
| `#method` | Method and limitations |
