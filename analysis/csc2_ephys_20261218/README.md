# CSC2 electrophysiology timing review

20 December 2026 · [Active foraging](../../config_files/csc2/af_ephys_20261218.json) · [RSVP](../../config_files/csc2/ephys_rsvp_fixation.json) · [Pi launcher](../../config_files/interface/rpi_launch_config.json)

**Both tasks now show each image for 250 ms.** The new replay pool makes same-image comparisons feasible. The primary remaining differences are recent stimulus history, eye movements, reward timing and the order of blocks. Start with the first active offer (S1) and its RSVP repeats, and analyze the second offer (S2) separately.

| Current timing | Simulated result at 60 Hz | Analysis implication |
|---|---|---|
| Active image gap | At least 300 ms from S1 offset to S2 onset. The 150 ms interstimulus hold and 150 ms minimum second dot both count. | Onset spacing was 550 ms with early fixation and 733 ms with fixation accepted 320 ms after each dot. Measure each gap from the logged flips. |
| Active go cue | A random delay of 150, 300 or 450 ms after S2 offset gives 400, 550 or 700 ms from S2 onset. | A 500 ms S2 window includes 100 ms after go on the shortest trials. Use the recorded `choice_delay_s` and actual `choice_start` to define pre-go data. |
| RSVP | 250 ms of image and 250 ms of grey give 500 ms between onsets. The uninterrupted 500-item stream takes 250 s including the final gap. | Even the shortest active gap is 50 ms longer. Separate acquisition images and flag nearby pump events. |

**Visual responses.** Start with onset-aligned 80–150 and 150–230 ms windows, then refine them using independent recordings from the target area. These windows reflect variability in [V4 latency](https://pmc.ncbi.nlm.nih.gov/articles/PMC7311726/) and later [IT shape discrimination](https://pmc.ncbi.nlm.nih.gov/articles/PMC2695646/). Match shape, color and luminance, retinal position, time since saccade, repetition history and nearby rewards. Include block order in the analysis. Replays follow active exposures, so familiarity can contribute to a context difference.

**Decision activity.** Align to `option_2_on` for the first opportunity to compare both offers, as motivated by [Ballesta et al.](https://www.nature.com/articles/s41467-022-32199-y). Inspect 100–250 ms and 250–350 ms separately. The latter can contain offset and memory-dot responses. For later windows, report which delays still contribute. Analyze go and touch separately, controlling for gaze, offered values and reach distance. Random delay helps separate S2 from go, but the tone and release cue still coincide.

**Replay accounting.** The [experiment manager](../../interface/experiment_manager.py) adds one shape, color and luminance triple for every logged active onset, including repeats and shortened exposures. The [RSVP sampler](../../bin/foraging_replay.py) reserves a shuffled pool entry with probability 0.5 per newly prepared item while entries remain. Other draws are uniform. Interrupted replays return for retry. Only completed replay rows consume entries at block close. With 240 entries and 500 uninterrupted items, the expected number replayed is **238.87**, with an **82.62%** chance of replaying all 240. This counts exposures, including duplicates. Check `is_re_presentation` and `re_presentation_index` against the block's saved pool, then verify both exposures independently using event and gaze records.

**Gaze and display checks.** Active foraging now monitors fixation through each image and omits the central cross. With 300 px gaze radii and 225 px touch boxes, valid option pairs must exceed 450 px separation (twice the touch-box width). In 100,000 simulated placements on the 1600 × 2560 rig, neither center ever fell inside the other circle, but the circles still overlapped in **28.16%** of pairs. Check actual gaze displacement and retinal error given [gaze sensitivity in IT](https://www.nature.com/articles/s41593-024-01631-5). In RSVP, tolerated blinks overlapping the image invalidated that attempt while preserving the fixation bout. A blink confined to the gap left the image valid. Reject poorly sampled epochs independently of task completion.

**Image identity.** A separate headless check used the real SVG renderer and both configurations' image settings. With seed 20261220, 240 uniformly sampled source images included 238 distinct triples. In a stream of 500 RSVP items, all 240 reserved replays matched their source pixel arrays exactly. This check isolates rendering. It does not test the active frequency map, display output or retinal alignment.

Run `python -m analysis.csc2_ephys_20261218.validate` from the project root. The [validator](validate.py) uses simulated display flips, controlled gaze, the documented rig dimensions and Yuri's reward map. It tests all three delays, active gaze loss, RSVP blink handling and sampled positions. Actual display and neural timing remain unverified. Record the launcher's BCM 16 sync edges on the neural clock, check drift and measure optical delays at the center and active locations with a photodiode.

---

<details>
<summary>Historical review and timing plot from 19 December 2026</summary>

The following review describes the earlier `yuri_af_ephys_20261218.json` and 100 ms RSVP design. The recommendations, source line references and plot below refer to that earlier revision.

## Yuri · 19 December 2026

**Keep the active 250 ms images and 150 ms dot intervals for a pilot.** They leave room for early visual responses and a second-offer comparison before the go cue. The fixed 200 ms choice delay limits conclusions about late decision activity. **I would change the comparison design before collecting data intended to isolate an effect of task context.** Current RSVP is useful for rapid tuning estimates. Its stimulus history, retinal input, reward timing and image sample differ systematically from active foraging.

This assessment assumes macaque spiking data and uses V4, inferotemporal cortex (IT) and orbitofrontal cortex (OFC) as reference points. The recording area and measured latencies were unavailable. All times below are software predictions or simulated flips. No matching December block logs, photodiode traces or neural data were available locally. Neither task configuration was changed.

| Pilot setting | Current | Proposed | What this buys |
|---|---|---|---|
| Active `duration` and `isi` | 0.25 and 0.15 s | Keep both | Two distinct visual epochs with a gap of at least 300 ms at 60 Hz |
| Active `choice_delay` | 0.20 s | Keep for early activity, use 0.30 s for a 500 ms pre-go analysis | A 300 ms delay gives 550 ms from second onset to go. Jitter across trials if late timing is central. |
| Comparison RSVP `duration` and `iti` | 0.10 and 0.10 s | 0.25 and 0.30 s | Same exposure and minimum onset spacing. Actual active gaps vary with gaze. |
| Comparison sample | Independent draws | Repeated shared images with identical luminance | Directly test the same image across tasks after matching gaze and recent stimulus history. |

![Simulated timing aligned to the second active offer and to a mid-stream RSVP image](timing.png)

## What the subject sees

At 60 Hz, 100, 150, 200 and 250 ms are exactly 6, 9, 12 and 15 refreshes. The [scheduler](../../bin/frame_timing.py) rounds each visual interval separately at the measured rate. The table uses a continuous hold and times from the first dot, after self-initiation and a 100 ms required touch hold.

| Active event | Earliest nominal time | If fixation is accepted 320 ms after each dot |
|---|---:|---:|
| First dot | 0 ms | 0 ms |
| First image (S1) | 150–400 ms | 333–583 ms |
| S1 returns to a dot | 400 ms | 583 ms |
| Second dot appears alongside it | 550 ms | 733 ms |
| Second image (S2) | 700–950 ms | 1,067–1,317 ms |
| Go and dot-only response window | 1,150 ms | 1,517 ms |

The [sequential presenter](../../bin/utils.py#L3224-L3335) uses `isi` both after S1 and before S2. **The minimum offset-to-onset gap is 300 ms and minimum stimulus onset asynchrony (SOA) is 550 ms.** The 100 ms gaze dwell runs during the dot period. A later acceptance delays the image. The [2 s timeout](../../bin/utils.py#L3029-L3063) limits first entry into each required circle. A brief entry can remove the deadline even if dwell takes much longer. A lapse in the required touch hold can also prolong or abort a phase. Use actual on/off events for every exposure.

[Go](../../bin/utils.py#L3465-L3501) occurs nominally 450 ms after S2 onset. The held cue disappears, the cross changes from white to black, a [50 ms tone](../../bin/choice_tone.py) is requested, and touch selection opens for up to 2 s. At the choice-clear flip, the [outcome interval](../../task/active_foraging_timing.py) is 260 ms for zero, one or two pulses on non-timeout trials (80 + 100 + 80 ms maximum train). A level-0 choice instead incurs 6 s of timeout. Both are followed by 750 ms ITI. The first reward pulse has zero programmed delay, so separate touch, display clear, pump edges and prior outcome in analyses. Check for carryover after long timeouts.

[RSVP](../../task/rsvp.py#L432-L471) requires 200 ms of fixation once per bout. It then alternates 100 ms of image and 100 ms of grey with a cross, giving 200 ms between onsets. Its `iti` is the image gap. A 30 ms pump pulse is requested at acquisition and can overlap image one. Later pulses are requested at intervals of 1.0–1.5 s. Separate first images and identify nearby rewards by time, including events with an empty trial number.

## Which neural comparisons are defensible?

| Question | Recommended starting analysis |
|---|---|
| What visual features are encoded? | With 250 ms images in both tasks, estimate onset-aligned responses in 80–150 and 150–230 ms windows, separately for S1 and S2. Start with S1 to reduce two-offer comparison effects. Inspect finer time courses and select final windows on independent data from the recorded population. Include image identity or feature terms, luminance, retinal position, previous stimulus and time since saccade. |
| What if RSVP stays at 100/100 ms? | Test cross-context generalization of early feature tuning. An 80–120 ms sensitivity analysis can probe fast units but may miss IT shape selectivity. Inspect time-resolved decoding through 200 ms with stimulus history controls. Avoid interpreting later rate or latency differences as a pure context effect. A −100 to 0 ms baseline can contain the preceding RSVP offset response or active dot and eye-movement activity. Check results with and without baseline subtraction. |
| When is a comparison possible? | Align to `option_2_on`. Examine 100–250 and 250–400 ms separately. The latter is sensitive to offset and memory-dot responses. Test whether the other offer's value or choice predicts activity beyond current visual features, gaze and reach geometry. Estimate S1 value and retention separately. A choice may be anticipated from an extreme S1. |
| What does reaction time measure? | `choice_start` to `option_touch` includes response execution. Successful hand release is not timestamped separately. Analyze go-aligned and touch-aligned activity separately. A 500 ms S2-aligned average would already include 50 ms after go. |

**Why these windows are provisional.** [Zamarashkina et al. (2020)](https://pmc.ncbi.nlm.nih.gov/articles/PMC7311726/) found median V4 onset and offset latencies of 75.5 and 84 ms, with considerable variability. For illustration, adding 84 ms to the two image durations places the median offset-related change near +184 ms in current RSVP and +334 ms in active foraging. These are estimates from another task. [McMahon and Olson (2009)](https://pmc.ncbi.nlm.nih.gov/articles/PMC2695646/) estimated discriminative latencies of 117 ms for color and 154 ms for shape in 30 IT neurons selective for both. Shortening active images to 100 ms would put much of that discrimination after physical offset.

[De Baene et al. (2007)](https://doi.org/10.1152/jn.00741.2006) found useful IT tuning with rapid presentations, along with rate and stimulus-distribution effects. [Mirpour and Esteky (2009)](https://pubmed.ncbi.nlm.nih.gov/19571189/) found that duration effects depended on baseline state. [McKee et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/25429147/) compared task effects using the same stimuli. The practical distinction is between transferring a feature decoder across contexts and attributing a firing-rate difference to context alone.

**Decision timing.** [Ballesta et al. (2022)](https://www.nature.com/articles/s41467-022-32199-y) found selective disruption of value comparison during the second offer. [Shi et al. (2022)](https://pmc.ncbi.nlm.nih.gov/articles/PMC8741155/) analyzed distinct 500 ms offer epochs with later go cues. In this task, S2 offset and go always follow onset at the same lags on normally timed trials. A freely estimated go response can look exactly like a delayed response to S2. Simply adding regressors cannot resolve that ambiguity. See [Ehinger and Dimigen (2019)](https://pmc.ncbi.nlm.nih.gov/articles/PMC6815663/) for the general overlap problem in event-aligned models.

If late deliberation is central, pilot randomized delays of **300, 450 and 600 ms after S2 offset**, balanced across offer conditions. Each delay was verified separately in simulation. Go followed S2 onset by 550, 700 and 850 ms respectively. Randomization would require trial-level scheduling and logging. The existing scalar setting can extend the observation window while retaining predictability. Neither change separates the simultaneous go events or prevents advance motor planning.

## What to change first

### 1. Match the images

Both tasks share 180 × 180 px rendering, the grey background and 36 shapes × 36 colors × 11 luminances. [RSVP samples uniformly](../../task/rsvp.py#L84-L98). [Active sampling](../../task/active_foraging.py#L517-L555) is weighted and [references](../../bin/foraging_references.py) replace S1 on 8% of attempts.

For 120 completed choices and 324 independent RSVP draws, only **5.39 of 240 active exposures** are expected to have any exact match, counting each active exposure once. The calculation is `240 × [1 − (1 − 1/14256)^324]`. Ignoring luminance gives 53.11, with a potential luminance confound.

Use a repeated, balanced shared subset or replay the 240 actually shown triples in shuffled order with 84 repeat/control slots. Replay requires a stimulus-list path in the task and a plan to replace invalid presentations. Counterbalance with prespecified sets across sessions to control familiarity and the launcher's fixed AF–RSVP–AF–RSVP–video order.

### 2. Check retinal exposure

Active uses a 350 px radius before each image and [stops the gate upon acceptance](../../bin/utils.py#L3062-L3063), potentially before onset. RSVP uses 300 px throughout. Both radii exceed the 90 px image half-width. RSVP stays at screen center while active locations vary across the screen.

With the [placement sampler](../../bin/afc_geometry.py#L176-L205) and documented 1600 × 2560 participant view, **60.0%** of 100,000 simulated pairs had overlapping acceptance circles and **12.0%** put the first center inside the second circle. These are geometric possibilities. A saccade is never guaranteed.

Check gaze displacement and require several valid, distinct samples spanning fixation through the selected response window. Compare matched retinal offsets and saccade histories in degrees after calibration. Pilot a common radius near 90 px only if accuracy supports it, or enforce center separation greater than twice the working radius.

Active also retains dots, the held cue and a white central cross drawn over the scene. RSVP shows a black cross beneath the image. Flag cross overlap and compare local scene transitions. [Xiao et al. (2024)](https://www.nature.com/articles/s41593-024-01631-5) showed gaze dependence through IT. [Ferro et al. (2024)](https://www.nature.com/articles/s41467-024-50214-2) linked gaze to OFC offer encoding.

### 3. Match the exposure and measure the gap

In a comparison RSVP block, set `duration` to **0.25** and `iti` to **0.30** seconds. This matches the active minimum at 60 Hz. Use measured S1-off to S2-on intervals to refine the gap distribution. Those intervals may depend on S1 value or gaze. A fixed 300 ms gap leaves that variation unresolved.

For the strongest context inference, replay the same dot sequence, positions, gaze requirements and observed timing while removing choice. This requires task changes.

At 324 items, the uninterrupted stream grows from **64.8 to 178.2 s** and the expected number of periodic reward opportunities grows about 2.75-fold. For a similar time budget, 118 items take 64.9 s. Recheck reward burden, fixation breaks and usable repetitions. [Baruni et al. (2015)](https://pubmed.ncbi.nlm.nih.gov/26479590/) found reward modulation in V4, so excluding pump transients alone cannot equate reward expectation.

## Checks before interpreting the first recording

- **Clock and display.** The source JSONs disable sync and specify lowercase `test`, which has no active subject-map entry. The [manager](../../interface/experiment_manager.py#L437-L463) injects the chosen subject, available calibration and launcher sync settings. Verify Yuri, calibration and BCM 16 sync in the saved block configs. Check the logs for any live edits. Record sync edges on the neural clock and fit offset and drift to `sync_signal_on/off`. Check residuals and missing edges. Measure photon onset and offset with a photodiode at the center and representative active positions. Flag nearby `sync_bar_flip` events. A software flip or network arrival alone cannot establish photon time.
- **Events.** Use `event_log.tsv` realized `task_time_ns` and block plus trial identity. Pair each `option_N_on` with its actual off and behavior columns indexed by `N−1`. Exclude unrevealed options, aborted or shortened displays, and inspect frame errors, SOA, S2-to-go and go-to-touch distributions. Check timing and exclusions by condition. Keep valid visual exposures from unchosen or incomplete trials separately to assess selection bias.
- **Eye data.** A simulated 125 ms blink beginning at RSVP onset still produced five completed trials and zero missed transitions. A 250 ms blink extended the first SOA to 283 ms, also with zero misses. With the [default 150 ms freshness budget](../../bin/eye_tracking.py#L42-L48), a single valid AF sample followed by silence also passed the [100 ms dwell](../../bin/eye_tracking.py#L750-L777). Verify inherited settings, empirical sample gaps and calibration drift. Reject blink, loss and poorly sampled epochs independently of completion. Automatic offset updates occur per accepted active dot versus once per RSVP acquisition. Eye CSV task time is UART receipt and camera time has its own clock. Estimate lag before assigning saccade times.
- **Decision model.** Reconstruct both offered levels from [Yuri's reward map](../../task/resources/csc2/reward_space_TY.csv), indexed by `36 × shape + color`. Reward level is determined by the shape–color pair, and level 0 carries a timeout. Fit subjective values from held-out behavior or use categorical levels. A saturated identity model cannot independently estimate the same image's assigned value. Compare the same current image across other-offer values, balance order and spatial side, and control for previous outcome, movement distance and reference status. Under planned sampling, about 33 of 120 fully viewed attempts are ties and 31 base pairs have zero S2 probability. Check realized counts and choice variability before fitting interactions. Pool across stable blocks with held-out blocks or sessions for evaluation.

## Historical validation

The original script exercised the presentation logic using a mocked 60 Hz display, controlled AF fixation acceptance and simulated RSVP gaze. It checked reference-adjusted probabilities against the sampler's expected marginals. Geometry used seed 20261218. Reward counts averaged across reference permutations before behavioral selection. Match counts assumed independent, uniformly sampled RSVP images with no stimulus-dependent interruptions. The tests below passed on the earlier working tree (307 tests). They did not exercise physical display, camera or recording hardware.

```sh
python -m unittest tests.test_active_foraging_fixation tests.test_active_foraging_task \
  tests.test_active_foraging_timing tests.test_rsvp tests.test_afc_geometry \
  tests.test_frame_timing tests.test_dot_fixation tests.test_automatic_recalibration \
  tests.test_foraging_frequency tests.test_foraging_references tests.test_fixation_reward \
  tests.test_sync_bar tests.test_sync_display
```

</details>
