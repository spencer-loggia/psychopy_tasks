# Offline decoding for task-aligned sync

In `csc2_pipeline/synchronization/processor.py`, branch on `sync_protocol.transition_mode == "task_events"`. The task writes this field only when sync is enabled and `sync_override` is true. Keep the current matching path for recordings without the field. The start and end words still use protocol v1, the same 34 bits and payload fields, and the existing lifecycle bounds.

## Match packet identity before the body

The current processor checks whole-train ambiguity before validating packets. A regular RSVP run can match almost as well when shifted by an item. In a 500-item simulation the matcher reported 1,016 matches with a 1,008-match runner-up, even though each complete framing packet matched uniquely. 

1. Search for complete header and footer candidates using `match_codeword`, the task's **recorded** packet holds, and the target's recording bounds. Use both packets when they agree on order, polarity and clock mapping. A footer carries the date, so several blocks can have the same footer.
2. Keep one-packet recovery for a recording with a clipped, missing or incomplete mate. Require unique evidence for the surviving packet and check its alignment against the remaining train. For a short noisy packet, try a nominal-rate seed alongside the fitted packet slope. Reject incompatible packet placements and competing fits that assign the same task edge to different observed edges.
3. Seed the existing monotone matcher with the packet-derived offset, slope and polarity. Validate that the final matches retain the exact packet correspondences. Keep the existing minimum correspondence and overlap checks, including edges outside the packets. Use those matches to fit the clock or display map as before.
4. These changes should apply regardless of task identity / context

## Preserve observed timing

- Keep every recorded transition, including idle inversions, both edge directions and unmatched observations. Join labeled task edges using the transition number. RSVP continues from the latest phase, so either edge direction can mark an onset or clear. Use the recorded phases and original `task_time_ns`, preserving gaps and irregular timing.
- For active foraging, include ITI inversions as ordinary alignment anchors. They share the same numbered edge stream as trial markers and have no task-event label. A standalone inversion may be deferred near the next cue. Use the realized edge sequence rather than assuming a pulse count per ITI.
- Keep the electrical and optical timestamps separate. Use recorded photodiode edges as display anchors and retain the current measurement uncertainty and interpolation coverage. Preserve camera frame brackets. A missed camera edge or an unobserved interval must retain its existing uncertainty.
- Test a periodic stream with both packets, header only and footer only. Add dropped or extra edges, inverted polarity, known drift, repeated same-date footers and clipped recording bounds. Check exact edge correspondences and that unresolved identity stays unresolved. Run the existing legacy regressions unchanged.

## Tight timing is important. 
Keep this codebase clean, simple, and modular. 
Do not make changes that will make it harder to recover timing. 
Ensure we can recover from frame drops and somewhat nonlinear clock drift. We can't always assume a linear map between clocks.
