# Limitations

Research prototype. Not a medical device. Not evaluated for safety on people.

## What the dataset cannot show

- **Speech and direction cannot be separated.** The words are up, down, left and right, and each was always cued by a
  triangle pointing that way. A model could use the memory of the triangle, attention to a side, or imagined movement.
  No analysis of these recordings alone can rule that out.
- **Ten people, one day each.** Only fairly consistent effects can be detected. "A held-out session" means later the
  same day, not another day.
- **Healthy adults silently saying words on command.** Nothing here applies directly to people who have lost speech.
- **Four known words at known times.** This is not open vocabulary, and the start of each trial is given to the model.
- **Task order never changes** (spoken, inner, visualized), so differences between tasks are mixed with time.
- **Repeated word orders.** Participants 05 and 09 had identical word orders in all 15 runs, 04 and 06 in 7 runs. A
  sensitivity analysis covers this.
- **Some labels rest on judgement.** The dataset authors changed the task of 40 trials after a participant's report and
  inferred the word in 5 trials.
- **Nobody can check that a participant really said the word silently.**

## What the analysis cannot show

- **Eyes.** On average, horizontal eye signals followed the cue slightly. Controls test this, but eye signals also
  spread into the EEG channels, and a control at chance does not prove that gaze had no influence.
- **Muscles.** Mouth electrodes cover one muscle on one side. Tongue, jaw and throat activity was not measured. The
  spoken-word scores probably contain muscle and eye activity and are not evidence of decoding from the brain.
- **The filter spreads the cue in time.** About 20 % of a constant cue response remains at 1.5 s and 3 % at 2.5 s, in a
  calculation. Only the 2.5-3.5 s window is nearly free of it, and that window holds just 1 s of data.
- **Baselines only.** Published default settings, no search for better ones. A chance result means that these models did
  not show an effect in these data, not that inner speech cannot be decoded.
- **Few training trials** within one person, and validation sets as small as 20 trials.
- **Electrode positions** are a template, not measured on each head.
- **The plan was amended** twelve times before the inner-speech runs and once after (exploratory checks). All changes are dated in `methodology.md`.
- **The replay demo is not a live system.** It plays a recording, knows when each trial starts, and its causal filter
  delays slow components by up to about 0.15 s. No claim about live use follows from it.

## What the hardware design cannot show

Nothing has been built, simulated in SPICE, or measured. Passing ERC, DRC and netlist checks means that the files agree
with each other and with the rules, not that the circuit works or is safe.

- **Safety is not established.** The worst fault the resistors cover (the supply chip shorts and takes the ADC with it)
  is calculated at 47 uA, against a 50 uA figure taken from an excerpt of the 2005 edition of IEC 60601-1. The current
  edition was not checked. Battery voltage touching electrode-side copper would give 87 uA; only spacing on the board
  prevents that. A shorted electrode resistor together with a failed ADC would give 263 uA and is not covered. No
  compliance with any standard is claimed.
- **Start-up margin.** If the negative supply never starts, the calculated voltage on the ADC's negative supply pin is
  +0.18 V against a limit of +0.2 V, and may exceed it in the cold. This is the first thing to measure.
- **Firmware does not exist.** It must block the 24 uA lead-off setting.
- **Unknown noise in practice.** The 0.48 uV figure is calculated and leaves out the electrodes. Supply ripple, radio
  interference and mains pickup are not modelled.
- **It differs from the dataset**: 8 electrodes instead of 128, one earlobe as reference instead of both. A model
  trained on the dataset would have to be retrained or re-referenced.
- **Before any build**: footprints, part rotations, switch direction and battery polarity need checking by hand.

## What was not reviewed by a person

An AI agent that did not make the work audited it. No engineer, neuroscientist, statistician or ethics board has seen
it. Recording from people, including oneself, needs adult supervision, ethics approval, consent and a safety review.
