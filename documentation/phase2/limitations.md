# Phase 2: limitations

Research prototype. Not a medical device. Not evaluated for safety on people. Date: 2026-12-31.

## What the data cannot show

- **Silent speech is not separate from the cue.** In each data set a cue carries the word: an arrow, a voice or a written
  word. A score above chance can come from the cue.
- **Muscle and eye activity are not excluded.** Temporal electrodes alone are almost as good as the full decoder. Only
  ds003626 has eye and mouth-muscle channels.
- **One word order.** All 15 people in nm000174 had the same word order. Slow signal changes can look like a word effect.
- **Unknown order.** The release of nm000113 does not give the time order of the cues. Our check found no word blocks, but
  the check is weak.
- **No test on a different day.** ds003626 has three sessions on one day. nm000174 does not give the time between sessions.
- **Healthy adults only.** A person with a speech disability can have different brain signals. These results do not
  transfer to them.

## What the analysis cannot show

- With 10 or 15 people, only true scores of about 57 to 61 % are likely to be significant after correction.
- We made 14 planned comparisons and many exploratory comparisons. Some small p-values will occur by chance.
- ds003626 was also in phase 1. It is not new data for this project.
- Participants in public data had few trials: 40 to 100 cues for each person. Selection from many configurations then finds
  noise. The validation scores near 70 % show this.
- Evidence accumulation had only 2 to 4 real observations for each decision, and a decoder at chance.
- Bad channels and blinks are flagged, not removed.
- 36 wrong spoken words in the game are not marked in the release, so they stay in the data.

## What the software cannot show

- The application replays recordings. It is not live decoding. It was not connected to an EEG amplifier.
- The neurofeedback software ran only with artificial signals. It gives no evidence about people.
- Nobody listened to the speech output.
- The certainty values of the decoder do not mean that a word is correct.

## Process

- AI agents wrote the plan, the code and the text, and an AI agent did the audit. They can have the same blind spots.
- Plan, amendments and corrections are in `plan.md`. The first ds003626 scores were 13 s older than the commit of
  amendment 1. The amendment is about nm000174.
- nm000174 has the licence CC-BY-NC-ND. Do not publish its signals, or models trained on it, without legal advice.
