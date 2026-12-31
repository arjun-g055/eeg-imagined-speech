Research prototype. Not a medical device.

Limits for all figures: each data set has a cue that carries the word, so no score shows silent speech by itself. In nm000113 the time order of the cues is unknown, so slow drift is not excluded (plan, amendment 2). In nm000174 all people had one word order (plan, amendment 1).

**arms.png** The five arms, two-word decoding on held-out data. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance. `cross_subject` on nm000174 is not evidence for decoding: all people there had one word order (plan, amendment 1).

**participants.png** Arm `stability`, each participant. Open orange circles: inner cross-validation score of the chosen configuration. Blue dots: its score on held-out data. The grey line is the optimism of the selection. Dashed line: chance, 50 %.

**pairs.png** Each word pair in each participant: broad band, all electrodes. Top: mean inner score, from training data only. Bottom: score on held-out data. Grey is chance (50 %).

**electrodes.png** Top: how often arm `stability` chose each electrode, in the outer folds that chose 4, 8 or 16 electrodes. Bottom: activation pattern (Haufe et al.) of broad-band LDA on all electrodes, for the most common `fixed` pair: the within-word correlation of each electrode with the decoder output, mean over people. Red: more power goes with the second word. ds_inner: 25 of 30 choices used 4, 8 or 16 electrodes, 4 people in the pattern; bcic: 59 of 75 choices used 4, 8 or 16 electrodes, 15 people in the pattern; agu_trad: 59 of 75 choices used 4, 8 or 16 electrodes, 15 people in the pattern; agu_game: 64 of 75 choices used 4, 8 or 16 electrodes, 15 people in the pattern. These maps describe the decoder. They do not show the source of the signal.

**electrode_count.png** Electrode count, broad band, mean of all word pairs. Electrodes are ranked on training data. Bands: 95 % bootstrap interval. Dashed line: chance, 50 %.

**bands.png** Frequency band, all electrodes, mean of all word pairs, held-out data. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance.

**learning.png** Learning curve on held-out data; 10 random draws of cue groups at each size below the largest. The choice of words, band and electrodes used all training cue groups, so only the decoder sees less data. Dashed line: chance, 50 %.

**confusion.png** All words, band-power LDA (five bands, all electrodes), held-out trials of all participants. Each row adds to 100 %.

**decoders.png** Six decoders on the same folds. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance. Networks: mean of three seeds. Chance is 50 % in the top row; it is 25 % or 20 % in the bottom row.

**ablation.png** Ablation of the stability score: one term (SD, calibration cost, electrode count) removed at a time; `mean only` is arm `peak`. Held-out data. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance.

**controls.png** Controls, arm `stability`; the full selection is repeated for each. Top: Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance. Bottom: paired difference for each person, mean with 95 % bootstrap interval; the line is no difference. nm000113 has no signal before the speech. The trial-position control has one word order for all people of nm000174, so all points are equal.

**nulls.png** Group means with the real words (blue line), with words shuffled between cue groups (100 grey dots) and with the word sequence moved in a circle (20 orange diamonds, nm000174 only). All selection steps are repeated each time. Dashed line: chance, 50 %.

**leak.png** nm000113 with one decoder and three splits. In the official and random splits, epochs of one cue can be in both training and test data. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance.

**transfer.png** Exploratory: choice and training on all of one nm000174 paradigm, test on all of the other. Grey: participants. Blue: mean with 95 % bootstrap interval over participants. Dashed line: chance.
