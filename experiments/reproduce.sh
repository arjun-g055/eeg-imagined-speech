#!/bin/zsh
# Every experiment, in the order they are run. Finished runs are skipped, so this can be stopped and started again.
#   zsh experiments/reproduce.sh pronounced | primary | controls
set -e
cd "${0:A:h}/.."
# caffeinate keeps the Mac awake; nice lets other programs go first.
polite=(caffeinate -i nice -n 10 uv run python)
run() { $polite -m src.training.run "$@" }
each_split() { for split in within loso; do run --split $split "$@"; done }

case $1 in
pronounced)  # debugging and positive control; the only stage allowed before the inner runs are approved
  each_split --model bandpower_lr --condition pronounced
  each_split --model eegnet --condition pronounced
  each_split --model eegtcnet --condition pronounced
  ;;
primary)  # run once
  for model in dummy_most_frequent dummy_stratified; do each_split --model $model --condition inner; done
  for model in bandpower_lr eegnet eegtcnet; do
    run --model $model --split within --condition inner --transfer  # amendment 10: also predicts visualized trials
    run --model $model --split loso --condition inner
  done
  ;;
controls)
  each_split --model bandpower_lr --condition inner --shuffled
  for model in eegnet eegtcnet; do each_split --model $model --condition inner --shuffled; done
  $polite -m src.training.permute --split within --condition inner --n 1000
  $polite -m src.training.permute --split loso --condition inner --n 200  # refits 10 large folds each time
  # Methodology Part 2, amendment 9: windows after the cue, for every model.
  for window in late_action end_action; do
    for model in bandpower_lr eegnet eegtcnet; do each_split --model $model --condition inner --window $window; done
  done
  for window in precue cue; do each_split --model bandpower_lr --condition inner --window $window; done
  for picks in eog emg; do each_split --model bandpower_lr --condition inner --picks $picks; done
  each_split --model bandpower_lr --condition inner --exclude-flagged
  # Amendments 5 and 11: without the participant with the same word order, or without another one for comparison.
  for without in twin other; do
    for model in bandpower_lr eegnet eegtcnet; do run --model $model --split loso --condition inner --without $without; done
  done
  # Amendments 6 and 8: gaze direction.
  for window in cue action late_action; do each_split --model signed_eog_lr --condition inner --window $window; done
  for condition in inner pronounced; do
    for montage in 64 32 16 8; do each_split --model bandpower_lr --condition $condition --montage $montage; done
  done
  ;;
*) echo "usage: $0 pronounced|primary|controls"; exit 2 ;;
esac
