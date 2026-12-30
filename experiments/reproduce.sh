#!/bin/zsh
# Every experiment, in the order they are run. Finished runs are skipped, so this can be stopped and started again.
#   zsh experiments/reproduce.sh pronounced | primary | controls
set -e
cd "${0:A:h}/.."
run() { uv run python -m src.training.run "$@" }
each_split() { for split in within loso; do run --split $split "$@"; done }

case $1 in
pronounced)  # debugging and positive control; the only stage allowed before the inner runs are approved
  each_split --model bandpower_lr --condition pronounced
  each_split --model eegnet --condition pronounced
  each_split --model eegtcnet --condition pronounced
  ;;
primary)  # run once
  for model in dummy_most_frequent dummy_stratified bandpower_lr eegnet eegtcnet; do
    each_split --model $model --condition inner
  done
  ;;
controls)
  for model in bandpower_lr eegnet eegtcnet; do each_split --model $model --condition inner --shuffled; done
  for split in within loso; do uv run python -m src.training.permute --split $split --condition inner; done
  # Methodology Part 2, amendment 1: late_action for every model, because the cue overlaps the start of `action`.
  for model in bandpower_lr eegnet eegtcnet; do
    each_split --model $model --condition inner --window late_action
  done
  for window in precue cue; do each_split --model bandpower_lr --condition inner --window $window; done
  for picks in eog emg; do each_split --model bandpower_lr --condition inner --picks $picks; done
  each_split --model bandpower_lr --condition inner --exclude-flagged
  for condition in inner pronounced; do
    for montage in 64 32 16 8; do each_split --model bandpower_lr --condition $condition --montage $montage; done
  done
  ;;
*) echo "usage: $0 pronounced|primary|controls"; exit 2 ;;
esac
