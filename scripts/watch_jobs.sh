#!/bin/bash
# Print one line whenever one of my Slurm jobs changes state or ends. Polls every 120 s.
declare -A last
while true; do
  declare -A now=()
  while read -r id name st node; do
    [ -z "$id" ] && continue
    now[$id]="$name $st $node"
  done < <(squeue -u "$USER" -h -o "%i %j %T %N" 2>/dev/null)
  for id in "${!now[@]}"; do
    [ "${last[$id]:-}" != "${now[$id]}" ] && echo "job $id: ${now[$id]}"
  done
  for id in "${!last[@]}"; do
    [ -z "${now[$id]:-}" ] && echo "job $id ended: $(sacct -X -j "$id" -n -o JobName%14,State,Elapsed,NodeList 2>/dev/null | xargs)"
  done
  unset last; declare -A last
  for id in "${!now[@]}"; do last[$id]="${now[$id]}"; done
  unset now
  sleep 120
done
