#!/usr/bin/env bash
# Copy the small result files of finished runs into tmp_results/<run name>/ and push them to GitHub, so they can
# be read from the repository instead of pasted. Large files stay local. tmp_results/ is REPLACED every time: it
# only ever holds the runs of the latest call (pass several dirs to share them together).
#   bash risk_mvp/share.sh outputs/risk_mvp/soft_collect_v2 [more result dirs ...]
#   NPZ=1 bash risk_mvp/share.sh ...       also the per-run traces (*.npz, needed to train elsewhere)
#   FRAMES=1 bash risk_mvp/share.sh ...    also the rendered frame sheets (frames_*.png)
#   REMOTE=origin bash risk_mvp/share.sh ...   push remote (default: github)
#   DEST=tmp-grasp-results bash risk_mvp/share.sh ...   another results dir (the grasp line's); only tmp* names
#   bash risk_mvp/share.sh dir/a.json dir/b.png     single files land in tmp_results/<their parent dir name>/
# Kept per run dir: *.json, *.jsonl, *.txt, *.csv, *.png (not frames_*), and the last 200 lines of every *.log.
# Files over 20 MB are skipped. Terminal output: run the command with `2>&1 | tee <result dir>/terminal.txt`.
set -euo pipefail
REMOTE=${REMOTE:-github}
DEST=${DEST:-tmp_results}
case "$DEST" in tmp*) ;; *) echo "DEST must be a top-level tmp* dir, got: $DEST"; exit 1 ;; esac
case "$DEST" in */*|*..*) echo "DEST must be a top-level dir name, got: $DEST"; exit 1 ;; esac
[ $# -gt 0 ] || { echo "usage: bash risk_mvp/share.sh <result dir> [...]"; exit 1; }
cd "$(git rev-parse --show-toplevel)"
for D in "$@"; do [ -e "$D" ] || { echo "no such file or dir: $D"; exit 1; }; done
rm -rf "$DEST"                          # overwrite: drop whatever an earlier call shared
for D in "$@"; do
  D=${D%/}
  if [ -f "$D" ]; then                   # a single file: tmp_results/<its parent dir name>/<file>
    dst=$DEST/$(basename "$(dirname "$D")")
    mkdir -p "$dst"
    case "$D" in *.log) tail -n 200 "$D" > "$dst/$(basename "$D")" ;; *) cp "$D" "$dst/" ;; esac
    echo "$D -> $dst/"
    continue
  fi
  dst=$DEST/$(basename "$D")
  rm -rf "$dst"
  mkdir -p "$dst"
  n=0
  while IFS= read -r -d '' f; do
    rel=${f#"$D"/}
    base=$(basename "$f")
    case "$base" in
      frames_*.png) [ -n "${FRAMES:-}" ] || continue ;;
      *.npz) [ -n "${NPZ:-}" ] || continue ;;
    esac
    [ "$(stat -c %s "$f")" -le $((20*1024*1024)) ] || { echo "  skipped (over 20 MB): $rel"; continue; }
    mkdir -p "$dst/$(dirname "$rel")"
    case "$base" in
      *.log) tail -n 200 "$f" > "$dst/$rel" ;;
      *) cp "$f" "$dst/$rel" ;;
    esac
    n=$((n+1))
  done < <(find "$D" -type f \( -name '*.json' -o -name '*.jsonl' -o -name '*.txt' -o -name '*.csv' -o -name '*.png' \
                                -o -name '*.log' -o -name '*.npz' \) -print0)
  # logs written next to the dir (e.g. soft_sweep/calib_x.log next to soft_sweep/calib_x/)
  [ -f "$D.log" ] && { tail -n 200 "$D.log" > "$dst/$(basename "$D").log"; n=$((n+1)); }
  echo "$D -> $dst ($n files, $(du -sh "$dst" | cut -f1))"
done
git add -A -f "$DEST"                    # also stages the removal of earlier results
if git diff --cached --quiet; then
  echo "no new files to commit"
else
  git commit -q -m "results ($DEST): $(for D in "$@"; do basename "${D%/}"; done | tr '\n' ' ')"
fi
# push whenever the local branch has commits the remote main lacks (also after an earlier failed push)
git fetch -q "$REMOTE" main || true
if [ -n "$(git rev-list "$REMOTE/main..HEAD" 2>/dev/null)" ]; then
  if ! git push -q "$REMOTE" HEAD:main; then
    echo "push rejected, merging $REMOTE/main and retrying"
    git pull -q --no-rebase --no-edit "$REMOTE" main && git push -q "$REMOTE" HEAD:main \
      || { echo "PUSH FAILED: run  git push $REMOTE HEAD:main  and check the error (credentials?)"; exit 1; }
  fi
  echo "pushed to $REMOTE main: $(git log --oneline -1)"
else
  echo "$REMOTE main is already up to date"
fi
