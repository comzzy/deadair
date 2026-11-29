# DeadAir eval page

Static page for the DeadAir results. It ranks every system in `public/data/eval.json` on the same clips, then plays a clip and shows each transcript side by side.

Two test sets are in the file:

- 680 test clips, same source families as training, run on a rented RTX 3090 (Whisper-tiny.en). DeadAir + heuristic is an extra row, not a fifth trained model.
- 302 unseen clips, sources not used in training, validation, or the 680-clip test, same GPU. DeadAir missed one speech clip, `ood-snr_0-0007`; that miss is labelled in the clip list.

There is no backend. Metrics and transcripts are precomputed.

## Run locally

```bash
npm install
npm run dev
```

Production build:

```bash
npm run build
npm run preview
```

## Rebuild the data file

```bash
PYTHONPATH=/workspace/deadair python3 scripts/build-eval.py \
  --results /workspace/deadair/results \
  --summary gpu_tiny_en.json \
  --extra gpu_tiny_en_deadair_heuristic.json \
  --manifest /workspace/deadair/manifests/test.jsonl \
  --label "680 test clips, run on a rented RTX 3090"
```

The script also merges `ood_tiny_en.json` and the 14 provided OOD drill-down mp3s when those files are present. Use `--skip-audio` if clip ids are unchanged and you only need to refresh metrics.

Systems in `tabs[].systems` are sorted by the selected metric, lower-is-better, with no special case for DeadAir. Systems in `tabs[].extra_systems` stay below the ranked table.

## Schema

Root of `eval.json`:

- `metrics` — columns and sort keys
- `default_sort`
- `tabs[]`
- `method`, `licenses`, `reused`

A ready tab has `status: "ready"`, `eval` (label, date, device, model, counts, notes, optional `default_clip` and `also_see`), `systems`, `extra_systems`, `kind_order`, `kind_labels`, `clips`, and optional `callout`. A clip may include `flags` (for example `deadair_miss`) and `emptied` on a system transcript.
