# Data contracts

## Dataset manifest

`data/manifests/images.csv` is UTF-8 and starts with this exact header.

```csv
image_id,dataset,relative_path,source_label,class_id,label_kind,split,object_id,group_id,sha256,width,height,status,notes
```

- Use a unique, stable `image_id` and a project-relative path with forward slashes.
- Use `trashnet`, `realwaste` or `personal` for `dataset`. Preserve the original `source_label`.
- Use `supported`, `unsupported` or `ambiguous` for `label_kind`. Only supported examples have a class ID, as defined by the order in `configs/dataset.yaml`.
- Assign supported splits according to the dataset. Use `unknown_validation` and `unknown_test` for other labels. Personal examples can only use `test` or `unknown_test`.
- Record object and group identifiers when known. Groups describe related images that must stay together across splits. Leave unknown IDs blank.
- Record the SHA-256 of the source bytes, original width and height, and `valid`, `excluded` or `corrupt` status. Leave unavailable dimensions blank and use `notes` to record audit decisions.

## Experiment ledger

`experiments/run_log.jsonl` contains one UTF-8 JSON object per event. Each start records a unique run ID, UTC timestamp, seed, configuration hash, dataset hash and Git revision. A run may then receive one terminal event with a UTC timestamp, status (`completed`, `failed` or `interrupted`) and a details object. Use details to record metrics or a failure reason. The ledger starts empty and stays local. Training integration is scheduled for Phase 5.
