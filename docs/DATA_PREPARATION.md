# Private data and inputs

Recordings, provider annotations, individual geometry and event-level predictions are not distributed. Obtain the recordings and metadata directly from the corpus custodians. The following are the **study subsets**, not counts for the full datasets.

| Corpus ID accepted by the scripts | Subjects | Events | Negative / positive / surprise | Role |
| --- | ---: | ---: | --- | --- |
| `casme2` | 24 | 145 | 88 / 32 / 25 | Core |
| `samm` | 28 | 133 | 92 / 26 / 15 | Core |
| `smic_hs` | 16 | 164 | 70 / 51 / 43 | Core |
| `mmew` | 30 | 234 | 109 / 36 / 89 | External target |

For CASME II the study used `CASME2-coding-20140508.xlsx` (255 entries). The 110 exclusions were 99 `others`, 7 `sadness`, 2 `fear` and 2 `disgust` clips with unusable endpoints (one missing apex and one onset equal to apex). All 25 `surprise` entries were retained. This yields the 145 events in Supplementary Table S-VI.

For the historical macro-AU comparisons, CAS(ME)² contributed 239 clips and SAMM-LV 227. Do not add those clips to a three-class micro-expression manifest. The public trainer does not run macro pretraining.

## Unlabeled event manifest

The manifest is a UTF-8 JSON array. Use a globally unique event ID, a subject ID within each corpus, file paths relative to `--frames-root`, and original integer frame numbers. The following is a **fictional format example**, not a participant record. Each value of `frames` is relative to its `clip_relpath`. List every available frame in the interval so nine-frame sampling sees the same choices as the source recording.

```json
[
  {
    "event_id": "example-0001",
    "dataset": "casme2",
    "subject_id": "example-person",
    "clip_relpath": "demo/clip1",
    "onset": 10,
    "apex": 11,
    "offset": 12,
    "frames": {"10": "a.png", "11": "b.png", "12": "c.png"},
    "onset_landmarks_5pt": [[52,68],[172,68],[112,121],[71,172],[153,172]],
    "face_polygon_xy": [[20,50],[112,15],[204,50],[197,173],[112,210],[27,173]]
  }
]
```

All five landmarks are measured on the original onset image, in this order: image-left eye, image-right eye, nose tip, image-left and image-right mouth corners. Supply **one** of `face_polygon_xy` (native onset face outline, in pixel coordinates) or `face_hull_224` (inline 224 × 224 array of 0/1 values on the aligned chart). Five points alone do not define the median-centering region. The extractor starts with this supplied geometry; it does not locate the face. All frames in an event must share image dimensions.

SymFlow-3F requires a supplied, in-range apex, including a preselected keyframe for SMIC-HS where no manual apex exists. RefFlow-9F and StepFlow-9F need no apex field. They sample nine positions between the specified endpoints, use the nearest available interior frame (earlier on ties), and retain repeats. A field between identical frame indices is zero. Missing onset/offset frames fail validation.

### Which apex is supplied on SMIC-HS?

SMIC-HS provides interval endpoints, not a human-annotated apex. All 164 SMIC-HS events in the historical high-resolution keyframe pipeline used a previously fixed, label-free estimate. For each interior frame, the estimator computed dense Farnebäck flow from the onset to the frame and from the offset to the frame. For each reference it averaged flow magnitude plus optical strain over the valid face mask (strain weight 1); the frame score was the geometric mean of the two reference scores. It smoothed scores with a five-frame moving average when the interval was long enough and selected the earliest interior maximum. These are frame-selection flows; the encoded recognition inputs use TV-L1. The estimator in the historical pipeline used Farnebäck settings: pyramid scale 0.5, three levels, window 15, three iterations, polynomial neighborhood 5, sigma 1.2, flags 0. The private input registry fixed the resulting indices before scoring. The public extractor expects the selected frame index; it does not implement the historical face detector or regenerate those selections. A midpoint or a new detector is another input condition.

The older 28-pixel pyramid sometimes consumed pre-existing endpoint/flow caches. The historical inputs can be identified by their frozen records, but the upstream origin of every legacy SMIC-HS apex is not established. The high-resolution estimate-count receipt does not certify the old caches. RefFlow-9F uses neither the selected apex nor these legacy features.

## Separate features and labels

The extractor writes a private NPZ with float32 `x` shaped `(events, fields, 3, 112, 112)`. The fields count is 2 for SymFlow-3F and 8 for RefFlow-9F or StepFlow-9F. The other keys are Unicode `event_id`, `dataset`, `subject_id`, scalar `representation`, and optionally `cpu_ms`. No pickled objects or labels are needed. Keep enough disk space for the temporary uncompressed tensor, output archive and subsequent per-event store.

Keep labels in separate private UTF-8 CSVs with exactly `event_id,label_3c` as the header (class 0 = negative, 1 = positive, 2 = surprise). Do not place label fields in the manifest or archive. The [benchmark walkthrough](RUNNING.md) explains how to distribute the labels for each fold and when the scoring CSV is opened.
