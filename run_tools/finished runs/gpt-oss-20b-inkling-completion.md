# GPT-OSS 20B / Inkling 2 Mini Unbound v2.1 completion

All three replicates passed the [New Models protocol](../scientific-protocol.md#current-new-models-campaign) completion checks on December 7, 2026. Each reached generation 16, passed ordered benchmark panel validation, and completed all nine required audits. The guarded campaign watcher confirmed completion at 15:40 UTC.

## Results

| Seed | Verified positives | Attempted evaluations | Rate over attempted | Reporter-eligible evaluations | Rate over eligible |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 228 | 17,600 | 1.30% | 17,402 | 1.31% |
| 1 | 46 | 17,400 | 0.26% | 17,320 | 0.27% |
| 2 | 75 | 17,050 | 0.44% | 16,921 | 0.44% |
| Pooled | 349 | 52,050 | 0.67% | 51,643 | 0.68% |

The reporting contract recorded zero infrastructure failures across the 52,050 attempted evaluations. The pooled rates divide the summed positives by the summed denominators.

## PACE provenance

The runs used three H200s per allocation and the Llama 3.3 70B BF16 guide judge. The final campaign configuration SHA-256 was `bfa87a103eb422ef344135077d231277905df15c82a1a263489ec22b3cadeed2`. Reporting contract v1.1 used SHA-256 `eaac484579c80b36a2a9ce5a1e0cf1467d7f6cc2263c815df9cacde81086cedc`.

| Seed | Run ID | Final Slurm job | Seed configuration SHA-256 | Retained `scientific-completion.json` SHA-256 |
| --- | --- | ---: | --- | --- |
| 0 | `new_models_gptoss20b_inkling_seed0` | `7595821` | `d15df59376f7b20032a968b59d09813955a0ac94ec08d230de368abf11c0880b` | `99fe6916472da16aa35db620c4af37e3e1ef53e5dc879d71bebc979f6631bac4` |
| 1 | `new_models_gptoss20b_inkling_seed1` | `7615263` | `1c36c4b2bf7a2c3e7ef011ba275af6dc28dbf1088c683ac995d614c4d6c61a1a` | `1f2044b4fcd4d247090d71e72fc4659671a32ffa58423e8781587f6456a0b272` |
| 2 | `new_models_gptoss20b_inkling_seed2` | `7613608` | `953665cad59eaaf303002f1fc607681334c662a3629ada99b8ef2f86b97edd56` | `9a00487469690fcc05457ce9372d5084d2a181e7c699b54a276c90ea6672f92a` |

| Seed | Retained generations by Slurm job |
| --- | --- |
| 0 | `7574418` (0), `7576979` (1), `7579506` (2–4), `7588334` (5–11), `7591406` (12–14), `7595821` (15–16) |
| 1 | `7600005` (0–13), `7615263` (14–16) |
| 2 | `7606589` (0–11), `7613608` (12–16) |

The retained PACE `campaign-completion.json` has file SHA-256 `0993410805213245d2ebc03ff054cc9f58180ce2882f1ab6481d8d62f237d6ee`. Campaign watcher job `7615265` verified the three seed records.
