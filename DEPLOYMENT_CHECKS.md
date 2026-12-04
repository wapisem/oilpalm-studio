# XGBoost release checks

| Check | Result |
| --- | --- |
| Final classifier | XGBClassifier; 2,176 features; CPU inference |
| Original model/backbone/screen/profile hashes | PASS: preserved |
| Local dashboard regressions | PASS: 18 saved predictions, six pages, uploads, errors, exports and isolated history |
| Portable offline regressions | PASS: 18 saved predictions, six pages, demonstrations, uploads and exports |
| Network independence | PASS: zero outbound connections; empty Torch cache |
| Public shared history | PASS: disabled |
| Native model and package artifact integrity | PASS |
| Windows dependency consistency | PASS: pip check |
| Linux Python 3.14 dependency resolution | PASS: CPU-only XGBoost wheel |
| Historical test | 88.25%, 1856/2103 |
| Public website update | Not performed |

This release uses Windows Python 3.14.0, torch 2.14.1+cpu and XGBoost 3.2.0 for recorded CPU runtime checks. Linux dependency resolution is not a Linux runtime test. Docker, public HTTPS, hosting capacity and concurrent-user performance were not newly tested. See MODEL_CHANGE.md, verification_results.json and artifact_manifest.json. Earlier preparation records are preserved in the project backup.
