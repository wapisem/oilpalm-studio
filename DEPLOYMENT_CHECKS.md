# Deployment preparation checks

Completed 29 November 2026. This folder has not been uploaded or published.

| Check | Result |
| --- | --- |
| Fresh Python 3.14 virtual environment | PASS: all requirements installed |
| Dependency consistency | PASS: `pip check` found no broken requirements |
| Linux x86-64/Python 3.14 dependency resolution | PASS: pip resolved the pinned CPU requirements and transitive packages |
| Exact model copies | PASS: 11 packaged model/report/profile files match the original SHA-256 hashes |
| Offline runtime | PASS: no outbound connections with network calls blocked and an empty Torch cache |
| Portable paths | PASS: app and inference ran from an unrelated temporary working directory |
| Saved predictions | PASS: 18 labels and class scores match saved evaluation results on CPU |
| Dashboard pages | PASS: all six pages rendered without application exceptions |
| Gallery and demonstration photos | PASS: all six reference grades and demonstrations loaded |
| Single/batch uploads | PASS: real photo predictions, corrupt-file handling and download controls |
| Colour and report exports | PASS: colour analysis, CSV and generated PDF payloads |
| Appearance | PASS: four backgrounds and a custom image upload |
| Visitor history | PASS: no history CSV is written; the history reader ignores even an existing CSV |
| Artifacts after testing | PASS: protected package model hashes unchanged |
| Verification process | PASS: `verify_deployment.py` exited with code 0 |

The fresh runtime tests used Windows, Python 3.14.0 and torch 2.14.1+cpu.
Linux dependency resolution is not a Linux runtime test. Docker is supplied but was
not built on this machine. Hosting memory limits, public HTTPS and multi-user load
remain checks for the later deployment stage.

The bundle contains 25 existing example photographs and approximately 259 MB of
files. It contains no full training dataset, original prediction history, virtual
environment, thesis or project backups. Its main file is `app_ripeness_studio.py`.

Detailed results: `verification_results.json`. Model checksums:
`artifact_manifest.json`. DINOv2 architecture provenance:
`vendor/dinov2/PROVENANCE.json`.
