# OilPalm Studio deployment copy

This folder is the deployment repository root. Entry point: `app_ripeness_studio.py`.
Use Python **3.14**, matching the source model environment. The complete pinned
`requirements.txt` selects CPU-only PyTorch wheels from the official PyTorch index.

## What is included

- The current field-notebook dashboard, local fonts/icons and flowchart assets.
- The XGBoost final classifier and unchanged EfficientNet-B0, ResNet18 and DINOv2 backbones.
- The historical fusion SVM artifacts, retained for comparison and rollback; runtime uses XGBoost.
- The separate fruit-bunch input-check model and colour-reference profiles.
- Evaluation reports and 25 photographs needed for the gallery, demonstrations and verification.
- Pinned DINOv2 architecture source under `vendor/dinov2`, with licenses and hash provenance.

No model downloads, home-folder cache or original project directory are required
at runtime. No training runs on startup. The XGBoost historical test accuracy is 88.2549% (1856/2103); validation accuracy is 89.0342%.
Scores use XGBoost multi:softprob; calibration and independent field performance have not been established.
The previous SVM result is 89.3485%; it is not the XGBoost result. Linux uses the smaller xgboost-cpu wheel.
The full training dataset, virtual environments, thesis, backups and the owner's
prediction history are not included.

## History behaviour

Shared prediction history is disabled. Visitor results stay in Streamlit session
memory and can be downloaded as CSV/PDF; the app does not append them to a server CSV.
The history tab explains this. A refresh/disconnection can reset a session. Hosting
providers may keep their own operational logs; this is not an account-based private
storage service.

## Run from a clean environment

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify_deployment.py
.\.venv\Scripts\python.exe -m streamlit run app_ripeness_studio.py
```

On Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe`.

## GitHub and Streamlit Community Cloud

This local model update does not publish changes. The existing repository is
`wapisem/oilpalm-studio`. Review and push this folder to update the public app;
do not upload the entire university project.

Large model files are configured for Git LFS in `.gitattributes`. Install Git LFS
before adding files, run `git lfs install` inside this folder, and then commit/push
through Git. Do not upload the models individually through GitHub's browser upload.
Confirm model objects, rather than only LFS pointer text, are present in the remote.

In Streamlit Community Cloud select the repository, branch, main file
`app_ripeness_studio.py`, and Python 3.14 in Advanced settings. The root
`requirements.txt` and `.streamlit/config.toml` are the deployment configuration.

Hosting capacity still needs testing on the chosen service; a local check cannot
guarantee the service's memory quota or startup time. CPU inference is supported.
The optional Dockerfile is for hosts that accept Docker; it is not needed by
Streamlit Community Cloud.

Official references:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization

## Verification

Run `verify_deployment.py` from any working directory. It uses an empty Torch cache,
blocks outbound network connections, checks saved predictions and all dashboard pages,
exercises demonstrations/uploads/exports and confirms that no history is written.
`verification_results.json` records the environment and result when run.

Selected dataset photographs retain their original filenames and provenance in
`examples/manifest.json`. Source attributions remain in the dashboard. Keep the
bundled third-party license files when distributing this folder.
