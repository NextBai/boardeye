# Contributing to BoardEye

Check existing issues and pull requests before starting. For a change in behavior, describe the current result, the expected result and why it matters. Include the input dimensions, ONNX provider, browser and confidence threshold when relevant.

## Run the tests

From the repository root, use a fresh Python 3.12 virtual environment and run:

```sh
python -m pip install pytest numpy pillow requests flask flask-socketio
python -m pytest
```

See [CI](.github/workflows/ci.yml) for the full checks. Report skipped tests and any hardware or model dependencies. A passing unit test does not establish model quality.

## Keep the change reproducible

- For a regression, add a failing test first. A useful example for BoardEye is a synthetic board image or a small set of boxes with expected coordinates.
- Include the exact command and before/after result. If a metric changes, identify the data split and evaluation settings.
- Use synthetic or redistributable examples. Keep private data, credentials and model weights out of issues and commits.
- Follow the [private reporting process](SECURITY.md) for security concerns.
