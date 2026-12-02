# FastAPI model service

A reference pack provided by the pytemplate-hub maintainer. Adapted from
[arthurhenrique/cookiecutter-fastapi](https://github.com/arthurhenrique/cookiecutter-fastapi)
(MIT); not affiliated with or endorsed by its authors.

A FastAPI service that serves a scikit-learn model. A training script writes the model to a joblib
file; the service loads it once at startup, validates requests with Pydantic v2, and answers
`/predict`, `/health`, and `/model-info`. Tests train a tiny model in a fixture, so no model file
is committed and no network is needed.

## Differences from the original

- Serves one model from a joblib file, through a lifespan that loads it at startup. The original's
  sample is a pregnancy-risk model served with its own paths and a database log table.
- No database, no request log table, no paginator, no Docker, Makefile, or pylint configuration.
- Pydantic v2 models with `extra="forbid"`, finite-number checks, and typed responses; settings come
  from `pydantic-settings` with a `MODEL_API_` prefix instead of a hand-written config module.
- Synthetic training data generated in code, so the pack works without a dataset download.
- uv, ruff, strict mypy, and pytest replace pip, Makefile targets, and the original tooling.
- A model file that is missing, or is not a bundle this service wrote, stops startup with a clear
  error instead of failing on the first request.

## What you get

Generated project (`my-app/my_app/` is the package):

```text
my_app/
  pyproject.toml          # uv_build, ruff, mypy strict, pytest
  README.md  AGENTS.md  CLAUDE.md  .env.example  .gitignore
  my_app/
    dataset.py            # synthetic readings and the feature names
    train.py              # python -m my_app.train: writes models/model.joblib
    model.py              # bundle save/load, predict; the only place joblib loads
    schemas.py            # Pydantic v2 request and response models
    settings.py           # MODEL_API_* settings
    app.py                # create_app(): lifespan model load, /predict, /health, /model-info
    main.py               # ASGI entry point
  tests/                  # training, prediction, routes, startup failures, settings
```

## Profiles and components

| Kind | Id | Status | What it adds |
| --- | --- | --- | --- |
| Profile | `model-api` | stable | The service, training script, schemas, settings, and offline TestClient tests |

This pack has no components: its one profile is the whole example.

## Create a project

```bash
uvx pytemplate-uv@latest create my-app -p model-api --template gh:yuxuzi/fastapi-ml --template-ref v1.0.0 -y
```

## What the generated checks run

Lifecycle, in order: `uv sync`, `uv run ruff check .`, `uv run ruff format --check .`,
`uv run mypy <package> tests`, and `uv run pytest`. The tests train a tiny model on synthetic data
in a fixture and run the app in process with `TestClient`. They do not test real data, model quality
for your problem, drift, deployment, containers, or authentication (there is none).

## Customizing

Fork the repository or copy the files you need, edit the files under `model-api/template/`, and tag
your own version. Keep `pytemplate-pack.toml`, `copier.yml`, `questions.yml`, and
`model-api/profile.toml` consistent with the template files.

## License

The pack and its generated projects: see [LICENSE](LICENSE). The pack's LICENSE keeps the original
MIT copyright line. The generated project's own license is the `license` answer you give.
