# Contributing

How to propose changes to this repository.

## Installation

Fork the repository and clone it:

```bash
gh repo clone your-name/first-llm-classifer
```

Change into the project directory:

```bash
cd first-llm-classifer
```

Install the dependencies using uv:

```bash
make bootstrap
```

## Contributing

To start a test server the previews the site, use the following command:

```bash
make serve
```

Once it starts, visit [localhost:8000](http://localhost:8000) in your browser. Edits made in the `docs/` folder will appear immediately. Commit your changes to a branch and then submit a pull request to the source repository.

Before you open a pull request, run `make verify`. It runs the lint, type and workflow checks, the tests and a strict documentation build.
