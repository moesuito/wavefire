# Security Policy

## Supported Versions

Security fixes are applied to the `main` branch and the latest tagged release.

## Reporting a Vulnerability

Do not open a public GitHub issue for security vulnerabilities.

Report vulnerabilities privately using [GitHub Security Advisories](https://github.com/moesuito/wavefire/security/advisories/new) with:

- A description of the vulnerability and its potential impact.
- Minimal steps or a proof of concept to reproduce the issue.
- Your OS, ROCm or AMD HIP SDK version, and affected component (`wavefire` engine, `serve/`, or `.caldera`/`.basalt` loader).

You will receive an acknowledgment as soon as possible, and we will coordinate disclosure once a fix is ready.

## Official Model Pack Policy

Wavefire publishes no packs of its own. The `.basalt` and `.caldera` packs the docs link to come from the [Caldera Models](https://huggingface.co/collections/yassinsolim/caldera-models-6b207be73ce4a32cf3c4767b) collection and from Basalt's releases. A pack from anywhere else deserves the care of any file from a stranger.

- Treat `.caldera` / `.basalt` files, config JSONs, and custom GGUF/tokenizer assets from untrusted third parties with caution.
- Verify section SHA-256 hashes (see [docs/model-file.md](docs/model-file.md)) and run `serve/` behind appropriate network and `--api-key` controls when exposing the server beyond `127.0.0.1`.
