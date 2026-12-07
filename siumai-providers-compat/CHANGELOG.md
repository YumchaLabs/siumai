# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-providers-compat` consolidating the OpenAI-compatible and Anthropic-compatible engines, 13 compatible presets (`ollama`, `lmstudio`, `vllm`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`), and 10 focused vendor modules (`deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, `minimax`, `cohere`, `deepgram`, `elevenlabs`) behind additive Cargo features with an empty default set.
