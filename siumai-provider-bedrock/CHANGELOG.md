# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.11.0] - 2026-12-07

### Added

- Initial release of `siumai-provider-bedrock` providing native Amazon Bedrock Runtime (`Converse`, `ConverseStream`, `InvokeModel` text embeddings and image generation) and Bedrock Agent Runtime (`POST /rerank`), with pure-Rust AWS SigV4 signing (`AWS4-HMAC-SHA256`), refreshable STS credentials, Bedrock Bearer API keys, and CRC32-verified AWS binary EventStream decoding.
