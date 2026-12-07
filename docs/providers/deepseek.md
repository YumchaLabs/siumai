# DeepSeek Provider Support

- Provider identity: `deepseek`
- Technical platforms: `deepseek-api` and `deepseek-beta-api`
- Language modes: Chat Completions, Responses, and Anthropic-compatible Messages
- Lifecycle and Responses model advisory refresh: 2026-12-07
- Protocol evidence: [Evidence](#evidence)
- Owning crate: `siumai-providers-compat` (feature `deepseek`, facade feature `deepseek`)

DeepSeek model identifiers are open caller input. Known model constants and profile catalog entries
are dated advisories, not runtime allowlists. Future, private, and routed model identifiers remain
callable when they satisfy the selected protocol's structural requirements.

## Model-ID advisories

`DEEPSEEK_FLASH` names `deepseek-flash`, the active Flash ID first recorded on 2026-10-25.
`deepseek-v4-pro` also has active rows in ordinary Chat Completions, Responses, and Messages.
Those catalogs mark `deepseek-v4-flash` and `deepseek-v4-flash-vision-exp` deprecated with
`deepseek-flash` as the replacement. `deepseek-chat` and `deepseek-reasoner` retired on
2026-07-24 with the same replacement. [Model advisories](model-advisories.md)

## Language modes and typed options

| Provider method | Protocol / API mode | Scope |
|---|---|---|
| `chat_completions(model)` | `openai` / `chat-completions` | `DeepSeekChatOptions` exposes thinking, reasoning effort, `logprobs`, `top_logprobs`, and `user_id`. |
| `responses(model)` | `openai.responses` / `responses` | `POST /v1/responses` accepts the reasoning effort, logprobs, caller identity, and hosted tool controls in `DeepSeekResponsesOptions`. Unsupported stateful controls fail before submission. |
| `messages(model)` | `anthropic-messages` / `messages` | `DeepSeekMessagesOptions` exposes adaptive or disabled thinking and `output_config.effort`. |
| `beta_chat_completions(model)` | `openai` / `chat-completions` | The experimental `deepseek-beta-api` platform supports strict tools and assistant prefixes, with text-only media scope. |

The three ordinary modes accept JPEG, PNG, GIF, and WebP image input for `deepseek-flash` and
the vision compatibility ID `deepseek-v4-flash-vision-exp`. Other IDs retain text-only request
validation. The beta Chat model catalog retains its previous `deepseek-v4-flash` and
`deepseek-v4-pro` hints. [DeepSeek Responses guide](https://api-docs.deepseek.com/guides/responses_api/)

## Evidence

| Exact slice | Verified | Official source |
|---|---|---|
| Chat Completions protocol | 2026-08-05 | [Create Chat Completion](https://api-docs.deepseek.com/api/create-chat-completion) |
| Responses protocol | 2026-08-14 | [Responses API](https://api-docs.deepseek.com/guides/responses_api) |
| Messages protocol | 2026-08-08 | [Anthropic-compatible API](https://api-docs.deepseek.com/guides/anthropic_api) |
| Beta Chat protocol | 2026-08-08 | [Tool calls](https://api-docs.deepseek.com/guides/tool_calls) |
| `deepseek-flash` catalog entry | 2026-10-25 | [Model catalog](https://api-docs.deepseek.com/quick_start/pricing) |
| Flash compatibility IDs and legacy retirements | 2026-12-07 | [Model catalog](https://api-docs.deepseek.com/quick_start/pricing), [Retirement notice](https://api-docs.deepseek.com/news/news260424/) |
| Responses model ID advisory | 2026-12-07 | [Responses model notes](https://api-docs.deepseek.com/guides/responses_api/) |
