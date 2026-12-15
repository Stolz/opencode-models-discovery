import { describe, expect, it } from 'vitest'
import { createLlamaSwapEnricher } from '../src/utils/model-info/llamaswap'

describe('native llama-swap enricher', () => {
  it('maps context, modalities, display name, and function calling', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'Gemma-4-31B-It',
      name: 'Gemma 4 31B IT',
      context_length: 9216,
      architecture: { input_modalities: ['text', 'image'], output_modalities: ['text'] },
      capabilities: { function_calling: true, vision: true },
      supported_parameters: ['tools', 'tool_choice'],
      meta: { n_ctx: 9216, llamaswap: { type: 'model' } },
    }, { filterNonChat: true })

    expect(result).toEqual({
      metadataName: 'Gemma 4 31B IT',
      limit: { context: 9216, output: 9216 },
      modalities: { input: ['text', 'image'], output: ['text'] },
      toolCall: true,
    })
  })

  it('falls back to meta.n_ctx and honors optional limits', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'local-model',
      meta: { n_ctx: 34816, llamaswap: { max_input_tokens: 32768, max_output_tokens: 2048 } },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 34816, input: 32768, output: 2048 })
  })

  it('resolves the effective context as the smallest declaration (llama.cpp reports the trained max in context_length)', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'Qwen3.8-27B-UD-Q4_K_M',
      context_length: 262144,
      meta: { n_ctx: 100096, n_ctx_train: 262144 },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 100096, output: 32000 })
  })

  it('caps the context at the context_length declaration when it is below the runtime context', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'capped-model',
      context_length: 8192,
      meta: { n_ctx: 32768 },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 8192, output: 8192 })
  })

  it('uses supported_parameters as a tool-calling fallback', () => {
    const result = createLlamaSwapEnricher(null).enrich({ id: 'tool-model', supported_parameters: ['tools'] }, { filterNonChat: true })
    expect(result.toolCall).toBe(true)
  })

  it('builds reasoning-effort variants from meta.llamaswap.reasoning', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'qwen4-35b-a3b-long',
      meta: {
        llamaswap: {
          reasoning: { supported: true, efforts: ['low', 'high', 'xhigh'], default: 'high' },
        },
      },
    }, { filterNonChat: true })

    expect(result.reasoning).toBe(true)
    expect(result.variants).toEqual({
      low: { reasoningEffort: 'low' },
      high: { reasoningEffort: 'high' },
      xhigh: { reasoningEffort: 'xhigh' },
    })
  })

  it('marks reasoning unsupported and suppresses variants when supported is false', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'plain-model',
      meta: { llamaswap: { reasoning: { supported: false, efforts: [] } } },
    }, { filterNonChat: true })

    expect(result.reasoning).toBe(false)
    expect(result.variants).toBeUndefined()
  })

  it('leaves reasoning unset for missing, malformed, or empty effort lists', () => {
    const missing = createLlamaSwapEnricher(null).enrich({ id: 'a', meta: { llamaswap: {} } }, { filterNonChat: true })
    const malformed = createLlamaSwapEnricher(null).enrich({ id: 'b', meta: { llamaswap: { reasoning: 'yes' } } }, { filterNonChat: true })
    const empty = createLlamaSwapEnricher(null).enrich({ id: 'c', meta: { llamaswap: { reasoning: { supported: true, efforts: [] } } } }, { filterNonChat: true })
    const nonStrings = createLlamaSwapEnricher(null).enrich({ id: 'd', meta: { llamaswap: { reasoning: { supported: true, efforts: [42, null, '  '] } } } }, { filterNonChat: true })

    expect(empty).toEqual({ reasoning: true, variants: {} })
    expect(nonStrings).toEqual({ reasoning: true })
    for (const result of [missing, malformed]) {
      expect(result.reasoning).toBeUndefined()
      expect(result.variants).toBeUndefined()
    }
  })

  it('leaves malformed metadata unset', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'invalid-model',
      name: '   ',
      context_length: '32768',
      architecture: { input_modalities: ['unsupported', 1], output_modalities: [] },
      capabilities: 'invalid',
      supported_parameters: 'tools',
      meta: { n_ctx: -1 },
    }, { filterNonChat: true })

    expect(result).toEqual({})
  })

  it('reads native llama.cpp router-mode status.args for context and output limits', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'Qwen3-8B',
      context_length: 131_072,
      status: {
        value: 'running',
        args: ['llama-server', '--ctx-size', '8192', '--n-predict', '2048'],
      },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 8192, output: 2048 })
  })

  it('ignores non-positive status.args values and keeps the default output limit', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'unlimited-model',
      context_length: 4096,
      status: { args: ['llama-server', '--ctx-size', '0', '--n-predict', '-1'] },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 4096, output: 4096 })
  })

  it('accepts the --flag=value form and prefers max_output_tokens over --n-predict', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'inline-form-model',
      context_length: 8192,
      meta: { llamaswap: { max_output_tokens: 1024 } },
      status: { args: ['llama-server', '--ctx-size=4096', '--n-predict=512'] },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 4096, output: 1024 })
  })

  it('resolves context from status.args alone when no other declaration is present', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'args-only-model',
      status: { args: ['llama-server', '--ctx-size', '16384'] },
    }, { filterNonChat: true })

    expect(result.limit).toEqual({ context: 16_384, output: 16_384 })
  })

  it('ignores a malformed status.args echo', () => {
    const result = createLlamaSwapEnricher(null).enrich({
      id: 'broken-args-model',
      status: { args: ['llama-server', '--ctx-size', 'not-a-number', '--n-predict'] },
    }, { filterNonChat: true })

    expect(result).toEqual({})
  })
})
