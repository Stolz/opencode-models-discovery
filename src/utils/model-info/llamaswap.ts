import type { ModelEnricher } from '../../core/model-enrichment'
import { createModelLimits } from '../../core/model-types'

function hasUsableNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value > 0
}

function hasNonNegativeNumber(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0
}

function getRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value)
    ? value as Record<string, unknown>
    : undefined
}

function getModalities(value: unknown): string[] | undefined {
  if (!Array.isArray(value)) return undefined

  const supportedModalities = new Set(['text', 'audio', 'image', 'video', 'pdf'])
  const modalities = [...new Set(value
    .filter((modality): modality is string => typeof modality === 'string')
    .map((modality) => modality.trim().toLowerCase())
    .filter((modality) => supportedModalities.has(modality)))]
  return modalities.length > 0 ? modalities : undefined
}

function getLlamaSwapMetadata(rawModel: Record<string, unknown> | undefined): Record<string, unknown> | undefined {
  return getRecord(getRecord(rawModel?.meta)?.llamaswap)
}

/**
 * Reads llama.cpp CLI flags from a native llama.cpp router-mode `status.args`
 * echo, e.g. ["llama-server", "--ctx-size", "4096", "--n-predict", "512"].
 *
 * llama.cpp's router /v1/models exposes each instance's argument list here;
 * llama-swap itself does not emit `status.args`. Both the space-separated and
 * `--flag=value` forms are accepted. Non-positive values are ignored:
 * `--ctx-size 0` means "load from model" and `--n-predict -1` means unlimited,
 * so neither declares a usable limit.
 */
function parseStatusArgs(model: Record<string, unknown>): {
  contextLength?: number
  outputLimit?: number
} {
  const status = getRecord(model.status)
  const args = Array.isArray(status?.args) ? status?.args : undefined
  if (!args) return {}

  const readFlag = (flag: string): number | undefined => {
    const index = args.indexOf(flag)
    if (index !== -1 && index + 1 < args.length) {
      const value = Number(args[index + 1])
      if (hasUsableNumber(value)) return value
    }

    const inline = args.find(
      (arg): arg is string => typeof arg === 'string' && arg.startsWith(`${flag}=`),
    )
    if (inline) {
      const value = Number(inline.slice(flag.length + 1))
      if (hasUsableNumber(value)) return value
    }

    return undefined
  }

  const contextLength = readFlag('--ctx-size')
  const outputLimit = readFlag('--n-predict')

  return {
    ...(contextLength !== undefined ? { contextLength } : {}),
    ...(outputLimit !== undefined ? { outputLimit } : {}),
  }
}

/**
 * Resolves the effective context window from the inline declarations.
 *
 * llama.cpp reports the model's trained maximum in `context_length`, while
 * `meta.n_ctx` carries the configured runtime context (present on loaded
 * models only), and a router-mode `status.args` echo may carry the instance's
 * `--ctx-size`. llama-swap may cap the context below any declaration.
 * The effective window can never exceed the smallest positive declaration,
 * so the minimum of all usable values is used; a single declaration is used
 * when only one is present.
 */
function resolveContextLength(...declarations: unknown[]): number | undefined {
  const declared = declarations.filter(hasUsableNumber)
  return declared.length > 0 ? Math.min(...declared) : undefined
}

/**
 * Builds reasoning-effort variants from a llama-swap `metadata.reasoning`
 * block (passed through under `meta.llamaswap.reasoning`).
 *
 * A present `supported: false` disables reasoning and suppresses variants.
 * Otherwise the advertised `efforts` list becomes one variant per level.
 * llama-swap efforts are a config-defined whitelist, so they are preserved
 * verbatim (mirroring the gproxy enricher) instead of being filtered
 * against the shared effort set. An explicitly empty list blocks defaults.
 */
function reasoningVariants(value: unknown): {
  reasoning?: boolean
  variants?: Record<string, { reasoningEffort: string }>
} | undefined {
  const reasoning = getRecord(value)
  if (!reasoning) return undefined

  if (reasoning.supported === false) return { reasoning: false }

  const support = reasoning.supported === true ? { reasoning: true } : undefined
  if (!Array.isArray(reasoning.efforts)) return support
  if (!reasoning.efforts.length) return { ...support, variants: {} }
  const levels = reasoning.efforts.filter((level): level is string => typeof level === 'string' && !!level.trim())
  return levels.length ? {
    reasoning: true,
    variants: Object.fromEntries(levels.map(level => [level, { reasoningEffort: level }])),
  } : support
}

export function createLlamaSwapEnricher(_data: unknown): ModelEnricher {
  return {
    enrich(model) {
      const meta = getRecord(model.meta)
      const llamaSwapMetadata = getLlamaSwapMetadata(model)
      const statusArgs = parseStatusArgs(model)
      const context = resolveContextLength(model.context_length, meta?.n_ctx, statusArgs.contextLength)
      const result: any = {}
      const name = model.name
      if (typeof name === 'string' && name.trim().length > 0) result.metadataName = name.trim()
      if (context) {
        const input = hasUsableNumber(llamaSwapMetadata?.max_input_tokens)
          ? llamaSwapMetadata.max_input_tokens
          : undefined
        const output = hasNonNegativeNumber(llamaSwapMetadata?.max_output_tokens)
          ? llamaSwapMetadata.max_output_tokens
          : statusArgs.outputLimit
        result.limit = createModelLimits(context, output, input)
      }

      const architecture = getRecord(model.architecture)
      const inputModalities = getModalities(architecture?.input_modalities)
      const outputModalities = getModalities(architecture?.output_modalities)
      if (inputModalities || outputModalities) {
        result.modalities = {
          ...(inputModalities ? { input: inputModalities } : {}),
          ...(outputModalities ? { output: outputModalities } : {}),
        }
      }

      const capabilities = getRecord(model.capabilities)
      const supportedParameters = Array.isArray(model.supported_parameters)
        ? model.supported_parameters
        : []
      if (capabilities?.function_calling === true || supportedParameters.includes('tools')) {
        result.toolCall = true
      }

      const reasoning = reasoningVariants(llamaSwapMetadata?.reasoning)
      if (reasoning) Object.assign(result, reasoning)
      return result
    },
  }
}
