// Dedicated Web Worker for multilingual Whisper transcription via Transformers.js v3.
// Processes 16 kHz mono Float32Array audio in 30s sliding windows with 5s overlap.

import {
  pipeline,
  env,
} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.0.2';

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL_MAP = {
  tiny: 'Xenova/whisper-tiny',
  base: 'Xenova/whisper-base',
  small: 'Xenova/whisper-small',
  medium: 'Xenova/whisper-medium',
};

const SAMPLE_RATE = 16000;
const CHUNK_SECONDS = 30;
const OVERLAP_SECONDS = 5;

let activePipe = null;
let loadedRepo = null;

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'dispose') {
      await disposePipeline();
      self.postMessage({ type: 'disposed' });
      return;
    }

    if (data.type === 'transcribe') {
      const segments = await runTranscription(data);
      self.postMessage({ type: 'complete', segments });
    }
  } catch (err) {
    self.postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : String(err),
    });
  }
};

async function runTranscription({ audio, model = 'base', language = 'auto' }) {
  self.postMessage({ type: 'status', stage: 'loading-model', model });
  const pipe = await ensurePipeline(model);

  self.postMessage({ type: 'status', stage: 'transcribing' });

  const chunkSamples = CHUNK_SECONDS * SAMPLE_RATE;
  const overlapSamples = OVERLAP_SECONDS * SAMPLE_RATE;
  const strideSamples = chunkSamples - overlapSamples;
  const totalSamples = audio.length;

  let offset = 0;
  let globalTimeOffset = 0;
  const allSegments = [];

  while (offset < totalSamples) {
    const end = Math.min(offset + chunkSamples, totalSamples);
    const chunkAudio = audio.slice(offset, end);

    const result = await pipe(chunkAudio, {
      chunk_length_s: CHUNK_SECONDS,
      stride_length_s: OVERLAP_SECONDS,
      return_timestamps: true,
      language: language && language !== 'auto' ? language : null,
      task: 'transcribe',
    });

    const chunkDuration = chunkAudio.length / SAMPLE_RATE;
    const chunkSegments = toSegments(result, chunkDuration);
    const isFirstChunk = offset === 0;

    for (const seg of chunkSegments) {
      seg.start += globalTimeOffset;
      seg.end += globalTimeOffset;

      // Skip segments starting inside the overlap window already covered by the previous chunk.
      if (!isFirstChunk && seg.start < globalTimeOffset + OVERLAP_SECONDS) {
        continue;
      }
      allSegments.push(seg);
    }

    const pct = Math.min(99, Math.round((end / totalSamples) * 100));
    self.postMessage({
      type: 'progress',
      pct,
      segments: allSegments,
    });

    if (end >= totalSamples) break;
    globalTimeOffset += strideSamples / SAMPLE_RATE;
    offset += strideSamples;
  }

  return allSegments;
}

async function ensurePipeline(modelId) {
  const repo = MODEL_MAP[modelId] || MODEL_MAP.base;
  if (activePipe && loadedRepo === repo) {
    return activePipe;
  }

  configureOnnxRuntime();
  await disposePipeline();

  const fileProgress = new Map();
  activePipe = await pipeline('automatic-speech-recognition', repo, {
    dtype: {
      encoder_model: 'fp32',
      decoder_model_merged: 'q8',
    },
    progress_callback: (info) => {
      handleModelProgress(info, fileProgress);
    },
  });
  loadedRepo = repo;
  return activePipe;
}

function configureOnnxRuntime() {
  try {
    if (env.backends?.onnx?.wasm) {
      env.backends.onnx.wasm.numThreads = 1;
      env.backends.onnx.wasm.proxy = false;
    }
  } catch (_) {
    // Ignore if backends object is not initialized yet.
  }
}

async function disposePipeline() {
  if (activePipe && typeof activePipe.dispose === 'function') {
    try {
      await activePipe.dispose();
    } catch (_) {
      // Ignore disposal errors.
    }
  }
  activePipe = null;
  loadedRepo = null;
}

function handleModelProgress(info, fileProgress) {
  if (!info || !info.file) return;
  if (info.status === 'progress' || info.status === 'downloading') {
    const loaded = info.loaded || 0;
    const total = info.total || 0;
    if (total > 0) {
      fileProgress.set(info.file, { loaded, total });
    }
  } else if (info.status === 'done') {
    const existing = fileProgress.get(info.file);
    if (existing) {
      fileProgress.set(info.file, { loaded: existing.total, total: existing.total });
    }
  }

  let sumLoaded = 0;
  let sumTotal = 0;
  for (const entry of fileProgress.values()) {
    sumLoaded += entry.loaded;
    sumTotal += entry.total;
  }
  if (sumTotal > 0) {
    const pct = Math.min(100, Math.round((sumLoaded / sumTotal) * 100));
    self.postMessage({ type: 'model-progress', pct, file: info.file });
  }
}

function toSegments(result, totalDuration) {
  if (result && Array.isArray(result.chunks) && result.chunks.length > 0) {
    const nonEmpty = result.chunks.filter((chunk) => (chunk.text || '').trim().length > 0);
    const fallbackDuration = nonEmpty.length > 0 ? totalDuration / nonEmpty.length : totalDuration;

    return nonEmpty.map((chunk, index) => {
      const [start, end] = chunk.timestamp || [];
      const text = (chunk.text || '').trim();
      if (typeof start === 'number') {
        const resolvedEnd = typeof end === 'number' && end >= start ? end : totalDuration;
        return { start, end: resolvedEnd, text };
      }
      return {
        start: index * fallbackDuration,
        end: (index + 1) * fallbackDuration,
        text,
      };
    });
  }

  const text = result && result.text ? result.text.trim() : '';
  return text ? [{ start: 0, end: totalDuration, text }] : [];
}
