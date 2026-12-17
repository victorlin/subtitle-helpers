// Same-origin ffmpeg.wasm Web Worker proxy.
// Browsers block cross-origin type:module workers, and blob URLs fail on
// internal Emscripten WASM fetches; running this worker from the same origin
// and pre-fetching the WASM binary as an ArrayBuffer avoids both issues.

const T = {
  LOAD:        'LOAD',
  EXEC:        'EXEC',
  FFPROBE:     'FFPROBE',
  WRITE_FILE:  'WRITE_FILE',
  READ_FILE:   'READ_FILE',
  DELETE_FILE: 'DELETE_FILE',
  RENAME:      'RENAME',
  CREATE_DIR:  'CREATE_DIR',
  LIST_DIR:    'LIST_DIR',
  DELETE_DIR:  'DELETE_DIR',
  MOUNT:       'MOUNT',
  UNMOUNT:     'UNMOUNT',
  ERROR:       'ERROR',
  LOG:         'LOG',
  PROGRESS:    'PROGRESS',
};

let ffmpeg = null;

self.onmessage = async ({ data: { id, type, data } }) => {
  const transferables = [];
  let result;
  try {
    if (type !== T.LOAD && !ffmpeg) throw new Error('ffmpeg not loaded');
    result = await dispatchMessage(type, data);
  } catch (err) {
    self.postMessage({ id, type: T.ERROR, data: err.toString() });
    return;
  }
  if (result instanceof Uint8Array) transferables.push(result.buffer);
  self.postMessage({ id, type, data: result }, transferables);
};

async function dispatchMessage(type, data) {
  switch (type) {
    case T.LOAD:
      return loadCore(data);
    case T.EXEC:
      ffmpeg.setTimeout(data.timeout ?? -1);
      ffmpeg.exec(...data.args);
      const execRet = ffmpeg.ret;
      ffmpeg.reset();
      return execRet;
    case T.FFPROBE:
      ffmpeg.setTimeout(data.timeout ?? -1);
      ffmpeg.ffprobe(...data.args);
      const probeRet = ffmpeg.ret;
      ffmpeg.reset();
      return probeRet;
    case T.WRITE_FILE:
      ffmpeg.FS.writeFile(data.path, data.data);
      return true;
    case T.READ_FILE:
      return ffmpeg.FS.readFile(data.path, { encoding: data.encoding });
    case T.DELETE_FILE:
      ffmpeg.FS.unlink(data.path);
      return true;
    case T.RENAME:
      ffmpeg.FS.rename(data.oldPath, data.newPath);
      return true;
    case T.CREATE_DIR:
      ffmpeg.FS.mkdir(data.path);
      return true;
    case T.LIST_DIR:
      return listDirectory(data.path);
    case T.DELETE_DIR:
      ffmpeg.FS.rmdir(data.path);
      return true;
    case T.MOUNT:
      return mountFs(data);
    case T.UNMOUNT:
      ffmpeg.FS.unmount(data.mountPoint);
      return true;
    default:
      throw new Error('Unknown message type: ' + type);
  }
}

async function loadCore({ coreURL, wasmURL }) {
  const firstLoad = !ffmpeg;
  const mod = await import(/* @vite-ignore */ coreURL);
  const createFFmpegCore = mod.default;
  if (!createFFmpegCore) throw new Error('createFFmpegCore not found in ' + coreURL);

  self.postMessage({ type: T.LOG, data: { type: 'stderr', message: 'Fetching ffmpeg-core.wasm…' } });
  const wasmResp = await fetch(wasmURL);
  if (!wasmResp.ok) throw new Error(`WASM fetch failed: ${wasmResp.status} ${wasmURL}`);
  const wasmBinary = await wasmResp.arrayBuffer();

  ffmpeg = await createFFmpegCore({
    wasmBinary,
    instantiateWasm(info, receiveInstance) {
      WebAssembly.instantiate(new Uint8Array(wasmBinary), info)
        .then(({ instance, module }) => receiveInstance(instance, module))
        .catch((err) => console.error('instantiateWasm error:', err));
      return {};
    },
  });

  ffmpeg.setLogger((data) => self.postMessage({ type: T.LOG, data }));
  ffmpeg.setProgress((data) => self.postMessage({ type: T.PROGRESS, data }));
  return firstLoad;
}

function listDirectory(path) {
  return ffmpeg.FS.readdir(path).map((name) => {
    const stat = ffmpeg.FS.stat(`${path}/${name}`);
    return { name, isDir: ffmpeg.FS.isDir(stat.mode) };
  });
}

function mountFs({ fsType, options, mountPoint }) {
  const fs = ffmpeg.FS.filesystems[fsType];
  if (!fs) return false;
  ffmpeg.FS.mount(fs, options, mountPoint);
  return true;
}
