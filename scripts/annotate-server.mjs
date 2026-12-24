#!/usr/bin/env node
/**
 * Zero-dependency local HTTP server for the LineJudge rally & fault annotation tool.
 * Strictly bound to 127.0.0.1. Streams the configured video with HTTP Range support
 * and atomically saves annotations to eval/annotations.json.
 *
 * Usage:
 *   node scripts/annotate-server.mjs [--video /path/to/video.mp4] [--port 8765]
 */
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const HTML_PATH = path.join(REPO_ROOT, 'tools', 'annotator', 'index.html');
const ANNOTATIONS_PATH = path.join(REPO_ROOT, 'eval', 'annotations.json');
const DEFAULT_VIDEO = '/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4';

function parseArgs(argv) {
  let videoPath = process.env.VIDEO_PATH || DEFAULT_VIDEO;
  let port = Number.parseInt(process.env.PORT || '8765', 10);
  for (let i = 2; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--video' && argv[i + 1]) {
      videoPath = path.resolve(argv[i + 1]);
      i += 1;
    } else if (arg.startsWith('--video=')) {
      videoPath = path.resolve(arg.slice('--video='.length));
    } else if (arg === '--port' && argv[i + 1]) {
      port = Number.parseInt(argv[i + 1], 10);
      i += 1;
    } else if (arg.startsWith('--port=')) {
      port = Number.parseInt(arg.slice('--port='.length), 10);
    }
  }
  if (!Number.isFinite(port) || port <= 0 || port > 65535) {
    port = 8765;
  }
  return { videoPath, port };
}

function getVideoContentType(filePath) {
  const ext = path.extname(filePath).toLowerCase();
  if (ext === '.mp4' || ext === '.m4v') return 'video/mp4';
  if (ext === '.mov') return 'video/quicktime';
  if (ext === '.webm') return 'video/webm';
  return 'application/octet-stream';
}

function getVideoInfo(videoPath) {
  try {
    const st = fs.statSync(videoPath);
    if (st.isFile()) {
      return {
        videoAvailable: true,
        videoFileName: path.basename(videoPath),
        videoPath,
        videoSizeBytes: st.size,
      };
    }
  } catch {
    // Missing or unreadable video is handled gracefully so user can pick a local file in browser.
  }
  return {
    videoAvailable: false,
    videoFileName: path.basename(videoPath),
    videoPath,
    videoSizeBytes: 0,
  };
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload, null, 2);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'Content-Length': Buffer.byteLength(body),
  });
  res.end(body);
}

function readAnnotations() {
  try {
    const raw = fs.readFileSync(ANNOTATIONS_PATH, 'utf8');
    const parsed = JSON.parse(raw);
    if (parsed && typeof parsed === 'object' && Array.isArray(parsed.rallies)) {
      return parsed;
    }
  } catch {
    // File does not exist yet or is empty.
  }
  return {
    version: 1,
    updated_at: new Date().toISOString(),
    videos: [],
    rallies: [],
  };
}

function writeAnnotationsAtomic(payload) {
  const dir = path.dirname(ANNOTATIONS_PATH);
  fs.mkdirSync(dir, { recursive: true });
  const tmpPath = `${ANNOTATIONS_PATH}.tmp`;
  const text = `${JSON.stringify(payload, null, 2)}\n`;
  fs.writeFileSync(tmpPath, text, 'utf8');
  fs.renameSync(tmpPath, ANNOTATIONS_PATH);
}

function readRequestBody(req, maxBytes = 10 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    req.on('data', (chunk) => {
      total += chunk.length;
      if (total > maxBytes) {
        req.destroy();
        reject(new Error('Request body too large'));
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')));
    req.on('error', reject);
  });
}

function handleVideoRequest(req, res, videoPath) {
  let st;
  try {
    st = fs.statSync(videoPath);
    if (!st.isFile()) throw new Error('Not a file');
  } catch {
    sendJson(res, 404, { error: 'Configured video file not found', videoPath });
    return;
  }

  const fileSize = st.size;
  const contentType = getVideoContentType(videoPath);
  const range = req.headers.range;

  if (req.method === 'HEAD') {
    if (range) {
      const m = /^bytes=(\d*)-(\d*)$/.exec(String(range).trim());
      if (m) {
        const start = m[1] ? Number.parseInt(m[1], 10) : 0;
        const end = m[2] ? Math.min(fileSize - 1, Number.parseInt(m[2], 10)) : fileSize - 1;
        if (Number.isFinite(start) && Number.isFinite(end) && start <= end && start < fileSize) {
          res.writeHead(206, {
            'Content-Type': contentType,
            'Accept-Ranges': 'bytes',
            'Content-Range': `bytes ${start}-${end}/${fileSize}`,
            'Content-Length': end - start + 1,
            'Cache-Control': 'no-store',
          });
          res.end();
          return;
        }
      }
      res.writeHead(416, { 'Content-Range': `bytes */${fileSize}` });
      res.end();
      return;
    }
    res.writeHead(200, {
      'Content-Type': contentType,
      'Accept-Ranges': 'bytes',
      'Content-Length': fileSize,
      'Cache-Control': 'no-store',
    });
    res.end();
    return;
  }

  let start = 0;
  let end = fileSize - 1;
  let status = 200;

  if (range) {
    const m = /^bytes=(\d*)-(\d*)$/.exec(String(range).trim());
    if (!m) {
      res.writeHead(416, { 'Content-Range': `bytes */${fileSize}` });
      res.end();
      return;
    }
    if (m[1] === '' && m[2] !== '') {
      // Suffix range bytes=-N
      const suffixLen = Number.parseInt(m[2], 10);
      if (!Number.isFinite(suffixLen) || suffixLen <= 0) {
        res.writeHead(416, { 'Content-Range': `bytes */${fileSize}` });
        res.end();
        return;
      }
      start = Math.max(0, fileSize - suffixLen);
      end = fileSize - 1;
    } else {
      start = m[1] ? Number.parseInt(m[1], 10) : 0;
      end = m[2] ? Math.min(fileSize - 1, Number.parseInt(m[2], 10)) : fileSize - 1;
    }
    if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || start > end || start >= fileSize) {
      res.writeHead(416, { 'Content-Range': `bytes */${fileSize}` });
      res.end();
      return;
    }
    status = 206;
  }

  const headers = {
    'Content-Type': contentType,
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
    'Cache-Control': 'no-store',
  };
  if (status === 206) {
    headers['Content-Range'] = `bytes ${start}-${end}/${fileSize}`;
  }
  res.writeHead(status, headers);

  const stream = fs.createReadStream(videoPath, { start, end });
  const destroyStream = () => {
    if (!stream.destroyed) stream.destroy();
  };
  req.on('close', destroyStream);
  res.on('close', destroyStream);
  stream.on('error', () => {
    if (!res.headersSent) {
      res.writeHead(500);
    }
    if (!res.writableEnded) {
      res.end();
    }
  });
  stream.pipe(res);
}

const { videoPath, port } = parseArgs(process.argv);

const server = http.createServer(async (req, res) => {
  const reqUrl = new URL(req.url || '/', `http://127.0.0.1:${port}`);
  const pathname = reqUrl.pathname;

  if (req.method === 'GET' && pathname === '/') {
    try {
      const html = fs.readFileSync(HTML_PATH);
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Cache-Control': 'no-store',
        'Content-Length': html.length,
      });
      res.end(html);
    } catch (err) {
      sendJson(res, 500, { error: 'Failed to load annotator UI', detail: String(err) });
    }
    return;
  }

  if (req.method === 'GET' && pathname === '/api/config') {
    const info = getVideoInfo(videoPath);
    sendJson(res, 200, {
      ...info,
      annotationsPath: ANNOTATIONS_PATH,
    });
    return;
  }

  if ((req.method === 'GET' || req.method === 'HEAD') && pathname === '/api/video') {
    handleVideoRequest(req, res, videoPath);
    return;
  }

  if (req.method === 'GET' && pathname === '/api/annotations') {
    sendJson(res, 200, readAnnotations());
    return;
  }

  if (req.method === 'POST' && pathname === '/api/annotations') {
    try {
      const raw = await readRequestBody(req);
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.rallies)) {
        sendJson(res, 400, { error: 'Body must be a JSON object with a rallies array' });
        return;
      }
      const next = {
        version: typeof parsed.version === 'number' ? parsed.version : 1,
        updated_at: new Date().toISOString(),
        videos: Array.isArray(parsed.videos) ? parsed.videos : [],
        rallies: parsed.rallies,
      };
      writeAnnotationsAtomic(next);
      sendJson(res, 200, {
        ok: true,
        count: next.rallies.length,
        path: ANNOTATIONS_PATH,
        updated_at: next.updated_at,
      });
    } catch (err) {
      sendJson(res, 400, { error: 'Invalid JSON payload', detail: String(err) });
    }
    return;
  }

  sendJson(res, 404, { error: 'Not found' });
});

server.listen(port, '127.0.0.1', () => {
  const info = getVideoInfo(videoPath);
  console.log(`LineJudge Annotator running at http://127.0.0.1:${port}`);
  console.log(`  Video:       ${info.videoAvailable ? info.videoPath : `${info.videoPath} (not found — use Load Local Video)`}`);
  console.log(`  Annotations: ${ANNOTATIONS_PATH}`);
});
