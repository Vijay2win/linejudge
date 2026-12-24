/**
 * Main-thread client wrapper for TrackNet Web Worker.
 * Captures 512x288 RGBA frames off <video> with zero-copy ArrayBuffer transfer,
 * drops frames cleanly if the worker is busy (single in-flight queue — never backs up!),
 * and delivers real-time neural ball detections to OnDeviceLineJudge.
 */

export interface TrackNetDetection {
  x: number; // 0..1000 normalized camera x
  y: number; // 0..1000 normalized camera y
  peak: number; // 0..255 heatmap peak intensity
  area: number; // blob pixel area
}

export interface TrackNetResult {
  seq: number;
  skipped: boolean;
  ball: TrackNetDetection | null;
  inferMs: number;
  backend: 'webgpu' | 'wasm';
  nowMs: number;
}

const W = 384;
const H = 224;

export class TrackNetClient {
  private worker: Worker | null = null;
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;
  private ready = false;
  private failed = false;
  private backend: 'webgpu' | 'wasm' | 'loading' | 'failed' = 'loading';
  private inFlight = false;
  private seq = 0;
  private pendingNowMs = 0;
  private onResultCb: ((res: TrackNetResult) => void) | null = null;
  private onStatusCb: ((status: { backend: string; loadMs?: number; error?: string }) => void) | null = null;

  start(
    onResult: (res: TrackNetResult) => void,
    onStatus?: (status: { backend: string; loadMs?: number; error?: string }) => void
  ): void {
    this.onResultCb = onResult;
    this.onStatusCb = onStatus || null;
    if (this.worker) {
      this.reset();
      return;
    }
    this.failed = false;
    this.backend = 'loading';
    try {
      const w = new Worker(new URL('./tracknet.worker.ts', import.meta.url), {
        type: 'module',
      });
      w.onmessage = (ev: MessageEvent) => {
        const msg = ev.data;
        if (!msg || typeof msg !== 'object') return;
        if (msg.type === 'ready') {
          this.ready = true;
          this.backend = msg.backend === 'webgpu' ? 'webgpu' : 'wasm';
          this.onStatusCb?.({ backend: this.backend, loadMs: msg.loadMs });
        } else if (msg.type === 'result') {
          this.inFlight = false;
          this.onResultCb?.({
            seq: msg.seq,
            skipped: Boolean(msg.skipped),
            ball: msg.ball || null,
            inferMs: Number(msg.inferMs || 0),
            backend: msg.backend === 'webgpu' ? 'webgpu' : 'wasm',
            nowMs: this.pendingNowMs || Date.now(),
          });
        } else if (msg.type === 'error') {
          this.inFlight = false;
          if (!this.ready) {
            this.failed = true;
            this.backend = 'failed';
          }
          this.onStatusCb?.({ backend: this.backend, error: msg.message });
        }
      };
      w.onerror = (err) => {
        this.inFlight = false;
        this.failed = true;
        this.backend = 'failed';
        this.onStatusCb?.({ backend: 'failed', error: err.message || 'Worker error' });
      };
      this.worker = w;
      w.postMessage({ type: 'init' });
    } catch (err) {
      this.failed = true;
      this.backend = 'failed';
      this.onStatusCb?.({
        backend: 'failed',
        error: err instanceof Error ? err.message : String(err),
      });
    }
  }

  isReady(): boolean {
    return this.ready && !this.failed;
  }

  isBusy(): boolean {
    return this.inFlight;
  }

  getBackend(): string {
    return this.backend;
  }

  reset(): void {
    this.inFlight = false;
    this.worker?.postMessage({ type: 'reset' });
  }

  /**
   * Sends the calibrated active-court 4-corner quad + 3x3 homography to the TrackNet worker
   * so detections on adjacent courts & static fence lights are rejected before tracking!
   */
  setCourtRoi(
    homography?: number[] | null,
    quad?: { fl: [number, number]; fr: [number, number]; nr: [number, number]; nl: [number, number] } | null,
    excludeBoxes?: Array<[number, number, number, number]> | null
  ): void {
    this.worker?.postMessage({
      type: 'court_roi',
      homography: homography || null,
      quad: quad || null,
      excludeBoxes: excludeBoxes || null,
    });
  }

  /**
   * Captures the current video frame and transfers it zero-copy to the TrackNet worker.
   * Returns false if worker is not ready or still busy (clean frame drop, zero queue buildup).
   */
  submitVideoFrame(video: HTMLVideoElement, nowMs: number): boolean {
    if (!this.worker || !this.ready || this.failed || this.inFlight) return false;
    if (video.videoWidth < 32 || video.readyState < 2) return false;

    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
      this.canvas.width = W;
      this.canvas.height = H;
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }
    if (!this.ctx) return false;

    try {
      this.ctx.drawImage(video, 0, 0, W, H);
      const imgData = this.ctx.getImageData(0, 0, W, H);
      this.inFlight = true;
      this.seq += 1;
      this.pendingNowMs = nowMs;
      this.worker.postMessage(
        {
          type: 'frame',
          seq: this.seq,
          nowMs,
          rgbaBuffer: imgData.data.buffer,
        },
        [imgData.data.buffer]
      );
      return true;
    } catch {
      // Cross-origin video cannot be pixel-read
      return false;
    }
  }

  dispose(): void {
    this.worker?.terminate();
    this.worker = null;
    this.ready = false;
    this.inFlight = false;
    this.canvas = null;
    this.ctx = null;
  }
}
