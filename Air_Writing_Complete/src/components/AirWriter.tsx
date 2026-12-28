import { useCallback, useEffect, useRef, useState } from "react";
import type { HandLandmarker } from "@mediapipe/tasks-vision";
import { Button } from "@/components/ui/button";
import { COMPLETION_PAUSE_MS, preprocessDrawing, type CharacterPrediction } from "@/lib/character-image";
import { loadCharacterModel, predictCharacter } from "@/lib/character-recognition";
import { pinchState, visiblePoint } from "@/lib/hand-geometry";

type Pt = { x: number; y: number };
type CamStatus = "off" | "starting" | "on" | "error";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.2/wasm";
const MODEL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";
const CANVAS_W = 640;
const CANVAS_H = 480;
const LOST_FRAMES = 6;

export function AirWriter() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const drawRef = useRef<HTMLCanvasElement>(null);
  const landmarkerRef = useRef<HandLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const rafRef = useRef<number>(0);
  const strokesRef = useRef<Pt[][]>([]);
  const currentRef = useRef<Pt[] | null>(null);
  const pinchRef = useRef(false);
  const lostRef = useRef(0);
  const smoothRef = useRef<Pt | null>(null);
  const lastVideoTimeRef = useRef(-1);

  const completionRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const revisionRef = useRef(0);
  const mountedRef = useRef(true);
  const cameraRevisionRef = useRef(0);
  const [prediction, setPrediction] = useState<CharacterPrediction | null>(null);
  const [recognition, setRecognition] = useState("Waiting for drawing");
  const [recognitionError, setRecognitionError] = useState<string | null>(null);
  const [pause, setPause] = useState(COMPLETION_PAUSE_MS);
  const pauseRef = useRef(COMPLETION_PAUSE_MS);

  const cancelRecognition = useCallback(() => {
    if (completionRef.current) clearTimeout(completionRef.current);
    completionRef.current = null;
    revisionRef.current++;
  }, []);

  const scheduleRecognition = useCallback(() => {
    cancelRecognition();
    setRecognition("Waiting for more strokes…");
    const revision = revisionRef.current;
    completionRef.current = setTimeout(async () => {
      completionRef.current = null;
      const canvas = drawRef.current;
      const ctx = canvas?.getContext("2d");
      if (!canvas || !ctx || !mountedRef.current) return;
      const pixels = preprocessDrawing(ctx.getImageData(0,0,canvas.width,canvas.height).data, canvas.width, canvas.height);
      if (!pixels) { setPrediction(null); setRecognition("Waiting for drawing"); return; }
      setRecognition("Recognizing…");
      setRecognitionError(null);
      try {
        const result = await predictCharacter(pixels);
        if (!mountedRef.current || revision !== revisionRef.current) return;
        setPrediction(result);
        setRecognition("Recognized");
      } catch (error) {
        if (!mountedRef.current || revision !== revisionRef.current) return;
        setPrediction(null);
        setRecognition("Recognition error");
        setRecognitionError(error instanceof Error ? error.message : "Could not recognize this drawing.");
      }
    }, pauseRef.current);
  }, [cancelRecognition]);

  const [cam, setCam] = useState<CamStatus>("off");
  const [hand, setHand] = useState(false);
  const [pinching, setPinching] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const redraw = useCallback(() => {
    const c = drawRef.current;
    if (!c) return;
    const ctx = c.getContext("2d");
    if (!ctx) return;
    const tokens = getComputedStyle(c);
    ctx.fillStyle = tokens.getPropertyValue("--drawing-paper").trim();
    ctx.fillRect(0, 0, c.width, c.height);
    ctx.strokeStyle = tokens.getPropertyValue("--drawing-ink").trim();
    ctx.lineWidth = 8;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const all = currentRef.current ? [...strokesRef.current, currentRef.current] : strokesRef.current;
    for (const s of all) {
      const first = s[0];
      if (!first) continue;
      ctx.beginPath();
      ctx.moveTo(first.x, first.y);
      if (s.length === 1) ctx.lineTo(first.x + 0.1, first.y);
      for (let i = 1; i < s.length - 1; i++) {
        const point = s[i], next = s[i+1];
        if (!point || !next) continue;
        ctx.quadraticCurveTo(point.x, point.y, (point.x+next.x)/2, (point.y+next.y)/2);
      }
      const last = s.at(-1);
      if (s.length > 1 && last) ctx.lineTo(last.x, last.y);
      ctx.stroke();
    }
  }, []);

  useEffect(() => {
    redraw();
  }, [redraw]);

  const endStroke = () => {
    if (currentRef.current && currentRef.current.length > 0) strokesRef.current.push(currentRef.current);
    currentRef.current = null;
    smoothRef.current = null;
  };

  const loop = useCallback(() => {
    const video = videoRef.current;
    const lm = landmarkerRef.current;
    const ov = overlayRef.current;
    if (!video || !lm || !ov) return;
    if (video.readyState >= 2 && video.currentTime !== lastVideoTimeRef.current) {
      lastVideoTimeRef.current = video.currentTime;
      let res: ReturnType<HandLandmarker["detectForVideo"]>;
      try {
        res = lm.detectForVideo(video, performance.now());
      } catch (cause) {
        cameraRevisionRef.current++;
        streamRef.current?.getTracks().forEach(track => track.stop());
        streamRef.current = null;
        video.srcObject = null;
        pinchRef.current = false;
        endStroke();
        redraw();
        scheduleRecognition();
        setHand(false);
        setPinching(false);
        setCam("error");
        setError(cause instanceof Error ? cause.message : "Hand tracking stopped. Restart the camera.");
        return;
      }
      const octx = ov.getContext("2d");
      if (!octx) return;
      const width = video.videoWidth || CANVAS_W;
      const height = video.videoHeight || CANVAS_H;
      if (ov.width !== width) ov.width = width;
      if (ov.height !== height) ov.height = height;
      octx.clearRect(0, 0, ov.width, ov.height);
      const pts = res.landmarks?.[0] as { x: number; y: number }[] | undefined;
      const tip = pts?.[8];
      if (pts && tip && pts[4] && pts[0] && pts[9]) {
        lostRef.current = 0;
        setHand(true);
        const was = pinchRef.current;
        const raw = visiblePoint(tip,width,height);
        const now = Boolean(raw) && pinchState(pts,width,height,was);
        pinchRef.current = now;
        setPinching(now);
        // Landmarks over video (video is mirrored via CSS, overlay too).
        const tokens = getComputedStyle(ov);
        octx.fillStyle = tokens.getPropertyValue("--success").trim();
        for (const p of pts) {
          octx.beginPath();
          octx.arc(p.x * ov.width, p.y * ov.height, 3, 0, Math.PI * 2);
          octx.fill();
        }
        octx.fillStyle = tokens.getPropertyValue(now ? "--destructive" : "--cursor").trim();
        octx.beginPath();
        octx.arc(tip.x * ov.width, tip.y * ov.height, 8, 0, Math.PI * 2);
        octx.fill();

        // Mirror x so drawing matches what the user sees.
        const prev = smoothRef.current;
        const sp = raw && prev ? { x: prev.x * 0.5 + raw.x * 0.5, y: prev.y * 0.5 + raw.y * 0.5 } : raw;
        smoothRef.current = sp;
        if (now && sp) {
          if (!was) {
            cancelRecognition();
            setPrediction(null);
            setRecognitionError(null);
            setRecognition("Drawing…");
          }
          if (!currentRef.current) currentRef.current = [];
          currentRef.current.push(sp);
          redraw();
        } else if (was) {
          endStroke();
          redraw();
          scheduleRecognition();
        }
      } else {
        // Break immediately so reacquisition never draws across an unseen motion.
        if (currentRef.current) { endStroke(); redraw(); }
        smoothRef.current = null;
        lostRef.current++;
        if (lostRef.current >= LOST_FRAMES) {
          setHand(false);
          setPinching(false);
          if (pinchRef.current || currentRef.current) {
            pinchRef.current = false;
            endStroke();
            redraw();
            scheduleRecognition();
          }
        }
      }
    }
    rafRef.current = requestAnimationFrame(loop);
  }, [redraw, cancelRecognition, scheduleRecognition]);

  const stop = useCallback(() => {
    cameraRevisionRef.current++;
    lastVideoTimeRef.current = -1;
    lostRef.current = 0;
    cancelAnimationFrame(rafRef.current);
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    pinchRef.current = false;
    const hadStroke = Boolean(currentRef.current?.length);
    endStroke();
    redraw();
    if (hadStroke) scheduleRecognition();
    overlayRef.current?.getContext("2d")?.clearRect(0, 0, 9999, 9999);
    setHand(false);
    setPinching(false);
    setCam("off");
  }, [redraw, scheduleRecognition]);

  const start = async () => {
    const revision = ++cameraRevisionRef.current;
    const isCurrent = () => mountedRef.current && revision === cameraRevisionRef.current;
    setError(null);
    setCam("starting");
    try {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("This browser does not support camera access.");
      if (!landmarkerRef.current) {
        const { FilesetResolver, HandLandmarker } = await import("@mediapipe/tasks-vision");
        const fs = await FilesetResolver.forVisionTasks(WASM);
        const landmarker = await HandLandmarker.createFromOptions(fs, {
          baseOptions: { modelAssetPath: MODEL, delegate: "GPU" },
          runningMode: "VIDEO",
          numHands: 1,
        });
        if (!isCurrent()) { landmarker.close(); return; }
        landmarkerRef.current = landmarker;
      }
      if (!isCurrent()) return;
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
      const v = videoRef.current;
      if (!v || !isCurrent()) { stream.getTracks().forEach(t => t.stop()); return; }
      streamRef.current = stream;
      v.srcObject = stream;
      await v.play();
      if (!isCurrent()) { stream.getTracks().forEach(t => t.stop()); return; }
      setCam("on");
      lastVideoTimeRef.current = -1;
      rafRef.current = requestAnimationFrame(loop);
    } catch (e) {
      if (!isCurrent()) return;
      const err = e as DOMException;
      const msg =
        err.name === "NotAllowedError"
          ? "Camera permission was denied. Allow camera access in your browser settings."
          : err.name === "NotFoundError"
            ? "No camera was found on this device."
            : err.name === "NotReadableError"
              ? "The camera is in use by another application."
              : err.message || "Could not start the camera.";
      setError(msg);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      if (videoRef.current) videoRef.current.srcObject = null;
      setCam("error");
    }
  };

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      cameraRevisionRef.current++;
      cancelRecognition();
      cancelAnimationFrame(rafRef.current);
      streamRef.current?.getTracks().forEach(t => t.stop());
      landmarkerRef.current?.close();
      landmarkerRef.current = null;
    };
  }, [cancelRecognition]);

  useEffect(() => {
    void loadCharacterModel().catch(error => {
      if (mountedRef.current) {
        setRecognition("Recognition error");
        setRecognitionError(error instanceof Error ? error.message : "Could not load the trained model.");
      }
    });
  }, []);

  const clear = () => {
    cancelRecognition();
    setPrediction(null);
    setRecognitionError(null);
    setRecognition("Waiting for drawing");
    smoothRef.current = null;
    strokesRef.current = [];
    currentRef.current = pinchRef.current ? [] : null;
    redraw();
  };

  const camLabel = { off: "Disconnected", starting: "Connecting…", on: "Connected", error: "Error" }[cam];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-center gap-3">
        <Button onClick={start} disabled={cam === "on" || cam === "starting"}>
          Start Camera
        </Button>
        <Button variant="outline" onClick={stop} disabled={cam !== "on" && cam !== "starting"}>
          Stop Camera
        </Button>
        <Button variant="outline" onClick={clear}>
          Clear Canvas
        </Button>
      </div>

      <div className="flex flex-wrap items-center justify-center gap-6 text-sm">
        <Status label="Camera" value={camLabel} ok={cam === "on"} />
        <Status label="Hand" value={cam !== "on" ? "—" : hand ? "Detected" : "Not detected"} ok={cam === "on" && hand} />
        <Status label="Pen" value={pinching ? "Writing" : "Up"} ok={pinching} />
      </div>

      <p className="text-center text-sm font-medium text-foreground">
        Pinch your thumb and index finger to start writing.
      </p>
      {error && <p className="text-center text-sm text-destructive" role="alert">{error}</p>}

      <section aria-label="Character recognition" className="space-y-3 text-center">
        <p role="status" aria-live="polite" className="text-sm text-muted-foreground">{recognition}</p>
        {recognitionError && <p role="alert" className="text-sm text-destructive">{recognitionError}</p>}
        {prediction && (
          <div className="space-y-2">
            <p className="text-sm text-muted-foreground">Recognized Character</p>
            <p className="text-5xl font-semibold text-foreground">{prediction.character}</p>
            <p className="text-sm text-foreground">Confidence: {(prediction.confidence * 100).toFixed(1)}%</p>
            <p className="text-xs text-muted-foreground">Model probability, not guaranteed correctness.</p>
            <p className="text-sm text-muted-foreground">Top 3: {prediction.top3.map(p => `${p.character} ${(p.confidence*100).toFixed(1)}%`).join(" · ")}</p>
          </div>
        )}
        <label className="inline-flex flex-wrap items-center justify-center gap-2 text-sm text-muted-foreground">
          Completion pause
          <input aria-label="Completion pause in seconds" type="number" min="0.3" max="3" step="0.1" value={pause/1000}
            className="w-20 rounded-md border border-input bg-background px-2 py-1 text-foreground"
            onChange={event => {
              const seconds = Number(event.target.value);
              if (!Number.isFinite(seconds)) return;
              const value = Math.max(300,Math.min(3000,Math.round(seconds*1000)));
              pauseRef.current = value;
              setPause(value);
              if (completionRef.current) scheduleRecognition();
            }} />
          seconds
        </label>
      </section>

      <div className="grid gap-6 md:grid-cols-2">
        <section className="rounded-xl border border-border bg-card p-3">
          <h2 className="mb-2 text-sm font-semibold text-muted-foreground">Webcam</h2>
          <div className="relative aspect-[4/3] overflow-hidden rounded-lg bg-muted">
            <video ref={videoRef} playsInline muted className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
            <canvas ref={overlayRef} className="absolute inset-0 h-full w-full -scale-x-100 object-cover" />
            {cam !== "on" && (
              <div className="absolute inset-0 flex items-center justify-center text-sm text-muted-foreground">
                {cam === "starting" ? "Loading hand tracking…" : "Camera is off"}
              </div>
            )}
          </div>
        </section>
        <section className="rounded-xl border border-border bg-card p-3">
          <h2 className="mb-2 text-sm font-semibold text-muted-foreground">Canvas</h2>
          <canvas
            ref={drawRef}
            width={CANVAS_W}
            height={CANVAS_H}
            aria-label="Air writing canvas"
            className="aspect-[4/3] w-full rounded-lg border border-border bg-background"
          />
        </section>
      </div>
    </div>
  );
}

function Status({ label, value, ok }: { label: string; value: string; ok: boolean }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full border border-border bg-card px-3 py-1">
      <span className={`h-2 w-2 rounded-full ${ok ? "bg-success" : "bg-muted-foreground/40"}`} />
      <span className="text-muted-foreground">{label}:</span>
      <span className="font-medium text-foreground">{value}</span>
    </span>
  );
}
