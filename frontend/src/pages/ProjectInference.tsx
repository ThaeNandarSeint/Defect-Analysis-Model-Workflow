import { Alert, Anchor, Badge, Button, Card, FileButton, Group, SegmentedControl, Select, SimpleGrid, Slider, Stack, Text } from "@mantine/core";
import { IconAlertTriangle, IconCamera, IconInfoCircle, IconPhoto, IconPlayerStop, IconUpload, IconVideo } from "@tabler/icons-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useOutletContext, useSearchParams } from "react-router-dom";
import { predictImage, streamUrl, useModels } from "../api/models";
import type { Detection, ModelVersion, PredictResult } from "../api/types";
import { drawDetections } from "../lib/draw";
import { classColor } from "../lib/palette";
import type { ProjectCtx } from "./ProjectDetail";

type Mode = "image" | "video" | "webcam";
const STREAM_MAX_SIDE = 640; // frames are downscaled before sending: fast to encode and send, plenty for a detector
const IMAGE_FLOOR = 0.05; // single images are scored once at a low threshold; the slider then filters in the browser
const VIEW_H = 480;

interface Stats { fps: number | null; modelMs: number | null; roundTripMs: number | null; loadMs: number | null; frames: number }
const NO_STATS: Stats = { fps: null, modelMs: null, roundTripMs: null, loadMs: null, frames: 0 };

export function ProjectInference() {
  const { project } = useOutletContext<ProjectCtx>();
  const models = useModels(project.id);
  const [params, setParams] = useSearchParams();
  const usable = useMemo(() => (models.data ?? []).filter((m) => m.stage !== "archived" || m.id === params.get("model")), [models.data, params]);
  const fallback = usable.find((m) => m.stage === "production") ?? usable[0];
  const model = usable.find((m) => m.id === params.get("model")) ?? fallback;
  const [mode, setMode] = useState<Mode>("image");
  const [threshold, setThreshold] = useState(0.25);
  useEffect(() => { if (model) setThreshold(model.recommended_threshold ?? 0.25); }, [model?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  if (models.isLoading) return null;
  if (!model) {
    return (
      <Alert color="gray" icon={<IconInfoCircle size={16} />}>
        No registered model yet. Register one from <Anchor component={Link} to={`/projects/${project.id}/evaluation`}>Evaluation</Anchor>, then try it here.
      </Alert>
    );
  }
  return (
    <Stack gap="lg">
      <Card>
        <Group align="flex-end" gap="xl" wrap="wrap">
          <Select label="Model" w={320} value={model.id} allowDeselect={false} onChange={(v) => v && setParams({ model: v })}
            data={usable.map((m) => ({ value: m.id, label: `v${m.version}${m.name ? ` · ${m.name}` : ""} · ${m.stage}${m.kind === "synthetic" ? " · synthetic" : ""}` }))} />
          <Stack gap={4}>
            <Text size="sm" fw={500}>Source</Text>
            <SegmentedControl value={mode} onChange={(v) => setMode(v as Mode)} data={[
              { value: "image", label: <Group gap={6} wrap="nowrap"><IconPhoto size={14} />Image</Group> },
              { value: "video", label: <Group gap={6} wrap="nowrap"><IconVideo size={14} />Video</Group> },
              { value: "webcam", label: <Group gap={6} wrap="nowrap"><IconCamera size={14} />Webcam</Group> },
            ]} />
          </Stack>
          <Stack gap={4} w={280}>
            <Group justify="space-between">
              <Text size="sm" fw={500}>Confidence threshold</Text>
              <Text size="sm" className="mono">{threshold.toFixed(2)}</Text>
            </Group>
            <Slider min={0.05} max={0.95} step={0.05} value={threshold} onChange={setThreshold} label={null}
              marks={model.recommended_threshold != null ? [{ value: model.recommended_threshold, label: "recommended" }] : []} mb="md" />
          </Stack>
        </Group>
        {model.kind === "synthetic" && (
          <Alert mt="sm" color="yellow" icon={<IconAlertTriangle size={16} />} py={8}>
            Synthetic stand-in model: it finds saturated colour blobs, nothing more. Use it to check the pipeline, not to judge detection quality.
          </Alert>
        )}
      </Card>
      {mode === "image" ? <ImageMode key={model.id} model={model} threshold={threshold} /> : <StreamMode key={`${model.id}-${mode}`} model={model} mode={mode} threshold={threshold} />}
    </Stack>
  );
}

function Viewer({ children, canvasRef, empty }: { children: React.ReactNode; canvasRef: React.RefObject<HTMLCanvasElement | null>; empty?: React.ReactNode }) {
  return (
    <div style={{ position: "relative", height: VIEW_H, background: "#000", borderRadius: 8, overflow: "hidden" }}>
      {children}
      <canvas ref={canvasRef} style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none" }} />
      {empty && <div style={{ position: "absolute", inset: 0, display: "grid", placeItems: "center" }}>{empty}</div>}
    </div>
  );
}

function SidePanel({ model, dets, stats, streaming }: { model: ModelVersion; dets: Detection[]; stats: Stats; streaming: boolean }) {
  const counts = new Map<number, number>();
  for (const d of dets) counts.set(d.c, (counts.get(d.c) ?? 0) + 1);
  const fmt = (v: number | null, unit: string) => (v == null ? "–" : `${v.toFixed(0)}${unit}`);
  return (
    <Stack gap="md">
      <SimpleGrid cols={streaming ? 3 : 2}>
        {streaming && <Metric label="FPS" value={stats.fps == null ? "–" : stats.fps.toFixed(1)} />}
        <Metric label="Model" value={fmt(stats.modelMs, " ms")} />
        <Metric label="Round trip" value={fmt(stats.roundTripMs, " ms")} />
      </SimpleGrid>
      {stats.loadMs != null && <Text size="xs" c="dimmed">First request loaded the model in {(stats.loadMs / 1000).toFixed(1)} s.</Text>}
      <div>
        <Text size="xs" c="dimmed" tt="uppercase" fw={600} mb={6}>Detections ({dets.length})</Text>
        <Stack gap={6}>
          {model.class_names.map((name, i) => (
            <Group key={i} justify="space-between" wrap="nowrap">
              <Group gap={8} wrap="nowrap">
                <span aria-hidden style={{ width: 10, height: 10, borderRadius: 2, background: classColor(i), flexShrink: 0 }} />
                <Text size="sm" truncate>{name}</Text>
              </Group>
              <Text size="sm" fw={600} c={counts.get(i) ? undefined : "dimmed"}>{counts.get(i) ?? 0}</Text>
            </Group>
          ))}
        </Stack>
      </div>
    </Stack>
  );
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <Text size="xs" c="dimmed" tt="uppercase" fw={600}>{label}</Text>
      <Text fz={22} fw={600}>{value}</Text>
    </div>
  );
}

function useRedrawOnResize(redraw: () => void) {
  useEffect(() => {
    window.addEventListener("resize", redraw);
    return () => window.removeEventListener("resize", redraw);
  }, [redraw]);
}

// ---------------------------------------------------------------------------------------------------------- image ---
function ImageMode({ model, threshold }: { model: ModelVersion; threshold: number }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [stats, setStats] = useState<Stats>(NO_STATS);

  useEffect(() => {
    if (!file) return;
    const u = URL.createObjectURL(file);
    setUrl(u);
    setResult(null);
    setError(null);
    setBusy(true);
    const t0 = performance.now();
    predictImage(model.id, file, IMAGE_FLOOR)
      .then((r) => { setResult(r); setStats({ fps: null, modelMs: r.inference_ms, roundTripMs: performance.now() - t0, loadMs: r.load_ms, frames: 1 }); })
      .catch((e: Error) => setError(e.message))
      .finally(() => setBusy(false));
    return () => URL.revokeObjectURL(u);
  }, [file, model.id]);

  const shown = useMemo(() => (result?.detections ?? []).filter((d) => d.score >= threshold), [result, threshold]);
  const redraw = useCallback(() => {
    if (canvasRef.current && result) drawDetections(canvasRef.current, shown, result.width, result.height);
  }, [shown, result]);
  useEffect(redraw, [redraw]);
  useRedrawOnResize(redraw);

  return (
    <SimpleGrid cols={{ base: 1, lg: 4 }}>
      <Card style={{ gridColumn: "span 3" }} p="sm">
        <Viewer canvasRef={canvasRef} empty={!url && (
          <Stack align="center" gap="xs">
            <Text c="dimmed" size="sm">Choose an image to run the model on.</Text>
            <FileButton onChange={setFile} accept="image/jpeg,image/png,image/webp,image/bmp">
              {(p) => <Button {...p} leftSection={<IconUpload size={16} />}>Choose image</Button>}
            </FileButton>
          </Stack>
        )}>
          {url && <img src={url} alt="Input" style={{ width: "100%", height: "100%", objectFit: "contain" }} onLoad={redraw} />}
        </Viewer>
        {url && (
          <Group mt="sm" justify="space-between">
            <Text size="sm" c="dimmed">{busy ? "Running the model… (the first request also loads it)" : file?.name}</Text>
            <FileButton onChange={setFile} accept="image/jpeg,image/png,image/webp,image/bmp">
              {(p) => <Button {...p} size="xs" variant="light" leftSection={<IconUpload size={14} />}>Another image</Button>}
            </FileButton>
          </Group>
        )}
        {error && <Alert mt="sm" color="red">{error}</Alert>}
      </Card>
      <Card><SidePanel model={model} dets={shown} stats={stats} streaming={false} /></Card>
    </SimpleGrid>
  );
}

// ------------------------------------------------------------------------------------------------ video / webcam ---
/** Stop-and-wait: send one downscaled JPEG frame, wait for its detections, then send the next one. The frame rate
 * follows the model's real speed and frames never queue up behind a slow model. */
function StreamMode({ model, mode, threshold }: { model: ModelVersion; mode: "video" | "webcam"; threshold: number }) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const frameRef = useRef({ w: 0, h: 0, sentAt: 0, lastReply: 0 });
  const timerRef = useRef<number | null>(null);
  const thresholdRef = useRef(threshold);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [running, setRunning] = useState(false);
  const [dets, setDets] = useState<Detection[]>([]);
  const [stats, setStats] = useState<Stats>(NO_STATS);
  const [error, setError] = useState<string | null>(null);
  const [waiting, setWaiting] = useState(false);

  const stop = useCallback(() => {
    if (timerRef.current) window.clearTimeout(timerRef.current);
    timerRef.current = null;
    wsRef.current?.close();
    wsRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (videoRef.current && mode === "webcam") videoRef.current.srcObject = null;
    setRunning(false);
    setWaiting(false);
  }, [mode]);
  useEffect(() => stop, [stop]);
  useEffect(() => () => { if (videoUrl) URL.revokeObjectURL(videoUrl); }, [videoUrl]);

  useEffect(() => {
    thresholdRef.current = threshold;
    if (wsRef.current?.readyState === WebSocket.OPEN) wsRef.current.send(JSON.stringify({ threshold }));
  }, [threshold]);

  const sendFrame = useCallback(() => {
    const ws = wsRef.current;
    const v = videoRef.current;
    if (!ws || ws.readyState !== WebSocket.OPEN || !v) return;
    if (v.readyState < 2 || v.paused || v.ended || !v.videoWidth) { // nothing new to show: check again shortly
      timerRef.current = window.setTimeout(sendFrame, 150);
      return;
    }
    const s = Math.min(1, STREAM_MAX_SIDE / Math.max(v.videoWidth, v.videoHeight));
    const w = Math.round(v.videoWidth * s), h = Math.round(v.videoHeight * s);
    const off = document.createElement("canvas");
    off.width = w;
    off.height = h;
    off.getContext("2d")!.drawImage(v, 0, 0, w, h);
    off.toBlob((blob) => {
      if (!blob || wsRef.current !== ws || ws.readyState !== WebSocket.OPEN) return;
      frameRef.current.w = w;
      frameRef.current.h = h;
      frameRef.current.sentAt = performance.now();
      ws.send(blob);
    }, "image/jpeg", 0.8);
  }, []);

  const start = useCallback(async () => {
    setError(null);
    setDets([]);
    setStats(NO_STATS);
    const v = videoRef.current;
    if (!v) return;
    if (mode === "webcam") {
      try {
        const ms = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        streamRef.current = ms;
        v.srcObject = ms;
        await v.play();
      } catch (e) {
        setError(`Camera unavailable: ${(e as Error).message}. Allow camera access for this page and try again.`);
        return;
      }
    } else {
      await v.play().catch(() => undefined);
    }
    const ws = new WebSocket(streamUrl(model.id));
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;
    setRunning(true);
    setWaiting(true);
    ws.onopen = () => { ws.send(JSON.stringify({ threshold: thresholdRef.current })); frameRef.current.lastReply = 0; sendFrame(); };
    ws.onmessage = (ev) => {
      if (wsRef.current !== ws) return;
      const r = JSON.parse(ev.data as string) as PredictResult & { error?: string };
      const now = performance.now();
      const f = frameRef.current;
      setWaiting(false);
      if (r.error) {
        setError(r.error);
      } else {
        setError(null);
        setDets(r.detections);
        if (canvasRef.current) drawDetections(canvasRef.current, r.detections, f.w, f.h);
        const dt = f.lastReply ? now - f.lastReply : 0;
        setStats((p) => ({
          fps: dt ? (p.fps == null ? 1000 / dt : 0.8 * p.fps + 0.2 * (1000 / dt)) : p.fps,
          modelMs: r.inference_ms, roundTripMs: now - f.sentAt, loadMs: r.load_ms ?? p.loadMs, frames: p.frames + 1,
        }));
      }
      f.lastReply = now;
      sendFrame();
    };
    ws.onerror = () => setError("Connection to the inference server failed.");
    ws.onclose = () => { if (wsRef.current === ws) stop(); };
  }, [mode, model.id, sendFrame, stop]);

  const redraw = useCallback(() => {
    const f = frameRef.current;
    if (canvasRef.current && f.w) drawDetections(canvasRef.current, dets, f.w, f.h);
  }, [dets]);
  useRedrawOnResize(redraw);
  // A paused video keeps its frame; resuming restarts the loop's frame checks on its own.
  const pickVideo = (file: File | null) => {
    if (!file) return;
    stop();
    setVideoUrl(URL.createObjectURL(file));
    setDets([]);
    canvasRef.current?.getContext("2d")?.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
  };

  const needsVideo = mode === "video" && !videoUrl;
  return (
    <SimpleGrid cols={{ base: 1, lg: 4 }}>
      <Card style={{ gridColumn: "span 3" }} p="sm">
        <Viewer canvasRef={canvasRef} empty={needsVideo ? (
          <Stack align="center" gap="xs">
            <Text c="dimmed" size="sm">Choose a video file; detections run on the frames as it plays.</Text>
            <FileButton onChange={pickVideo} accept="video/*">{(p) => <Button {...p} leftSection={<IconUpload size={16} />}>Choose video</Button>}</FileButton>
          </Stack>
        ) : mode === "webcam" && !running ? <Text c="dimmed" size="sm">Press Start camera. Frames are sent to the local API only.</Text> : undefined}>
          <video ref={videoRef} src={mode === "video" ? videoUrl ?? undefined : undefined} muted playsInline loop={mode === "video"} controls={mode === "video" && !!videoUrl}
            style={{ width: "100%", height: "100%", objectFit: "contain", display: needsVideo ? "none" : "block" }} />
        </Viewer>
        <Group mt="sm" justify="space-between">
          <Group gap="sm">
            {running ? (
              <Button color="yellow" variant="light" leftSection={<IconPlayerStop size={16} />} onClick={stop}>Stop</Button>
            ) : (
              <Button leftSection={mode === "webcam" ? <IconCamera size={16} /> : <IconVideo size={16} />} disabled={needsVideo} onClick={start}>
                {mode === "webcam" ? "Start camera" : "Play with detection"}
              </Button>
            )}
            {mode === "video" && videoUrl && (
              <FileButton onChange={pickVideo} accept="video/*">{(p) => <Button {...p} variant="subtle" size="sm">Another video</Button>}</FileButton>
            )}
          </Group>
          <Group gap="xs">
            {running && <Badge color={waiting ? "gray" : "teal"} variant="light">{waiting ? "loading model…" : "live"}</Badge>}
            {running && <Text size="xs" c="dimmed">{stats.frames} frames · sent at ≤{STREAM_MAX_SIDE}px</Text>}
          </Group>
        </Group>
        {error && <Alert mt="sm" color="red">{error}</Alert>}
      </Card>
      <Card><SidePanel model={model} dets={dets} stats={stats} streaming /></Card>
    </SimpleGrid>
  );
}
