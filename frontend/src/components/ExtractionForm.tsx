import { NumberInput, SimpleGrid } from "@mantine/core";
import type { ExtractionConfig } from "../api/types";

export function ExtractionForm({ value, onChange }: { value: ExtractionConfig; onChange: (v: ExtractionConfig) => void }) {
  const set = <K extends keyof ExtractionConfig>(k: K, v: ExtractionConfig[K]) => onChange({ ...value, [k]: v });
  const n = (v: string | number, fallback: number) => (typeof v === "number" ? v : Number(v) || fallback);
  return (
    <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="sm">
      <NumberInput label="Sample every (seconds)" description="One candidate frame per interval" min={0.05} step={0.25} decimalScale={2}
        value={value.interval_seconds} onChange={(v) => set("interval_seconds", n(v, 1))} />
      <NumberInput label="Max frames per video" description="Empty = no cap" min={1}
        value={value.max_frames ?? ""} onChange={(v) => set("max_frames", v === "" ? null : n(v, 500))} />
      <NumberInput label="Near-duplicate threshold" description="Hash distance (0–64); 0 disables, ~6 is typical" min={0} max={64}
        value={value.dedup_hamming_threshold} onChange={(v) => set("dedup_hamming_threshold", n(v, 6))} />
      <NumberInput label="Compare against last N frames" min={1} max={256}
        value={value.dedup_window} onChange={(v) => set("dedup_window", n(v, 8))} />
      <NumberInput label="Min sharpness" description="Laplacian variance; 0 disables blur filter (try 50–100)" min={0}
        value={value.min_sharpness} onChange={(v) => set("min_sharpness", n(v, 0))} />
      <NumberInput label="JPEG quality" min={50} max={100}
        value={value.jpeg_quality} onChange={(v) => set("jpeg_quality", n(v, 92))} />
      <NumberInput label="Start at (s)" min={0} decimalScale={2}
        value={value.start_seconds} onChange={(v) => set("start_seconds", n(v, 0))} />
      <NumberInput label="End at (s)" description="Empty = end of video" min={0} decimalScale={2}
        value={value.end_seconds ?? ""} onChange={(v) => set("end_seconds", v === "" ? null : n(v, 0))} />
    </SimpleGrid>
  );
}
