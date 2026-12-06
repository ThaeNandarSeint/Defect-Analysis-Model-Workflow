import {
  Alert, Button, Card, Code, Collapse, Group, NumberInput, Progress, SegmentedControl, Select, SimpleGrid, Stack, Switch, Table, Text,
  TextInput, Title, Tooltip,
} from "@mantine/core";
import { IconAdjustments, IconAlertTriangle, IconPlayerPlay, IconRobot } from "@tabler/icons-react";
import { useEffect, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { useAnnotationConfig, useAnnotationRuns, useAnnotationSummary, useSaveAnnotationConfig, useStartRun } from "../api/annotation";
import { useJobs } from "../api/hooks";
import type { AnnotationConfig, AnnotationProvider, AnnotationStatus, ProviderStatus } from "../api/types";
import { JobsTable } from "../components/JobsTable";
import { StatTile } from "../components/StatTile";
import { ago, num } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

// Status palette (reserved: never reused for categories). Always paired with a text label.
export const STATUS_COLOR: Record<AnnotationStatus, string> = { approved: "teal", needs_review: "yellow", rejected: "red", pending: "gray" };
export const STATUS_LABEL: Record<AnnotationStatus, string> = { approved: "Approved", needs_review: "Needs review", rejected: "Rejected", pending: "Pending" };
const ORDER: AnnotationStatus[] = ["approved", "needs_review", "pending", "rejected"];

const PROVIDERS: { value: AnnotationProvider; label: string; model: string; hint: string }[] = [
  { value: "qwen", label: "Qwen-VL (DashScope)", model: "qwen3-vl-plus", hint: "Open-vocabulary boxes from your class names and descriptions" },
  { value: "sam3", label: "SAM 3.1 (segmentation)", model: "facebook/sam3.1", hint: "Open-vocabulary masks per class name; boxes derived from masks" },
  { value: "vlmrun", label: "VLM Run detector", model: "microsoft/florence-2-base-ft", hint: "Fixed-vocabulary detectors (Florence od, RF-DETR COCO); labels are matched to your classes" },
];
const JUDGES: { value: AnnotationConfig["judge_provider"]; label: string; model: string }[] = [
  { value: "qwen", label: "Qwen-VL (DashScope)", model: "qwen-vl-max" },
  { value: "vlmrun", label: "VLM Run chat model", model: "qwen/qwen3.8-27b" },
];

export function needsKey(cfg: AnnotationConfig, providers: Record<string, ProviderStatus>): ProviderStatus[] {
  const key = cfg.provider === "sam3" ? (cfg.sam_backend === "vlmrun" ? "vlmrun" : "sam3_remote") : cfg.provider;
  const out = [providers[key]];
  if (cfg.judge_enabled) out.push(providers[cfg.judge_provider]);
  return out.filter((p, i, a) => p && !p.configured && a.findIndex((q) => q?.env === p.env) === i);
}

function ConfigForm({ value, onChange, providers }: { value: AnnotationConfig; onChange: (c: AnnotationConfig) => void; providers: Record<string, ProviderStatus> }) {
  const set = <K extends keyof AnnotationConfig>(k: K, v: AnnotationConfig[K]) => onChange({ ...value, [k]: v });
  const n = (v: string | number, d: number) => (typeof v === "number" ? v : Number(v) || d);
  const prov = PROVIDERS.find((p) => p.value === value.provider)!;
  const keyOk = (k: string) => providers[k]?.configured;
  return (
    <Stack gap="md">
      <SimpleGrid cols={{ base: 1, md: 3 }}>
        <Select label="Annotation provider" description={prov.hint} allowDeselect={false} value={value.provider}
          data={PROVIDERS.map((p) => ({ value: p.value, label: p.label }))}
          onChange={(v) => { const p = PROVIDERS.find((x) => x.value === v)!; onChange({ ...value, provider: p.value, model: p.model }); }} />
        <TextInput label="Model" description={value.provider === "qwen" ? "DashScope model id" : "VLM Run gateway model id"}
          value={value.model} onChange={(e) => set("model", e.currentTarget.value)} disabled={value.provider === "sam3" && value.sam_backend === "remote"} />
        <NumberInput label="Parallel requests" min={1} max={16} value={value.concurrency} onChange={(v) => set("concurrency", n(v, 4))} />
      </SimpleGrid>
      {value.provider === "qwen" && (
        <Stack gap={4}>
          <Text size="sm" fw={500}>Coordinate format</Text>
          <SegmentedControl size="xs" w="fit-content" value={value.coord_mode} onChange={(v) => set("coord_mode", v as AnnotationConfig["coord_mode"])}
            data={[{ value: "auto", label: "Auto" }, { value: "rel1000", label: "0–1000 (Qwen3)" }, { value: "abs_resized", label: "Pixels (Qwen2.5)" }]} />
        </Stack>
      )}
      {value.provider === "vlmrun" && (
        <SimpleGrid cols={{ base: 1, md: 3 }}>
          <Select label="Gateway method" allowDeselect={false} value={value.vlmrun_method} onChange={(v) => set("vlmrun_method", v as "od" | "detect")}
            data={[{ value: "od", label: "od (Florence-2)" }, { value: "detect", label: "detect (RF-DETR, COCO classes)" }]} />
          <Alert color="gray" variant="light" p="xs" style={{ gridColumn: "span 2" }}>
            <Text size="xs">These detectors don't take your class list. They work when your classes are things they already know (e.g. COCO). For custom objects, use SAM 3.1 or Qwen.</Text>
          </Alert>
        </SimpleGrid>
      )}
      {value.provider === "sam3" && (
        <SimpleGrid cols={{ base: 1, md: 4 }}>
          <Stack gap={4}>
            <Text size="sm" fw={500}>Backend</Text>
            <SegmentedControl size="xs" value={value.sam_backend}
              onChange={(v) => onChange({ ...value, sam_backend: v as "vlmrun" | "remote", model: v === "vlmrun" ? "facebook/sam3.1" : "sam3.1" })}
              data={[{ value: "vlmrun", label: "VLM Run (hosted)" }, { value: "remote", label: "Self-hosted GPU" }]} />
            <Text size="xs" c={keyOk(value.sam_backend === "vlmrun" ? "vlmrun" : "sam3_remote") ? "dimmed" : "yellow"}>
              {value.sam_backend === "vlmrun" ? "Needs VLMRUN_API_KEY" : "Needs SAM_REMOTE_URL (tools/sam3_server)"}
            </Text>
          </Stack>
          <NumberInput label="Min SAM score" min={0} max={1} step={0.05} decimalScale={2} value={value.sam_score_threshold}
            onChange={(v) => set("sam_score_threshold", n(v, 0.4))} />
          <Switch mt="lg" label="Also prompt with aliases" checked={value.sam_use_aliases} onChange={(e) => set("sam_use_aliases", e.currentTarget.checked)} />
          <Switch mt="lg" label="Store masks" checked={value.store_masks} onChange={(e) => set("store_masks", e.currentTarget.checked)} />
        </SimpleGrid>
      )}
      <SimpleGrid cols={{ base: 1, md: 3 }}>
        <Switch mt="lg" label="AI judge enabled" checked={value.judge_enabled} onChange={(e) => set("judge_enabled", e.currentTarget.checked)} />
        <Select label="Judge provider" disabled={!value.judge_enabled} allowDeselect={false} value={value.judge_provider}
          data={JUDGES.map((j) => ({ value: j.value, label: j.label }))}
          onChange={(v) => { const j = JUDGES.find((x) => x.value === v)!; onChange({ ...value, judge_provider: j.value, judge_model: j.model }); }} />
        <TextInput label="Judge model" description="A chat VLM, different from the annotator" disabled={!value.judge_enabled}
          value={value.judge_model} onChange={(e) => set("judge_model", e.currentTarget.value)} />
      </SimpleGrid>
      <Title order={6} mt="xs">Decision thresholds</Title>
      <SimpleGrid cols={{ base: 2, md: 4 }}>
        <Switch mt="lg" label="Auto-approve" checked={value.auto_approve_enabled} onChange={(e) => set("auto_approve_enabled", e.currentTarget.checked)} />
        <NumberInput label="Auto-approve at judge conf ≥" min={0} max={1} step={0.05} decimalScale={2} value={value.auto_approve_confidence}
          onChange={(v) => set("auto_approve_confidence", n(v, 0.85))} />
        <NumberInput label="Auto-reject at judge conf ≥" min={0} max={1} step={0.05} decimalScale={2} value={value.auto_reject_confidence}
          onChange={(v) => set("auto_reject_confidence", n(v, 0.85))} />
        <NumberInput label="Max image side (px)" min={448} max={4096} step={64} value={value.max_image_side} onChange={(v) => set("max_image_side", n(v, 1280))} />
        <NumberInput label="Duplicate IoU (same class)" min={0.1} max={1} step={0.05} decimalScale={2} value={value.duplicate_iou} onChange={(v) => set("duplicate_iou", n(v, 0.85))} />
        <NumberInput label="Overlap IoU (different classes)" min={0.1} max={1} step={0.05} decimalScale={2} value={value.cross_class_iou} onChange={(v) => set("cross_class_iou", n(v, 0.85))} />
        <NumberInput label="Min box size (px)" min={1} value={value.min_box_size_px} onChange={(v) => set("min_box_size_px", n(v, 4))} />
        <NumberInput label="Review boxes covering ≥ (of image)" min={0.1} max={1} step={0.05} decimalScale={2} value={value.max_box_area_frac}
          onChange={(v) => set("max_box_area_frac", n(v, 0.95))} />
      </SimpleGrid>
      <Text size="xs" c="dimmed">
        Geometry checks run first and are deterministic. The judge only decides boxes that pass them; anything it is unsure about goes to human review.
      </Text>
    </Stack>
  );
}

function StatusBar({ counts }: { counts: Partial<Record<AnnotationStatus, number>> }) {
  const total = ORDER.reduce((s, k) => s + (counts[k] ?? 0), 0);
  if (!total) return <Text size="xs" c="dimmed">—</Text>;
  return (
    <Progress.Root size={10}>
      {ORDER.map((k) => (counts[k] ?? 0) > 0 && (
        <Tooltip key={k} label={`${STATUS_LABEL[k]}: ${counts[k]}`}>
          <Progress.Section value={((counts[k] ?? 0) / total) * 100} color={STATUS_COLOR[k]} />
        </Tooltip>
      ))}
    </Progress.Root>
  );
}

export function ProjectAnnotate() {
  const { project } = useOutletContext<ProjectCtx>();
  const { data: cfgResp } = useAnnotationConfig(project.id);
  const { data: jobs } = useJobs(project.id);
  const annJobs = (jobs ?? []).filter((j) => j.type === "annotation");
  const running = annJobs.some((j) => j.status === "queued" || j.status === "running");
  const { data: sum } = useAnnotationSummary(project.id, running);
  const { data: runs } = useAnnotationRuns(project.id, running);
  const save = useSaveAnnotationConfig(project.id);
  const start = useStartRun(project.id);
  const [cfg, setCfg] = useState<AnnotationConfig | null>(null);
  const [showCfg, setShowCfg] = useState(false);
  const [scope, setScope] = useState("unannotated");
  useEffect(() => { if (cfgResp && !cfg) setCfg(cfgResp.config); }, [cfgResp, cfg]);

  const missing = cfgResp ? needsKey(cfgResp.config, cfgResp.providers) : [];
  const configured = cfgResp && missing.length === 0;
  const a = sum?.annotations;
  const imgs = sum?.images;
  const scopeCount = scope === "unannotated" ? imgs?.unannotated : scope === "failed" ? imgs?.failed : (imgs?.unannotated ?? 0) + (imgs?.failed ?? 0);
  const dirty = cfg && cfgResp && JSON.stringify(cfg) !== JSON.stringify(cfgResp.config);

  return (
    <Stack gap="lg">
      {missing.length > 0 && (
        <Alert color="yellow" icon={<IconAlertTriangle size={16} />} title="Provider credentials missing">
          Add {missing.map((m, i) => <span key={m.env}>{i > 0 && " and "}<Code>{m.env}</Code></span>)} to the <Code>.env</Code> file in the
          repository root, then restart the API and worker.
          {missing.some((m) => m.env === "SAM_REMOTE_URL") && <> See <Code>tools/sam3_server/README.md</Code> to run SAM 3.1 on your own GPU.</>}
        </Alert>
      )}
      {project.classes.length === 0 && (
        <Alert color="yellow" icon={<IconAlertTriangle size={16} />}>Add object classes first, in the <Link to="../classes">Classes</Link> tab.</Alert>
      )}

      <SimpleGrid cols={{ base: 2, md: 5 }}>
        <StatTile label="Images annotated" value={imgs ? num(imgs.annotated) : "—"} hint={imgs ? `${num(imgs.unannotated)} to go · ${num(imgs.failed)} failed` : undefined} />
        <StatTile label="Approved" value={a ? num(a.approved) : "—"} />
        <StatTile label="Needs review" value={a ? num(a.needs_review + a.pending) : "—"} hint={a?.pending ? `${num(a.pending)} pending` : undefined} />
        <StatTile label="Rejected" value={a ? num(a.rejected) : "—"} />
        <StatTile label="Images with missed objects" value={sum ? num(sum.images_with_missed_objects) : "—"} hint={sum ? `${num(sum.images_reviewed)} images reviewed` : undefined} />
      </SimpleGrid>

      <Card>
        <Group justify="space-between" align="flex-end">
          <Stack gap={6}>
            <Title order={5}>Run auto-annotation</Title>
            <Text size="sm" c="dimmed">
              {cfg ? <>Annotator <b>{cfg.model}</b>{cfg.provider === "sam3" ? ` (${cfg.sam_backend === "vlmrun" ? "via VLM Run" : "self-hosted"})` : ""}
                {cfg.judge_enabled ? <>, judge <b>{cfg.judge_model}</b></> : ", no judge"}. </> : null}
              Runs are incremental: annotated images are never re-sent unless you select them for re-annotation.
            </Text>
            <SegmentedControl size="xs" value={scope} onChange={setScope} w="fit-content"
              data={[{ value: "unannotated", label: `Unannotated (${imgs?.unannotated ?? 0})` }, { value: "failed", label: `Failed (${imgs?.failed ?? 0})` },
                     { value: "unannotated_and_failed", label: "Both" }]} />
          </Stack>
          <Group>
            <Button variant="subtle" leftSection={<IconAdjustments size={16} />} onClick={() => setShowCfg((s) => !s)}>Settings</Button>
            <Button leftSection={<IconPlayerPlay size={16} />} loading={start.isPending}
              disabled={!configured || running || !scopeCount || !project.classes.length || !!dirty}
              onClick={() => start.mutate({ scope })}>
              {running ? "Running…" : `Annotate ${scopeCount ?? 0} image(s)`}
            </Button>
          </Group>
        </Group>
        {dirty && <Text size="xs" c="yellow" mt="xs">Save settings before starting a run.</Text>}
        <Collapse in={showCfg}>
          {cfg && (
            <Stack mt="lg">
              <ConfigForm value={cfg} onChange={setCfg} providers={cfgResp!.providers} />
              <Group justify="flex-end">
                <Button variant="default" onClick={() => cfgResp && setCfg(cfgResp.config)} disabled={!dirty}>Reset</Button>
                <Button onClick={() => save.mutate(cfg)} loading={save.isPending} disabled={!dirty}>Save settings</Button>
              </Group>
            </Stack>
          )}
        </Collapse>
      </Card>

      {annJobs.length > 0 && <Card><Title order={5} mb="sm">Annotation jobs</Title><JobsTable jobs={annJobs} projectId={project.id} /></Card>}

      <SimpleGrid cols={{ base: 1, lg: 2 }}>
        <Card>
          <Group justify="space-between" mb="sm">
            <Title order={5}>By class</Title>
            <Group gap="md">
              {ORDER.map((k) => (
                <Group key={k} gap={4}><div style={{ width: 10, height: 10, borderRadius: 2, background: `var(--mantine-color-${STATUS_COLOR[k]}-6)` }} />
                  <Text size="xs" c="dimmed">{STATUS_LABEL[k]}</Text></Group>
              ))}
            </Group>
          </Group>
          <Table>
            <Table.Thead><Table.Tr><Table.Th>Class</Table.Th><Table.Th w="45%">Status mix</Table.Th>
              {ORDER.map((k) => <Table.Th key={k} ta="right">{STATUS_LABEL[k]}</Table.Th>)}</Table.Tr></Table.Thead>
            <Table.Tbody>
              {sum?.per_class.map((c) => (
                <Table.Tr key={c.class_id}>
                  <Table.Td><Group gap={6} wrap="nowrap"><div style={{ width: 10, height: 10, borderRadius: 2, background: c.color }} /><Text size="sm" style={{ whiteSpace: "nowrap" }}>{c.name}</Text></Group></Table.Td>
                  <Table.Td><StatusBar counts={c} /></Table.Td>
                  {ORDER.map((k) => <Table.Td key={k} ta="right"><Text size="sm" className="tabular-nums">{num(c[k] ?? 0)}</Text></Table.Td>)}
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
          <Group justify="flex-end" mt="md">
            <Button component={Link} to="../review" variant="light" leftSection={<IconRobot size={16} />}>Open review</Button>
          </Group>
        </Card>
        <Card>
          <Title order={5} mb="sm">Runs</Title>
          {!runs?.length ? <Text size="sm" c="dimmed">No runs yet.</Text> : (
            <Table>
              <Table.Thead><Table.Tr><Table.Th>When</Table.Th><Table.Th>Models</Table.Th><Table.Th ta="right">Images</Table.Th><Table.Th ta="right">Approved</Table.Th><Table.Th ta="right">Review</Table.Th><Table.Th ta="right">Rejected</Table.Th></Table.Tr></Table.Thead>
              <Table.Tbody>
                {runs.map((r) => (
                  <Table.Tr key={r.id}>
                    <Table.Td><Text size="sm">{ago(r.created_at)}</Text><Text size="xs" c="dimmed">{r.scope}</Text></Table.Td>
                    <Table.Td><Text size="xs">{r.model}</Text><Text size="xs" c="dimmed">{r.judge_model ? `judge ${r.judge_model}` : "no judge"}</Text></Table.Td>
                    <Table.Td ta="right"><Text size="sm" className="tabular-nums">{num(r.stats.ok ?? 0)}{r.stats.failed ? ` (+${r.stats.failed} failed)` : ""}</Text></Table.Td>
                    <Table.Td ta="right" className="tabular-nums">{num(r.stats.approved ?? 0)}</Table.Td>
                    <Table.Td ta="right" className="tabular-nums">{num((r.stats.needs_review ?? 0) + (r.stats.pending ?? 0))}</Table.Td>
                    <Table.Td ta="right" className="tabular-nums">{num(r.stats.rejected ?? 0)}</Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Card>
      </SimpleGrid>
    </Stack>
  );
}
