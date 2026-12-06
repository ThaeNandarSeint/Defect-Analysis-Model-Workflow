import {
  ActionIcon, Alert, Anchor, Button, Card, Code, Group, Menu, NumberInput, Progress, ScrollArea, SegmentedControl, Select, SimpleGrid,
  Stack, Switch, Table, Text, TextInput, Title, Tooltip as MTooltip,
} from "@mantine/core";
import {
  IconAlertTriangle, IconCircleCheck, IconCircleX, IconDownload, IconInfoCircle, IconPlayerPlay, IconPlayerStop, IconRefresh, IconTrash,
} from "@tabler/icons-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useDatasetVersions } from "../api/datasets";
import {
  isActiveRun, runFileUrl, useDeleteRun, useHardware, useRefreshHardware, useResumeRun, useRunMetrics, useStartTraining, useStopRun,
  useTrainingRuns,
} from "../api/training";
import type { EpochMetrics, HardwareInfo, TrainingConfig, TrainingRun } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";
import { ago, bytes, duration } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

const DEFAULTS: TrainingConfig = {
  epochs: 50, batch_size: 4, grad_accum_steps: 4, learning_rate: 1e-4, image_size: 512, device: "auto", early_stopping_patience: 10,
  precision: "auto", use_ema: true, num_workers: 2, seed: 42, keep_resume_checkpoint: false,
};
const num = (v: string | number, d: number) => (typeof v === "number" ? v : Number(v) || d);
const pct = (x: number | null | undefined) => (x == null ? "–" : `${(x * 100).toFixed(1)}`);

export function ProjectTraining() {
  const { project } = useOutletContext<ProjectCtx>();
  const runs = useTrainingRuns(project.id);
  const [selected, setSelected] = useState<string | null>(null);
  const list = runs.data ?? [];
  useEffect(() => { if (!selected && list.length) setSelected(list[0].id); }, [list, selected]);
  const shown = list.find((r) => r.id === selected);
  return (
    <Stack gap="lg">
      <SimpleGrid cols={{ base: 1, lg: 3 }}>
        <HardwareCard />
        <div style={{ gridColumn: "span 2" }}><NewRunCard projectId={project.id} initial={{ ...DEFAULTS, ...project.training_config }} onStarted={setSelected} /></div>
      </SimpleGrid>
      <Card>
        <Title order={5} mb="sm">Runs</Title>
        <RunsTable projectId={project.id} runs={list} selected={selected} onSelect={setSelected} />
      </Card>
      {shown && <RunDetail projectId={project.id} run={shown} />}
    </Stack>
  );
}

const CHECK_ICON = {
  ok: <IconCircleCheck size={16} color="var(--mantine-color-teal-5)" aria-label="OK" />,
  info: <IconInfoCircle size={16} color="var(--mantine-color-gray-5)" aria-label="Note" />,
  warning: <IconAlertTriangle size={16} color="var(--mantine-color-yellow-5)" aria-label="Warning" />,
  error: <IconCircleX size={16} color="var(--mantine-color-red-5)" aria-label="Blocking" />,
};

function HardwareCard() {
  const hw = useHardware();
  const refresh = useRefreshHardware();
  const h = hw.data;
  return (
    <Card>
      <Group justify="space-between" mb="xs">
        <Title order={5}>This machine</Title>
        <MTooltip label="Check again (e.g. after installing PyTorch)">
          <ActionIcon variant="subtle" onClick={() => refresh.mutate()} loading={refresh.isPending} aria-label="Re-check hardware"><IconRefresh size={16} /></ActionIcon>
        </MTooltip>
      </Group>
      {!h ? <Text size="sm" c="dimmed">Checking hardware…</Text> : (
        <Stack gap={8}>
          <Group gap="lg">
            <div><Text size="xs" c="dimmed" tt="uppercase" fw={600}>Device</Text><Text fz={22} fw={600}>{h.device.toUpperCase()}</Text></div>
            <div><Text size="xs" c="dimmed" tt="uppercase" fw={600}>Memory</Text><Text fz={22} fw={600}>{bytes(h.memory_bytes)}</Text></div>
            <div><Text size="xs" c="dimmed" tt="uppercase" fw={600}>Disk free</Text><Text fz={22} fw={600}>{bytes(h.disk_free_bytes)}</Text></div>
          </Group>
          <Text size="xs" c="dimmed">{h.cpu}{h.torch ? ` · PyTorch ${h.torch.version}` : ""}{h.packages.rfdetr ? ` · rfdetr ${h.packages.rfdetr}` : ""}</Text>
          {h.checks.map((c) => (
            <Group key={c.key} gap={8} wrap="nowrap" align="flex-start">
              <span style={{ flexShrink: 0, marginTop: 2 }}>{CHECK_ICON[c.level]}</span>
              <Text size="sm">{c.message}</Text>
            </Group>
          ))}
        </Stack>
      )}
    </Card>
  );
}

function NewRunCard({ projectId, initial, onStarted }: { projectId: string; initial: TrainingConfig; onStarted: (id: string) => void }) {
  const versions = useDatasetVersions(projectId);
  const hw = useHardware();
  const start = useStartTraining(projectId);
  const [cfg, setCfg] = useState<TrainingConfig>(initial);
  const [note, setNote] = useState("");
  const ready = (versions.data ?? []).filter((v) => v.status === "ready");
  const [vid, setVid] = useState<string | null>(null);
  useEffect(() => { if (!vid && ready.length) setVid(ready[0].id); }, [ready, vid]);
  const set = (p: Partial<TrainingConfig>) => setCfg({ ...cfg, ...p });
  const h: HardwareInfo | undefined = hw.data;
  const sizeOk = cfg.image_size % 32 === 0;
  return (
    <Card h="100%">
      <Title order={5} mb={4}>Train RF-DETR Small</Title>
      <Text size="sm" c="dimmed" mb="md">Trains on a frozen dataset version. You can stop after any epoch and resume later from its checkpoint.</Text>
      {ready.length === 0 ? (
        <Alert color="gray" icon={<IconInfoCircle size={16} />}>
          No ready dataset version yet. <Anchor component={Link} to={`/projects/${projectId}/datasets`}>Build one in Datasets</Anchor>.
        </Alert>
      ) : (
        <Stack gap="sm">
          <SimpleGrid cols={{ base: 2, md: 4 }}>
            <Select label="Dataset" value={vid} onChange={setVid} allowDeselect={false}
              data={ready.map((v) => ({ value: v.id, label: `v${v.version} · ${v.counts.train_images}/${v.counts.val_images}/${v.counts.test_images} img` }))} />
            <NumberInput label="Epochs" min={1} max={1000} value={cfg.epochs} onChange={(v) => set({ epochs: Math.trunc(num(v, 50)) })} />
            <NumberInput label="Batch size" min={1} value={cfg.batch_size} onChange={(v) => set({ batch_size: Math.trunc(num(v, 4)) })} />
            <NumberInput label="Grad accumulation" min={1} value={cfg.grad_accum_steps} onChange={(v) => set({ grad_accum_steps: Math.trunc(num(v, 4)) })} />
            <NumberInput label="Learning rate" min={0} step={0.00001} decimalScale={6} value={cfg.learning_rate} onChange={(v) => set({ learning_rate: num(v, 1e-4) })} />
            <NumberInput label="Image size" min={128} max={2048} step={32} value={cfg.image_size} error={sizeOk ? undefined : "Multiple of 32"}
              onChange={(v) => set({ image_size: Math.trunc(num(v, 512)) })} />
            <NumberInput label="Early stopping (epochs)" min={1} placeholder="off" value={cfg.early_stopping_patience ?? ""}
              onChange={(v) => set({ early_stopping_patience: v === "" ? null : Math.trunc(num(v, 10)) })} />
            <Stack gap={4}>
              <Text size="sm" fw={500}>Device</Text>
              <SegmentedControl size="xs" value={cfg.device} onChange={(v) => set({ device: v as TrainingConfig["device"] })} data={["auto", "mps", "cuda", "cpu"]} />
            </Stack>
          </SimpleGrid>
          <Group gap="xl">
            <Switch size="sm" label="EMA weights" checked={cfg.use_ema} onChange={(e) => set({ use_ema: e.currentTarget.checked })} />
            <Switch size="sm" label="Full precision (fp32)" checked={cfg.precision === "fp32"} onChange={(e) => set({ precision: e.currentTarget.checked ? "fp32" : "auto" })} />
            <Switch size="sm" label="Keep resume checkpoint when done" checked={cfg.keep_resume_checkpoint}
              onChange={(e) => set({ keep_resume_checkpoint: e.currentTarget.checked })} />
          </Group>
          <Text size="xs" c="dimmed">
            Effective batch {cfg.batch_size * cfg.grad_accum_steps}.
            {h && <> Suggested for {h.device.toUpperCase()}: batch {h.recommended.batch_size} × accumulation {h.recommended.grad_accum_steps}.{" "}
              <Anchor size="xs" onClick={() => set({ batch_size: h.recommended.batch_size, grad_accum_steps: h.recommended.grad_accum_steps })}>Use</Anchor></>}
            {" "}Mixed precision is used on MPS/CUDA unless full precision is on; turn it on if losses go NaN.
          </Text>
          <Group align="flex-end">
            <TextInput flex={1} placeholder="Note (optional)" value={note} onChange={(e) => setNote(e.currentTarget.value)} />
            <MTooltip label={h && !h.ready ? "Fix the blocking hardware checks first" : ""} disabled={!h || h.ready}>
              <Button leftSection={<IconPlayerPlay size={16} />} disabled={!vid || !sizeOk || !h?.ready} loading={start.isPending}
                onClick={() => vid && start.mutate({ dataset_version_id: vid, config: cfg, note }, { onSuccess: (r) => { setNote(""); onStarted(r.run.id); } })}>
                Start training
              </Button>
            </MTooltip>
          </Group>
        </Stack>
      )}
    </Card>
  );
}

function RunProgress({ r }: { r: TrainingRun }) {
  const inEpoch = r.live.batches ? (r.live.batch ?? 0) / r.live.batches : 0;
  const frac = r.epochs_total ? Math.min(1, (r.epochs_done + (r.status === "running" ? inEpoch : 0)) / r.epochs_total) : 0;
  return (
    <Stack gap={4} w={180}>
      <Group justify="space-between">
        <Text size="xs">epoch {r.epochs_done}/{r.epochs_total}</Text>
        {r.status === "running" && r.live.batches ? <Text size="xs" c="dimmed">batch {r.live.batch}/{r.live.batches}</Text> : null}
      </Group>
      <Progress size="sm" value={frac * 100} animated={r.status === "running"} />
    </Stack>
  );
}

function RunsTable({ projectId, runs, selected, onSelect }: { projectId: string; runs: TrainingRun[]; selected: string | null; onSelect: (id: string) => void }) {
  const stop = useStopRun(projectId);
  const resume = useResumeRun(projectId);
  const del = useDeleteRun(projectId);
  if (!runs.length) return <Text size="sm" c="dimmed">No training runs yet.</Text>;
  return (
    <Table highlightOnHover verticalSpacing="sm">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Run</Table.Th><Table.Th>Status</Table.Th><Table.Th>Progress</Table.Th>
          <Table.Th ta="right">Best val mAP 50:95</Table.Th><Table.Th>Time</Table.Th><Table.Th />
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {runs.map((r) => (
          <Table.Tr key={r.id} onClick={() => onSelect(r.id)} style={{ cursor: "pointer" }} bg={r.id === selected ? "var(--mantine-color-dark-5)" : undefined}>
            <Table.Td>
              <Text fw={600}>#{r.number} <Text span size="sm" c="dimmed" fw={400}>on dataset v{r.dataset_version}</Text></Text>
              <Text size="xs" c="dimmed">{ago(r.created_at)}{r.device ? ` · ${r.device.toUpperCase()}` : ""}{r.resumes ? ` · resumed ${r.resumes}×` : ""}{r.note ? ` · ${r.note}` : ""}</Text>
            </Table.Td>
            <Table.Td>
              <StatusBadge status={r.status} />
              {r.status === "stopping" && <Text size="xs" c="dimmed" mt={2}>{r.stop_mode === "now" ? "stopping now" : "after this epoch"}</Text>}
              {r.early_stopped && <Text size="xs" c="dimmed" mt={2}>early stopped</Text>}
            </Table.Td>
            <Table.Td><RunProgress r={r} /></Table.Td>
            <Table.Td ta="right">
              <Text fw={600}>{pct(r.best_metric)}</Text>
              {r.best_epoch && <Text size="xs" c="dimmed">epoch {r.best_epoch}</Text>}
            </Table.Td>
            <Table.Td>
              <Text size="sm">{duration(r.train_seconds)}</Text>
              {r.status === "running" && r.live.eta_seconds != null && <Text size="xs" c="dimmed">~{duration(r.live.eta_seconds)} left</Text>}
            </Table.Td>
            <Table.Td onClick={(e) => e.stopPropagation()}>
              <Group gap={4} justify="flex-end" wrap="nowrap">
                {(r.status === "running" || r.status === "queued" || (r.status === "stopping" && r.stop_mode !== "now")) && (
                  <Menu position="bottom-end">
                    <Menu.Target><Button size="compact-sm" variant="light" color="yellow" leftSection={<IconPlayerStop size={14} />}>Stop</Button></Menu.Target>
                    <Menu.Dropdown>
                      {r.status !== "stopping" && <Menu.Item onClick={() => stop.mutate({ id: r.id, mode: "after_epoch" })}>After this epoch (keeps its progress)</Menu.Item>}
                      <Menu.Item color="red" onClick={() => stop.mutate({ id: r.id, mode: "now" })}>Now (loses the current epoch)</Menu.Item>
                    </Menu.Dropdown>
                  </Menu>
                )}
                {(r.status === "stopped" || r.status === "failed") && (
                  <Button size="compact-sm" variant="light" leftSection={<IconPlayerPlay size={14} />} loading={resume.isPending}
                    onClick={() => resume.mutate({ id: r.id })}>{r.resumable ? "Resume" : "Restart"}</Button>
                )}
                {r.status === "succeeded" && r.resumable && (
                  <Button size="compact-sm" variant="subtle" onClick={() => {
                    const n = Number(prompt(`Train run #${r.number} longer: total epochs (more than ${r.epochs_done})`, String(r.epochs_done + 10)));
                    if (n > r.epochs_done) resume.mutate({ id: r.id, epochs: n });
                  }}>Train longer</Button>
                )}
                {r.files.best && (
                  <MTooltip label={`Best weights (${bytes(r.files.best.bytes)})`}>
                    <ActionIcon variant="subtle" component="a" href={runFileUrl(r.id, "best")} aria-label="Download best weights"><IconDownload size={16} /></ActionIcon>
                  </MTooltip>
                )}
                <MTooltip label="Delete run and its checkpoints">
                  <ActionIcon variant="subtle" color="red" disabled={isActiveRun(r)} aria-label="Delete run"
                    onClick={() => confirm(`Delete run #${r.number} and its checkpoints?`) && del.mutate(r.id)}><IconTrash size={16} /></ActionIcon>
                </MTooltip>
              </Group>
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

const S1 = "var(--viz-series-1)";
const S2 = "var(--viz-series-2)";

/** One measure family per chart (never two y-scales): losses together, mAPs together. Crosshair tooltip + legend. */
function MetricChart({ title, data, series, best, format }: {
  title: string; data: EpochMetrics[]; series: { key: keyof EpochMetrics; name: string; color: string }[];
  best?: number | null; format: (v: number) => string;
}) {
  const present = series.filter((s) => data.some((d) => d[s.key] != null));
  return (
    <Card>
      <Group justify="space-between" mb="xs">
        <Text size="sm" fw={600}>{title}</Text>
        {best ? <Text size="xs" c="dimmed">dashed line = best epoch ({best})</Text> : null}
      </Group>
      {data.length === 0 || present.length === 0 ? <Text size="sm" c="dimmed" py="xl" ta="center">Appears after the first epoch.</Text> : (
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={data} margin={{ left: 0, right: 16, top: 4, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
            <XAxis dataKey="epoch" type="number" domain={[1, "dataMax"]} allowDecimals={false} tick={{ fill: "var(--viz-text-secondary)", fontSize: 11 }}
              axisLine={false} tickLine={false} />
            <YAxis width={44} tick={{ fill: "var(--viz-text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} tickFormatter={format} />
            <Tooltip cursor={{ stroke: "var(--mantine-color-dark-3)" }}
              contentStyle={{ background: "var(--mantine-color-dark-7)", border: "1px solid var(--mantine-color-dark-4)", borderRadius: 8, fontSize: 12 }}
              labelStyle={{ color: "var(--mantine-color-text)" }} itemStyle={{ color: "var(--mantine-color-text)" }}
              labelFormatter={(e) => `Epoch ${e}`} formatter={(v: number, n: string) => [format(v), n]} />
            <Legend verticalAlign="top" align="right" height={22} iconType="plainline" iconSize={14}
              formatter={(v: string) => <span style={{ color: "var(--mantine-color-text)", fontSize: 12 }}>{v}</span>} />
            {best && <ReferenceLine x={best} stroke="var(--mantine-color-dark-2)" strokeDasharray="3 3" />}
            {present.map((s) => (
              <Line key={String(s.key)} dataKey={s.key as string} name={s.name} stroke={s.color} strokeWidth={2} dot={data.length <= 30 ? { r: 2.5 } : false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--mantine-color-body)" }} isAnimationActive={false} connectNulls />
            ))}
          </LineChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}

function RunDetail({ projectId, run }: { projectId: string; run: TrainingRun }) {
  const m = useRunMetrics(projectId, run);
  const data = useMemo(() => m.data ?? [], [m.data]);
  const last = data[data.length - 1];
  return (
    <Stack gap="md">
      <Group justify="space-between">
        <Title order={5}>Run #{run.number}</Title>
        <Text size="sm" c="dimmed">
          {run.config.epochs} epochs · batch {run.config.batch_size}×{run.config.grad_accum_steps} · lr {run.config.learning_rate} · {run.config.image_size}px
          {run.hardware.torch ? ` · torch ${run.hardware.torch}` : ""}
        </Text>
      </Group>
      {run.error && <Alert color="red" icon={<IconCircleX size={16} />} title="Training failed"><Code block>{run.error.slice(0, 1500)}</Code>
        {run.resumable && <Text size="sm" mt="xs">A checkpoint exists, so Resume continues from epoch {run.epochs_done}.</Text>}</Alert>}
      <SimpleGrid cols={{ base: 1, md: 2 }}>
        <MetricChart title="Validation mAP by epoch (higher is better)" data={data} best={run.best_epoch} format={(v) => (v * 100).toFixed(0)}
          series={[{ key: "map50_95", name: "mAP 50:95", color: S1 }, { key: "map50", name: "mAP 50", color: S2 }]} />
        <MetricChart title="Loss by epoch (lower is better)" data={data} format={(v) => v.toFixed(2)}
          series={[{ key: "train_loss", name: "train", color: S1 }, { key: "val_loss", name: "validation", color: S2 }]} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, md: 3 }}>
        <Card>
          <Text size="sm" fw={600} mb="xs">Latest epoch</Text>
          {!last ? <Text size="sm" c="dimmed">No epochs yet.</Text> : (
            <Table fz="sm" verticalSpacing={2}>
              <Table.Tbody>
                {Object.entries(last.raw).sort().map(([k, v]) => (
                  <Table.Tr key={k}><Table.Td c="dimmed">{k}</Table.Td><Table.Td ta="right" className="mono">{Number(v).toPrecision(4)}</Table.Td></Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
        </Card>
        <Card style={{ gridColumn: "span 2" }}>
          <Group justify="space-between" mb="xs">
            <Text size="sm" fw={600}>Output</Text>
            <Group gap="md">
              {Object.entries(run.files).map(([role, f]) => (
                <Anchor key={role} size="xs" href={runFileUrl(run.id, role)}>{f.name} ({bytes(f.bytes)})</Anchor>
              ))}
            </Group>
          </Group>
          <ScrollArea h={220} type="auto">
            <Code block fz={11}>{run.log_tail.length ? run.log_tail.join("\n") : "No output yet."}</Code>
          </ScrollArea>
        </Card>
      </SimpleGrid>
    </Stack>
  );
}
