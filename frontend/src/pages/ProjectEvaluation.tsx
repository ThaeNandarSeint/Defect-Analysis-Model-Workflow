import { Alert, Anchor, Badge, Button, Card, Code, Group, Progress, Select, SimpleGrid, Stack, Table, Text, Title, Tooltip as MTooltip } from "@mantine/core";
import { IconAlertTriangle, IconCircleX, IconFlask, IconInfoCircle, IconPackage } from "@tabler/icons-react";
import { useEffect, useMemo, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { useEvaluateRun, useEvaluations, useModels, useRegisterModel } from "../api/models";
import { useTrainingRuns } from "../api/training";
import type { EvalMetrics, Evaluation } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";
import { ago } from "../lib/format";
import { classColor } from "../lib/palette";
import type { ProjectCtx } from "./ProjectDetail";

const pct = (x: number | null | undefined, d = 1) => (x == null ? "–" : `${(x * 100).toFixed(d)}`);
const TOOLTIP = {
  contentStyle: { background: "var(--mantine-color-dark-7)", border: "1px solid var(--mantine-color-dark-4)", borderRadius: 8, fontSize: 12 },
  labelStyle: { color: "var(--mantine-color-text)" }, itemStyle: { color: "var(--mantine-color-text)" },
};
const AXIS_TICK = { fill: "var(--viz-text-secondary)", fontSize: 11 };
const legendText = (v: string) => <span style={{ color: "var(--mantine-color-text)", fontSize: 12 }}>{v}</span>;

export function ProjectEvaluation() {
  const { project } = useOutletContext<ProjectCtx>();
  const evals = useEvaluations(project.id);
  const list = evals.data ?? [];
  const [selected, setSelected] = useState<string | null>(null);
  useEffect(() => { if (!selected && list.length) setSelected(list[0].id); }, [list, selected]);
  const shown = list.find((e) => e.id === selected);
  return (
    <Stack gap="lg">
      <NewEvaluationCard projectId={project.id} onStarted={setSelected} />
      <Card>
        <Title order={5} mb="sm">Evaluations</Title>
        <EvaluationsTable evals={list} selected={selected} onSelect={setSelected} />
      </Card>
      {shown && <EvaluationDetail projectId={project.id} ev={shown} />}
    </Stack>
  );
}

function NewEvaluationCard({ projectId, onStarted }: { projectId: string; onStarted: (id: string) => void }) {
  const runs = useTrainingRuns(projectId);
  const evaluate = useEvaluateRun(projectId);
  const ready = (runs.data ?? []).filter((r) => r.files.best);
  const [rid, setRid] = useState<string | null>(null);
  useEffect(() => { if (!rid && ready.length) setRid(ready[0].id); }, [ready, rid]);
  return (
    <Card>
      <Title order={5} mb={4}>Evaluate a trained model</Title>
      <Text size="sm" c="dimmed" mb="md">
        Runs the run's best weights over the <b>test split</b> of the dataset version it was trained on: images that took no part in training
        or in choosing the best epoch. Reports COCO mAP, per-class AP, precision/recall curves and a recommended confidence threshold.
      </Text>
      {ready.length === 0 ? (
        <Alert color="gray" icon={<IconInfoCircle size={16} />}>
          No trained weights yet. <Anchor component={Link} to={`/projects/${projectId}/training`}>Train a model</Anchor> first.
        </Alert>
      ) : (
        <Group align="flex-end">
          <Select label="Training run" w={360} value={rid} onChange={setRid} allowDeselect={false}
            data={ready.map((r) => ({ value: r.id, label: `#${r.number} · dataset v${r.dataset_version} · ${r.status} · best val mAP ${pct(r.best_metric)}` }))} />
          <Button leftSection={<IconFlask size={16} />} disabled={!rid} loading={evaluate.isPending}
            onClick={() => rid && evaluate.mutate({ runId: rid }, { onSuccess: (r) => onStarted(r.evaluation.id) })}>
            Evaluate on test split
          </Button>
        </Group>
      )}
    </Card>
  );
}

function EvaluationsTable({ evals, selected, onSelect }: { evals: Evaluation[]; selected: string | null; onSelect: (id: string) => void }) {
  if (!evals.length) return <Text size="sm" c="dimmed">No evaluations yet.</Text>;
  return (
    <Table highlightOnHover verticalSpacing="sm">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Model</Table.Th><Table.Th>Status</Table.Th><Table.Th ta="right">Test images</Table.Th>
          <Table.Th ta="right">mAP 50:95</Table.Th><Table.Th ta="right">mAP 50</Table.Th><Table.Th>When</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {evals.map((e) => (
          <Table.Tr key={e.id} onClick={() => onSelect(e.id)} style={{ cursor: "pointer" }} bg={e.id === selected ? "var(--mantine-color-dark-5)" : undefined}>
            <Table.Td>
              <Text fw={600}>Run #{e.run_number} <Text span size="sm" c="dimmed" fw={400}>on dataset v{e.dataset_version}</Text></Text>
              {e.model_kind === "synthetic" && <Badge size="xs" color="yellow" variant="light">synthetic model</Badge>}
            </Table.Td>
            <Table.Td>
              <StatusBadge status={e.status} />
              {e.job && e.job.status === "running" && <Progress mt={4} w={120} size="sm" value={e.job.total_items ? (e.job.processed_items / e.job.total_items) * 100 : 0} animated />}
            </Table.Td>
            <Table.Td ta="right">{e.num_images}</Table.Td>
            <Table.Td ta="right"><Text fw={600}>{pct(e.map50_95)}</Text></Table.Td>
            <Table.Td ta="right">{pct(e.map50)}</Table.Td>
            <Table.Td><Text size="sm">{ago(e.created_at)}</Text></Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

function Tile({ label, value, sub, hint }: { label: string; value: string; sub?: string; hint?: string }) {
  const body = (
    <Card padding="md">
      <Text size="xs" c="dimmed" tt="uppercase" fw={600}>{label}</Text>
      <Text fz={26} fw={600} lh={1.3}>{value}</Text>
      {sub && <Text size="xs" c="dimmed">{sub}</Text>}
    </Card>
  );
  return hint ? <MTooltip label={hint} multiline w={260}>{body}</MTooltip> : body;
}

function EvaluationDetail({ projectId, ev }: { projectId: string; ev: Evaluation }) {
  const models = useModels(projectId);
  const register = useRegisterModel(projectId);
  const registered = (models.data ?? []).find((m) => m.evaluation_id === ev.id);
  const m = ev.metrics as Partial<EvalMetrics>;
  if (ev.status === "failed") {
    return <Alert color="red" icon={<IconCircleX size={16} />} title="Evaluation failed"><Code block>{(ev.error ?? "").slice(0, 1500)}</Code></Alert>;
  }
  if (ev.status !== "succeeded" || !m.summary) {
    return <Card><Text size="sm" c="dimmed">Evaluating {ev.num_images} test images… results appear here when it finishes.</Text></Card>;
  }
  const s = m.summary;
  const at = m.at_threshold;
  return (
    <Stack gap="md">
      <Group justify="space-between">
        <Group gap="sm">
          <Title order={5}>Run #{ev.run_number} on dataset v{ev.dataset_version}</Title>
          <MTooltip label="Metrics come only from the dataset version's frozen test split.">
            <Badge variant="light" color="teal">held-out test split · {m.images} images · {m.boxes} boxes</Badge>
          </MTooltip>
        </Group>
        {registered ? (
          <Button component={Link} to={`/projects/${projectId}/models`} variant="light" leftSection={<IconPackage size={16} />}>
            Registered as v{registered.version}
          </Button>
        ) : (
          <Button leftSection={<IconPackage size={16} />} loading={register.isPending}
            onClick={() => register.mutate({ training_run_id: ev.training_run_id, evaluation_id: ev.id })}>
            Register model
          </Button>
        )}
      </Group>
      {ev.model_kind === "synthetic" && (
        <Alert color="yellow" icon={<IconAlertTriangle size={16} />} title="Synthetic model">
          These weights come from the stand-in trainer (CVF_TRAINER=fake), which only matches object colours. The numbers show the
          pipeline works; they say nothing about how RF-DETR would do on this data.
        </Alert>
      )}
      <SimpleGrid cols={{ base: 2, sm: 3, lg: 6 }}>
        <Tile label="mAP 50:95" value={pct(s.map50_95)} sub="COCO primary metric" hint="Mean average precision over IoU thresholds 0.50 to 0.95, all classes." />
        <Tile label="mAP 50" value={pct(s.map50)} sub="IoU ≥ 0.50" />
        <Tile label="mAP 75" value={pct(s.map75)} sub="IoU ≥ 0.75, tight boxes" />
        <Tile label="Recall @100" value={pct(s.ar100)} sub="AR, up to 100 detections" />
        <Tile label="Threshold" value={m.recommended_threshold?.toFixed(2) ?? "–"}
          sub={at ? `P ${pct(at.precision, 0)} · R ${pct(at.recall, 0)} · F1 ${pct(at.f1, 0)}` : undefined}
          hint="Confidence threshold with the best F1 on the test split (IoU 0.5, class must match). A starting point: raise it for fewer false alarms." />
        <Tile label="Latency" value={m.latency_ms ? `${m.latency_ms.mean.toFixed(0)} ms` : "–"}
          sub={m.latency_ms ? `p95 ${m.latency_ms.p95.toFixed(0)} ms per image` : undefined} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, md: 2 }}>
        <PrCurves m={m as EvalMetrics} />
        <ThresholdChart m={m as EvalMetrics} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, md: 2 }}>
        <PerClassTable m={m as EvalMetrics} />
        <ConfusionMatrix m={m as EvalMetrics} />
      </SimpleGrid>
    </Stack>
  );
}

function PrCurves({ m }: { m: EvalMetrics }) {
  const curves = m.pr_curves ?? [];
  const data = useMemo(() => {
    const rows = new Map<number, Record<string, number>>();
    for (const c of curves) for (const p of c.points) {
      const row = rows.get(p.recall) ?? { recall: p.recall };
      row[`c${c.index}`] = p.precision;
      rows.set(p.recall, row);
    }
    return [...rows.values()].sort((a, b) => a.recall - b.recall);
  }, [curves]);
  return (
    <Card>
      <Text size="sm" fw={600} mb="xs">Precision vs recall at IoU 0.50, by class</Text>
      {!curves.length ? <Text size="sm" c="dimmed" py="xl" ta="center">No test boxes to draw curves for.</Text> : (
        <ResponsiveContainer width="100%" height={240}>
          <LineChart data={data} margin={{ left: 0, right: 16, top: 4, bottom: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
            <XAxis dataKey="recall" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={AXIS_TICK} axisLine={false} tickLine={false}
              tickFormatter={(v: number) => `R ${(v * 100).toFixed(0)}`} />
            <YAxis width={40} domain={[0, 1]} tick={AXIS_TICK} axisLine={false} tickLine={false} tickFormatter={(v: number) => (v * 100).toFixed(0)} />
            <Tooltip {...TOOLTIP} cursor={{ stroke: "var(--mantine-color-dark-3)" }} labelFormatter={(r) => `Recall ${(Number(r) * 100).toFixed(0)}%`}
              formatter={(v: number, n: string) => [`${(v * 100).toFixed(1)}%`, `${n} precision`]} />
            <Legend verticalAlign="top" align="right" height={22} iconType="plainline" iconSize={14} formatter={legendText} />
            {curves.map((c) => (
              <Line key={c.index} dataKey={`c${c.index}`} name={c.name} stroke={classColor(c.index)} strokeWidth={2} dot={false}
                activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--mantine-color-body)" }} isAnimationActive={false} type="stepAfter" />
            ))}
          </LineChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}

function ThresholdChart({ m }: { m: EvalMetrics }) {
  const t = m.recommended_threshold;
  return (
    <Card>
      <Text size="sm" fw={600} mb="xs">Precision, recall and F1 by threshold <Text span size="xs" c="dimmed" fw={400}>· dashed = recommended {t.toFixed(2)}</Text></Text>
      <ResponsiveContainer width="100%" height={240}>
        <LineChart data={m.sweep} margin={{ left: 0, right: 16, top: 4, bottom: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--viz-grid)" />
          <XAxis dataKey="threshold" type="number" domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} tick={AXIS_TICK} axisLine={false} tickLine={false} />
          <YAxis width={40} domain={[0, 1]} tick={AXIS_TICK} axisLine={false} tickLine={false} tickFormatter={(v: number) => (v * 100).toFixed(0)} />
          <Tooltip {...TOOLTIP} cursor={{ stroke: "var(--mantine-color-dark-3)" }} labelFormatter={(x) => `Threshold ${Number(x).toFixed(2)}`}
            formatter={(v: number, n: string) => [`${(v * 100).toFixed(1)}%`, n]} />
          <Legend verticalAlign="top" align="right" height={22} iconType="plainline" iconSize={14} formatter={legendText} />
          <ReferenceLine x={t} stroke="var(--mantine-color-dark-2)" strokeDasharray="3 3" />
          {([["precision", "Precision", "var(--viz-series-1)"], ["recall", "Recall", "var(--viz-series-2)"], ["f1", "F1", "var(--viz-series-3)"]] as const).map(([k, n, c]) => (
            <Line key={k} dataKey={k} name={n} stroke={c} strokeWidth={2} dot={false} activeDot={{ r: 4, strokeWidth: 2, stroke: "var(--mantine-color-body)" }}
              isAnimationActive={false} />
          ))}
        </LineChart>
      </ResponsiveContainer>
    </Card>
  );
}

function Swatch({ index }: { index: number }) {
  return <span aria-hidden style={{ display: "inline-block", width: 10, height: 10, borderRadius: 2, background: classColor(index), marginRight: 8 }} />;
}

function PerClassTable({ m }: { m: EvalMetrics }) {
  const at = new Map((m.per_class_at_threshold ?? []).map((c) => [c.index, c]));
  return (
    <Card>
      <Text size="sm" fw={600} mb="xs">Per class</Text>
      <Table fz="sm" verticalSpacing={6}>
        <Table.Thead>
          <Table.Tr>
            <Table.Th>Class</Table.Th><Table.Th ta="right">Test boxes</Table.Th><Table.Th ta="right">AP 50:95</Table.Th><Table.Th ta="right">AP 50</Table.Th>
            <Table.Th ta="right">P @ {m.recommended_threshold.toFixed(2)}</Table.Th><Table.Th ta="right">R @ {m.recommended_threshold.toFixed(2)}</Table.Th>
          </Table.Tr>
        </Table.Thead>
        <Table.Tbody>
          {m.per_class.map((c) => {
            const a = at.get(c.index);
            return (
              <Table.Tr key={c.index}>
                <Table.Td style={{ whiteSpace: "nowrap" }}><Swatch index={c.index} />{c.name}</Table.Td>
                <Table.Td ta="right">{c.gt}</Table.Td>
                <Table.Td ta="right" fw={600}>{c.gt ? pct(c.ap50_95) : "–"}</Table.Td>
                <Table.Td ta="right">{c.gt ? pct(c.ap50) : "–"}</Table.Td>
                <Table.Td ta="right">{pct(a?.precision)}</Table.Td>
                <Table.Td ta="right">{pct(a?.recall)}</Table.Td>
              </Table.Tr>
            );
          })}
        </Table.Tbody>
      </Table>
      {m.per_class.some((c) => !c.gt) && <Text size="xs" c="dimmed" mt="xs">“–”: no boxes of that class in the test split, so it can't be scored.</Text>}
    </Card>
  );
}

/** Sequential single hue (blue), shaded by share of the row so each true class reads on its own scale. */
function ConfusionMatrix({ m }: { m: EvalMetrics }) {
  const { labels, matrix, threshold, iou } = m.confusion;
  const k = labels.length - 1;
  return (
    <Card>
      <Text size="sm" fw={600} mb={2}>Confusion matrix</Text>
      <Text size="xs" c="dimmed" mb="xs">Rows: true class · columns: predicted. At threshold {threshold.toFixed(2)}, IoU ≥ {iou}. Background row: false alarms · background column: missed objects.</Text>
      <div style={{ overflowX: "auto" }}>
        <table style={{ borderCollapse: "separate", borderSpacing: 2, fontSize: 12 }}>
          <thead>
            <tr>
              <th />
              {labels.map((l, j) => <th key={j} style={{ padding: "4px 8px", fontWeight: 500, color: "var(--viz-text-secondary)", textAlign: "center", maxWidth: 90 }}>{l}</th>)}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, i) => {
              const total = row.reduce((a, b) => a + b, 0);
              return (
                <tr key={i}>
                  <th style={{ padding: "4px 8px", fontWeight: 500, color: "var(--viz-text-secondary)", textAlign: "right" }}>{labels[i]}</th>
                  {row.map((v, j) => {
                    const share = total ? v / total : 0;
                    const dead = i === k && j === k;
                    const what = i === k ? `false alarm as ${labels[j]}` : j === k ? `${labels[i]} missed` : `true ${labels[i]} → predicted ${labels[j]}`;
                    return (
                      <MTooltip key={j} label={dead ? "Not defined" : `${what}: ${v}${total ? ` (${(share * 100).toFixed(0)}% of row)` : ""}`}>
                        <td style={{
                          minWidth: 52, height: 34, textAlign: "center", borderRadius: 4,
                          background: dead ? "transparent" : v ? `rgba(51,140,237,${0.12 + 0.6 * share})` : "var(--mantine-color-dark-5)",
                          color: "var(--mantine-color-text)", fontWeight: i === j && i < k ? 600 : 400,
                          outline: i === j && i < k ? "1px solid var(--mantine-color-dark-2)" : undefined,
                        }}>{dead ? "" : v}</td>
                      </MTooltip>
                    );
                  })}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </Card>
  );
}
