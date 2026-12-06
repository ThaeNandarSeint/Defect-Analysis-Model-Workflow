import {
  ActionIcon, Alert, Anchor, Button, Card, Checkbox, Code, CopyButton, Group, Menu, NumberInput, Progress,
  SegmentedControl, SimpleGrid, Stack, Switch, Table, Text, TextInput, Title, Tooltip as MTooltip,
} from "@mantine/core";
import { useDebouncedValue } from "@mantine/hooks";
import {
  IconAlertTriangle, IconCheck, IconCircleX, IconCopy, IconDownload, IconFileCode, IconInfoCircle, IconPlus, IconStack2, IconTrash,
} from "@tabler/icons-react";
import { useMemo, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, LabelList, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import {
  downloadUrl, manifestUrl, useAddExports, useBuildVersion, useDatasetPreview, useDatasetVersions, useDeleteVersion,
} from "../api/datasets";
import type { DatasetConfig, DatasetReport, DatasetVersion, DatasetWarning, ExportFormat, SplitName } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";
import { ago, bytes } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

const SPLITS: SplitName[] = ["train", "val", "test"];
const SPLIT_COLOR: Record<SplitName, string> = { train: "var(--viz-series-1)", val: "var(--viz-series-2)", test: "var(--viz-series-3)" };
const FORMATS: { value: ExportFormat; label: string; hint: string }[] = [
  { value: "rfdetr", label: "RF-DETR", hint: "train/ valid/ test/ with _annotations.coco.json (used for training)" },
  { value: "coco", label: "COCO", hint: "images/<split>/ + annotations/instances_<split>.json, masks as RLE" },
  { value: "yolo", label: "YOLO", hint: "images/ labels/ data.yaml (normalized cx cy w h)" },
];
const DEFAULTS: DatasetConfig = {
  splits: { train: 0.7, val: 0.2, test: 0.1 }, seed: 42, split_strategy: "balanced", export_formats: ["coco", "rfdetr"],
  min_box_size_px: 4, include_negative_images: true, negatives_require_review: true, require_image_review: false, include_masks: true,
};
const num = (v: string | number, d: number) => (typeof v === "number" ? v : Number(v) || d);
const pct = (x: number) => `${Math.round(x * 100)}%`;

export function ProjectDatasets() {
  const { project } = useOutletContext<ProjectCtx>();
  const [cfg, setCfg] = useState<DatasetConfig>({ ...DEFAULTS, ...project.dataset_config });
  const [note, setNote] = useState("");
  const splitSum = cfg.splits.train + cfg.splits.val + cfg.splits.test;
  const valid = Math.abs(splitSum - 1) < 1e-6 && cfg.export_formats.length > 0;
  const [debounced] = useDebouncedValue(cfg, 350);
  const preview = useDatasetPreview(project.id, valid ? debounced : null);
  const versions = useDatasetVersions(project.id);
  const build = useBuildVersion(project.id);
  const [selected, setSelected] = useState<string | null>(null);
  const shown = versions.data?.find((v) => v.id === selected);
  const nextN = (versions.data?.[0]?.version ?? 0) + 1;
  const p = preview.data;
  const stale = preview.isFetching || debounced !== cfg;

  return (
    <Stack gap="lg">
      <Card>
        <Group justify="space-between" mb="md">
          <div>
            <Title order={5}>Build a dataset version</Title>
            <Text size="sm" c="dimmed">
              A version freezes the approved boxes, the image list and the split. Building again with the same data gives back the same version.
            </Text>
          </div>
        </Group>
        <SimpleGrid cols={{ base: 1, lg: 2 }} spacing="xl">
          <ConfigForm cfg={cfg} setCfg={setCfg} splitSum={splitSum} />
          <Stack gap="sm">
            {preview.error && <Alert color="red" icon={<IconCircleX size={16} />}>{(preview.error as Error).message}</Alert>}
            {p && <PreviewSummary report={p.report} dim={stale} />}
            <TextInput placeholder="Note (optional), e.g. 'after reviewing video 3'" value={note} onChange={(e) => setNote(e.currentTarget.value)} />
            <Group justify="space-between">
              <Text size="xs" c="dimmed" className="mono">{p ? `manifest ${p.manifest_hash.slice(0, 12)}` : ""}</Text>
              {p?.existing_version ? (
                <Group gap="xs">
                  <Text size="sm" c="dimmed">Identical to v{p.existing_version}</Text>
                  <Button variant="light" disabled={!valid || stale} loading={build.isPending}
                    onClick={() => build.mutate({ config: cfg, note }, { onSuccess: (r) => setSelected(r.version.id) })}>
                    Use v{p.existing_version}{missingFormats(versions.data, p.existing_version_id, cfg) ? " + export formats" : ""}
                  </Button>
                </Group>
              ) : (
                <Button leftSection={<IconStack2 size={16} />} disabled={!valid || stale || !p?.buildable} loading={build.isPending}
                  onClick={() => build.mutate({ config: cfg, note }, { onSuccess: (r) => { setNote(""); setSelected(r.version.id); } })}>
                  Build v{nextN}
                </Button>
              )}
            </Group>
          </Stack>
        </SimpleGrid>
      </Card>

      {p && !shown && <ReportCards report={p.report} title="Preview" projectId={project.id} />}

      <Card>
        <Title order={5} mb="sm">Versions</Title>
        <VersionsTable projectId={project.id} versions={versions.data ?? []} selected={selected} onSelect={(id) => setSelected(id === selected ? null : id)} />
      </Card>

      {shown && <ReportCards report={shown.report} title={`v${shown.version} report`} projectId={project.id} onClose={() => setSelected(null)} />}
    </Stack>
  );
}

function missingFormats(vs: DatasetVersion[] | undefined, id: string | null, cfg: DatasetConfig) {
  const v = vs?.find((x) => x.id === id);
  return !!v && cfg.export_formats.some((f) => !v.exports[f]);
}

function ConfigForm({ cfg, setCfg, splitSum }: { cfg: DatasetConfig; setCfg: (c: DatasetConfig) => void; splitSum: number }) {
  const set = (patch: Partial<DatasetConfig>) => setCfg({ ...cfg, ...patch });
  return (
    <Stack gap="md">
      <div>
        <SimpleGrid cols={4}>
          {SPLITS.map((k) => (
            <NumberInput key={k} label={k} min={0} max={0.99} step={0.05} decimalScale={2} value={cfg.splits[k]}
              onChange={(v) => set({ splits: { ...cfg.splits, [k]: num(v, 0) } })} />
          ))}
          <NumberInput label="Seed" value={cfg.seed} onChange={(v) => set({ seed: Math.trunc(num(v, 42)) })} />
        </SimpleGrid>
        {Math.abs(splitSum - 1) > 1e-6 && <Text size="xs" c="red" mt={4}>Splits must add up to 1.0 (now {splitSum.toFixed(2)})</Text>}
      </div>
      <Stack gap={4}>
        <Text size="sm" fw={500}>Split strategy</Text>
        <SegmentedControl size="xs" value={cfg.split_strategy} onChange={(v) => set({ split_strategy: v as DatasetConfig["split_strategy"] })}
          data={[{ value: "balanced", label: "Balanced" }, { value: "stable", label: "Stable" }]} />
        <Text size="xs" c="dimmed">
          {cfg.split_strategy === "balanced"
            ? "Gets as close to the ratios as whole videos allow. Adding data can move images between splits in the next version."
            : "Each video or image always lands in the same split for a given seed, so adding data never moves test images into train. Ratios are approximate."}
          {" "}Frames from one video always stay in one split.
        </Text>
      </Stack>
      <Stack gap={6}>
        <Text size="sm" fw={500}>Which images</Text>
        <Switch size="sm" label="Only images marked reviewed" checked={cfg.require_image_review} onChange={(e) => set({ require_image_review: e.currentTarget.checked })} />
        <Switch size="sm" label="Include images with no objects (negatives)" checked={cfg.include_negative_images}
          onChange={(e) => set({ include_negative_images: e.currentTarget.checked })} />
        <Switch size="sm" ml="lg" disabled={!cfg.include_negative_images} label="…only if a human marked them reviewed"
          checked={cfg.negatives_require_review} onChange={(e) => set({ negatives_require_review: e.currentTarget.checked })} />
        <NumberInput size="xs" w={200} label="Minimum box side (px)" min={1} value={cfg.min_box_size_px}
          onChange={(v) => set({ min_box_size_px: Math.max(1, Math.trunc(num(v, 4))) })} />
        <Text size="xs" c="dimmed">Only approved boxes are used. Images with boxes still pending or needing review are left out.</Text>
      </Stack>
      <Stack gap={6}>
        <Text size="sm" fw={500}>Export formats</Text>
        <Checkbox.Group value={cfg.export_formats} onChange={(v) => set({ export_formats: v as ExportFormat[] })}>
          <Stack gap={6}>
            {FORMATS.map((f) => <Checkbox key={f.value} value={f.value} label={f.label} description={f.hint} />)}
          </Stack>
        </Checkbox.Group>
        {cfg.export_formats.length === 0 && <Text size="xs" c="red">Choose at least one format</Text>}
        <Switch size="sm" label="Include SAM masks in COCO (RLE)" checked={cfg.include_masks} onChange={(e) => set({ include_masks: e.currentTarget.checked })} />
      </Stack>
    </Stack>
  );
}

function SplitBar({ report }: { report: DatasetReport }) {
  const total = report.images.included;
  return (
    <Stack gap={6}>
      <Progress.Root size={14} radius="sm">
        {SPLITS.map((s) => report.splits[s].images > 0 && (
          <MTooltip key={s} label={`${s}: ${report.splits[s].images} images`}>
            <Progress.Section value={(report.splits[s].images / Math.max(total, 1)) * 100} color={SPLIT_COLOR[s]}
              style={{ borderRight: "2px solid var(--mantine-color-body)" }} />
          </MTooltip>
        ))}
      </Progress.Root>
      <SimpleGrid cols={3} spacing="xs">
        {SPLITS.map((s) => (
          <Stack key={s} gap={0}>
            <Group gap={6} wrap="nowrap">
            <span style={{ width: 10, height: 10, borderRadius: 2, background: SPLIT_COLOR[s], display: "inline-block" }} />
              <Text size="sm"><b>{s}</b> {report.splits[s].images} img · {report.splits[s].boxes} boxes</Text>
            </Group>
            <Text size="xs" c="dimmed" ml={16}>{pct(report.splits[s].fraction)} · target {pct(report.splits[s].target)}</Text>
          </Stack>
        ))}
      </SimpleGrid>
    </Stack>
  );
}

function PreviewSummary({ report, dim }: { report: DatasetReport; dim: boolean }) {
  const errors = report.warnings.filter((w) => w.level === "error");
  return (
    <Stack gap="sm" style={{ opacity: dim ? 0.6 : 1, transition: "opacity 120ms" }}>
      <Group gap="xl">
        <Stat label="Images" value={report.images.included} sub={`of ${report.images.pool}`} />
        <Stat label="Boxes" value={report.boxes.included} />
        <Stat label="Negatives" value={SPLITS.reduce((a, s) => a + report.splits[s].negatives, 0)} />
        <Stat label="Groups" value={report.groups.total} sub="videos + single images" />
      </Group>
      {report.images.included > 0 && <SplitBar report={report} />}
      {errors.map((w) => <Alert key={w.code} color="red" icon={<IconCircleX size={16} />} py="xs">{w.message}</Alert>)}
    </Stack>
  );
}

function Stat({ label, value, sub }: { label: string; value: number; sub?: string }) {
  return (
    <div>
      <Text size="xs" c="dimmed" tt="uppercase" fw={600}>{label}</Text>
      <Group gap={6} align="baseline"><Text fz={22} fw={600}>{value.toLocaleString()}</Text>{sub && <Text size="xs" c="dimmed">{sub}</Text>}</Group>
    </div>
  );
}

const LEVEL = {
  error: { color: "red", icon: IconCircleX, label: "Blocks build" },
  warning: { color: "yellow", icon: IconAlertTriangle, label: "Warning" },
  info: { color: "gray", icon: IconInfoCircle, label: "Note" },
} as const;

function Warnings({ items, projectId }: { items: DatasetWarning[]; projectId: string }) {
  if (!items.length) return <Group gap={6}><IconCheck size={16} color="var(--mantine-color-teal-5)" /><Text size="sm">No issues found.</Text></Group>;
  return (
    <Stack gap={6}>
      {items.map((w) => {
        const L = LEVEL[w.level];
        return (
          <Group key={w.code} gap={8} wrap="nowrap" align="flex-start">
            <L.icon size={16} color={`var(--mantine-color-${L.color}-5)`} style={{ flexShrink: 0, marginTop: 2 }} aria-label={L.label} />
            <Text size="sm">
              {w.message}
              {w.code === "open_annotations" && <> <Anchor component={Link} to={`/projects/${projectId}/review`} size="sm">Open review</Anchor></>}
            </Text>
          </Group>
        );
      })}
    </Stack>
  );
}

function ReportCards({ report, title, projectId, onClose }: { report: DatasetReport; title: string; projectId: string; onClose?: () => void }) {
  const excluded = Object.entries(report.images.excluded);
  return (
    <SimpleGrid cols={{ base: 1, lg: 3 }}>
      <Card style={{ gridColumn: "span 2" }}>
        <Group justify="space-between" mb="xs">
          <Text fw={600} size="sm">{title}: boxes per class and split</Text>
          {report.imbalance_ratio && <Text size="xs" c="dimmed">train imbalance {report.imbalance_ratio}:1</Text>}
        </Group>
        <ClassBalanceChart report={report} />
        <Table mt="sm" fz="sm" verticalSpacing={4}>
          <Table.Thead><Table.Tr><Table.Th>Class</Table.Th>{SPLITS.map((s) => <Table.Th key={s} ta="right">{s}</Table.Th>)}<Table.Th ta="right">Total</Table.Th></Table.Tr></Table.Thead>
          <Table.Tbody>
            {report.classes.map((c) => (
              <Table.Tr key={c.index}>
                <Table.Td><Group gap={6}><span style={{ width: 8, height: 8, borderRadius: 2, background: c.color, display: "inline-block" }} />{c.name}</Group></Table.Td>
                {SPLITS.map((s) => <Table.Td key={s} ta="right">{c.boxes[s]} <Text span size="xs" c="dimmed">/ {c.images[s]} img</Text></Table.Td>)}
                <Table.Td ta="right" fw={600}>{c.total}</Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Card>
      <Stack>
        <Card>
          <Group justify="space-between" mb="xs">
            <Text fw={600} size="sm">Checks</Text>
            {onClose && <Anchor size="xs" onClick={onClose}>Close</Anchor>}
          </Group>
          <Warnings items={report.warnings} projectId={projectId} />
          <Text size="xs" c="dimmed" mt="sm">Leakage check: {report.groups.spanning_splits} video(s) split across train/val/test.</Text>
        </Card>
        <Card>
          <Text fw={600} size="sm" mb="xs">Left out</Text>
          {excluded.length === 0 ? <Text size="sm" c="dimmed">Every image in the project is included.</Text> : (
            <Stack gap={4}>
              {excluded.map(([k, v]) => (
                <Group key={k} justify="space-between" wrap="nowrap"><Text size="sm">{v.label}</Text><Text size="sm" fw={600}>{v.count}</Text></Group>
              ))}
            </Stack>
          )}
          {report.boxes.filtered_small > 0 && <Text size="xs" c="dimmed" mt="xs">{report.boxes.filtered_small} small box(es) dropped from included images.</Text>}
        </Card>
        <Card>
          <Text fw={600} size="sm" mb="xs">Where the boxes came from</Text>
          {report.lineage.length === 0 ? <Text size="sm" c="dimmed">No boxes.</Text> : (
            <Stack gap={4}>
              {report.lineage.map((l) => (
                <Group key={l.source} justify="space-between" wrap="nowrap"><Text size="sm" truncate>{l.source}</Text><Text size="sm" fw={600}>{l.boxes}</Text></Group>
              ))}
              <Text size="xs" c="dimmed">{report.boxes.edited_by_human} AI box(es) corrected by a human.</Text>
            </Stack>
          )}
        </Card>
      </Stack>
    </SimpleGrid>
  );
}

/** Grouped horizontal bars: one group per class, one bar per split. Legend + hover tooltip; table below is the table view. */
function ClassBalanceChart({ report }: { report: DatasetReport }) {
  const rows = useMemo(() => report.classes.map((c) => ({ name: c.name, ...c.boxes })), [report]);
  const active = SPLITS.filter((s) => report.splits[s].target > 0);
  const height = Math.max(140, rows.length * (active.length * 16 + 22) + 50);
  if (!rows.length) return <Text size="sm" c="dimmed">No classes.</Text>;
  return (
    <ResponsiveContainer width="100%" height={height}>
      <BarChart data={rows} layout="vertical" margin={{ left: 0, right: 36, top: 0, bottom: 0 }} barGap={2} barCategoryGap={12}>
        <CartesianGrid horizontal={false} stroke="var(--viz-grid)" />
        <XAxis type="number" allowDecimals={false} tick={{ fill: "var(--viz-text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} />
        <YAxis type="category" dataKey="name" width={120} tick={{ fill: "var(--viz-text-secondary)", fontSize: 12 }} axisLine={false} tickLine={false}
          tickFormatter={(v: string) => (v.length > 16 ? v.slice(0, 15) + "…" : v)} />
        <Tooltip cursor={{ fill: "rgba(255,255,255,0.04)" }}
          contentStyle={{ background: "var(--mantine-color-dark-7)", border: "1px solid var(--mantine-color-dark-4)", borderRadius: 8, fontSize: 12 }}
          labelStyle={{ color: "var(--mantine-color-text)" }} itemStyle={{ color: "var(--mantine-color-text)" }}
          formatter={(v: number, n: string) => [`${v.toLocaleString()} boxes`, n]} />
        <Legend verticalAlign="top" align="right" height={24} iconType="square" iconSize={10}
          formatter={(v: string) => <span style={{ color: "var(--mantine-color-text)", fontSize: 12 }}>{v}</span>} />
        {active.map((s) => (
          <Bar key={s} dataKey={s} name={s} fill={SPLIT_COLOR[s]} radius={[0, 4, 4, 0]} maxBarSize={14} isAnimationActive={false}>
            <LabelList dataKey={s} position="right" fill="var(--mantine-color-text)" fontSize={11} />
          </Bar>
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

function VersionsTable({ projectId, versions, selected, onSelect }: {
  projectId: string; versions: DatasetVersion[]; selected: string | null; onSelect: (id: string) => void;
}) {
  const del = useDeleteVersion(projectId);
  const add = useAddExports(projectId);
  if (!versions.length) return <Text size="sm" c="dimmed">No versions yet. Build one above once boxes are approved.</Text>;
  return (
    <Table highlightOnHover verticalSpacing="sm">
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Version</Table.Th><Table.Th>Status</Table.Th><Table.Th ta="right">Train / val / test</Table.Th>
          <Table.Th ta="right">Boxes</Table.Th><Table.Th>Manifest</Table.Th><Table.Th>Downloads</Table.Th><Table.Th />
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {versions.map((v) => {
          const missing = FORMATS.filter((f) => !v.exports[f.value]);
          return (
            <Table.Tr key={v.id} onClick={() => onSelect(v.id)} style={{ cursor: "pointer" }}
              bg={v.id === selected ? "var(--mantine-color-dark-5)" : undefined}>
              <Table.Td>
                <Text fw={600}>v{v.version}</Text>
                <Text size="xs" c="dimmed">{ago(v.created_at)}{v.note ? ` · ${v.note}` : ""}</Text>
              </Table.Td>
              <Table.Td>
                <StatusBadge status={v.status} />
                {v.status === "building" && v.job && <Progress mt={6} size="xs" value={v.job.progress * 100} w={120} />}
                {v.error && <Text size="xs" c="red" mt={4} lineClamp={2}>{v.error}</Text>}
              </Table.Td>
              <Table.Td ta="right">{v.counts.train_images} / {v.counts.val_images} / {v.counts.test_images}</Table.Td>
              <Table.Td ta="right">{v.counts.boxes}</Table.Td>
              <Table.Td onClick={(e) => e.stopPropagation()}>
                <Group gap={4} wrap="nowrap">
                  <Code>{v.manifest_hash.slice(0, 10)}</Code>
                  <CopyButton value={v.manifest_hash}>
                    {({ copied, copy }) => (
                      <MTooltip label={copied ? "Copied" : "Copy full hash"}><ActionIcon variant="subtle" size="sm" onClick={copy} aria-label="Copy manifest hash">
                        {copied ? <IconCheck size={14} /> : <IconCopy size={14} />}</ActionIcon></MTooltip>
                    )}
                  </CopyButton>
                  <MTooltip label="Manifest JSON"><ActionIcon variant="subtle" size="sm" component="a" href={manifestUrl(v.id)} target="_blank" aria-label="Open manifest">
                    <IconFileCode size={14} /></ActionIcon></MTooltip>
                </Group>
              </Table.Td>
              <Table.Td onClick={(e) => e.stopPropagation()}>
                <Group gap={6}>
                  {FORMATS.filter((f) => v.exports[f.value]).map((f) => (
                    <MTooltip key={f.value} label={`${v.exports[f.value]!.files} files · ${bytes(v.exports[f.value]!.bytes)} (streamed as ZIP)`}>
                      <Button size="compact-xs" variant="light" component="a" href={downloadUrl(v.id, f.value)} leftSection={<IconDownload size={12} />}>
                        {f.label}
                      </Button>
                    </MTooltip>
                  ))}
                  {missing.length > 0 && v.status !== "building" && (
                    <Menu position="bottom-end">
                      <Menu.Target><ActionIcon variant="subtle" size="sm" aria-label="Export another format"><IconPlus size={14} /></ActionIcon></Menu.Target>
                      <Menu.Dropdown>
                        <Menu.Label>Export as</Menu.Label>
                        {missing.map((f) => <Menu.Item key={f.value} onClick={() => add.mutate({ id: v.id, formats: [f.value] })}>{f.label}</Menu.Item>)}
                      </Menu.Dropdown>
                    </Menu>
                  )}
                </Group>
              </Table.Td>
              <Table.Td onClick={(e) => e.stopPropagation()}>
                <MTooltip label="Delete version and its exports">
                  <ActionIcon variant="subtle" color="red" aria-label="Delete version" disabled={v.status === "building"}
                    onClick={() => confirm(`Delete dataset v${v.version} and its exported files? Annotations are not affected.`) && del.mutate(v.id)}>
                    <IconTrash size={16} />
                  </ActionIcon>
                </MTooltip>
              </Table.Td>
            </Table.Tr>
          );
        })}
      </Table.Tbody>
    </Table>
  );
}

