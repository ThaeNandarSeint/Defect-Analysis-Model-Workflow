import { ActionIcon, Alert, Anchor, Badge, Button, Card, Code, Group, Menu, ScrollArea, SimpleGrid, Stack, Table, Text, Title, Tooltip } from "@mantine/core";
import { IconAlertTriangle, IconArchive, IconDots, IconDownload, IconFileText, IconInfoCircle, IconPlayerPlay, IconRocket, IconTrash } from "@tabler/icons-react";
import { useEffect, useState } from "react";
import { Link, useOutletContext } from "react-router-dom";
import { cardUrl, useDeleteModel, useModels, usePatchModel, weightsUrl } from "../api/models";
import type { ModelVersion } from "../api/types";
import { StatusBadge } from "../components/StatusBadge";
import { ago, bytes } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

const pct = (x: number | null | undefined) => (x == null ? "–" : (x * 100).toFixed(1));

export function ProjectModels() {
  const { project } = useOutletContext<ProjectCtx>();
  const models = useModels(project.id);
  const patch = usePatchModel(project.id);
  const del = useDeleteModel(project.id);
  const list = models.data ?? [];
  const [selected, setSelected] = useState<string | null>(null);
  useEffect(() => { if (!selected && list.length) setSelected((list.find((m) => m.stage === "production") ?? list[0]).id); }, [list, selected]);
  const shown = list.find((m) => m.id === selected);
  const prod = list.find((m) => m.stage === "production");
  const promote = (m: ModelVersion) => {
    if (prod && !confirm(`Promote v${m.version} to production? v${prod.version} goes back to candidate.`)) return;
    patch.mutate({ id: m.id, stage: "production" });
  };
  return (
    <Stack gap="lg">
      <Card>
        <Group justify="space-between" mb="sm">
          <div>
            <Title order={5}>Model registry</Title>
            <Text size="sm" c="dimmed">
              Registered weights are frozen copies with their lineage (training run, dataset version, test-split metrics).
              One model per project can be in production; it is the default for inference.
            </Text>
          </div>
          {prod && <Badge size="lg" variant="light" color="teal">production: v{prod.version}</Badge>}
        </Group>
        {!list.length ? (
          <Alert color="gray" icon={<IconInfoCircle size={16} />}>
            No registered models. Evaluate a training run in <Anchor component={Link} to={`/projects/${project.id}/evaluation`}>Evaluation</Anchor> and
            press Register.
          </Alert>
        ) : (
          <Table highlightOnHover verticalSpacing="sm">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Version</Table.Th><Table.Th>Stage</Table.Th><Table.Th>From</Table.Th>
                <Table.Th ta="right">Test mAP 50:95</Table.Th><Table.Th ta="right">Test mAP 50</Table.Th><Table.Th ta="right">Threshold</Table.Th>
                <Table.Th>Weights</Table.Th><Table.Th />
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {list.map((m) => (
                <Table.Tr key={m.id} onClick={() => setSelected(m.id)} style={{ cursor: "pointer" }} bg={m.id === selected ? "var(--mantine-color-dark-5)" : undefined}>
                  <Table.Td>
                    <Text fw={600}>v{m.version} <Text span size="sm" c="dimmed" fw={400}>{m.name}</Text></Text>
                    <Group gap={6}>
                      <Text size="xs" c="dimmed">{ago(m.created_at)}</Text>
                      {m.kind === "synthetic" && <Badge size="xs" color="yellow" variant="light">synthetic</Badge>}
                    </Group>
                  </Table.Td>
                  <Table.Td><StatusBadge status={m.stage} /></Table.Td>
                  <Table.Td><Text size="sm">run #{m.card.training?.run} · dataset v{m.card.dataset?.version}</Text></Table.Td>
                  <Table.Td ta="right">
                    {m.test_map50_95 == null
                      ? <Tooltip label="Not evaluated on the test split, so it can't be promoted"><Text size="sm" c="dimmed">not evaluated</Text></Tooltip>
                      : <Text fw={600}>{pct(m.test_map50_95)}</Text>}
                  </Table.Td>
                  <Table.Td ta="right">{pct(m.test_map50)}</Table.Td>
                  <Table.Td ta="right">{m.recommended_threshold?.toFixed(2) ?? "–"}</Table.Td>
                  <Table.Td><Text size="xs" className="mono">{m.weights_sha256.slice(0, 12)}</Text><Text size="xs" c="dimmed">{bytes(m.weights_bytes)}</Text></Table.Td>
                  <Table.Td onClick={(e) => e.stopPropagation()}>
                    <Group gap={4} justify="flex-end" wrap="nowrap">
                      {m.stage !== "production" && (
                        <Tooltip label={m.test_map50_95 == null ? "Evaluate on the test split first" : "Make this the production model"}>
                          <Button size="compact-sm" variant="light" color="teal" leftSection={<IconRocket size={14} />}
                            disabled={m.test_map50_95 == null} loading={patch.isPending && patch.variables?.id === m.id} onClick={() => promote(m)}>
                            Promote
                          </Button>
                        </Tooltip>
                      )}
                      <Button size="compact-sm" variant="subtle" leftSection={<IconPlayerPlay size={14} />} component={Link}
                        to={`/projects/${project.id}/inference?model=${m.id}`}>Try</Button>
                      <Menu position="bottom-end">
                        <Menu.Target><ActionIcon variant="subtle" aria-label={`More actions for v${m.version}`}><IconDots size={16} /></ActionIcon></Menu.Target>
                        <Menu.Dropdown>
                          <Menu.Item leftSection={<IconDownload size={14} />} component="a" href={weightsUrl(m.id)}>Download weights</Menu.Item>
                          <Menu.Item leftSection={<IconFileText size={14} />} component="a" href={cardUrl(m.id)}>Download model card</Menu.Item>
                          {m.stage === "candidate" && <Menu.Item leftSection={<IconArchive size={14} />} onClick={() => patch.mutate({ id: m.id, stage: "archived" })}>Archive</Menu.Item>}
                          {m.stage === "archived" && <Menu.Item onClick={() => patch.mutate({ id: m.id, stage: "candidate" })}>Restore to candidate</Menu.Item>}
                          {m.stage === "production" && <Menu.Item onClick={() => patch.mutate({ id: m.id, stage: "candidate" })}>Take out of production</Menu.Item>}
                          <Menu.Divider />
                          <Menu.Item color="red" leftSection={<IconTrash size={14} />} disabled={m.stage === "production"}
                            onClick={() => confirm(`Delete model v${m.version}? Its training run and checkpoints are kept.`) && del.mutate(m.id)}>
                            Delete{m.stage === "production" ? " (take it out of production first)" : ""}
                          </Menu.Item>
                        </Menu.Dropdown>
                      </Menu>
                    </Group>
                  </Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        )}
      </Card>
      {shown && <ModelCard m={shown} />}
    </Stack>
  );
}

function Row({ k, v }: { k: string; v: React.ReactNode }) {
  return <Table.Tr><Table.Td c="dimmed" w={170}>{k}</Table.Td><Table.Td>{v}</Table.Td></Table.Tr>;
}

function ModelCard({ m }: { m: ModelVersion }) {
  const c = m.card as Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any
  const tr = c.training ?? {};
  const ds = c.dataset ?? {};
  const ev = c.evaluation;
  return (
    <Stack gap="md">
      <Group justify="space-between">
        <Title order={5}>Model card · v{m.version}</Title>
        <Anchor size="sm" href={cardUrl(m.id)}>Download JSON</Anchor>
      </Group>
      {m.kind === "synthetic" && (
        <Alert color="yellow" icon={<IconAlertTriangle size={16} />}>
          Synthetic stand-in weights (colour matcher from CVF_TRAINER=fake), not an RF-DETR model. Useful for checking the pipeline only.
        </Alert>
      )}
      <SimpleGrid cols={{ base: 1, md: 3 }}>
        <Card>
          <Text size="sm" fw={600} mb="xs">Model</Text>
          <Table fz="sm" verticalSpacing={4}><Table.Tbody>
            <Row k="Type" v={`${m.model_type} (${m.kind})`} />
            <Row k="Classes" v={m.class_names.join(", ")} />
            <Row k="Weights SHA-256" v={<Text size="xs" className="mono" style={{ wordBreak: "break-all" }}>{m.weights_sha256}</Text>} />
            <Row k="Size" v={bytes(m.weights_bytes)} />
            <Row k="Stage" v={<StatusBadge status={m.stage} />} />
            {m.promoted_at && <Row k="Promoted" v={new Date(m.promoted_at).toLocaleString()} />}
          </Table.Tbody></Table>
        </Card>
        <Card>
          <Text size="sm" fw={600} mb="xs">Training</Text>
          <Table fz="sm" verticalSpacing={4}><Table.Tbody>
            <Row k="Run" v={`#${tr.run}`} />
            <Row k="Epochs" v={`${tr.epochs_done}${tr.early_stopped ? " (early stopped)" : ""}${tr.resumes ? ` · resumed ${tr.resumes}×` : ""}`} />
            <Row k="Best val mAP 50:95" v={`${pct(tr.best_val_map50_95)} at epoch ${tr.best_epoch ?? "–"}`} />
            <Row k="Config" v={tr.config ? `batch ${tr.config.batch_size}×${tr.config.grad_accum_steps} · lr ${tr.config.learning_rate} · ${tr.config.image_size}px` : "–"} />
            <Row k="Device" v={`${(tr.device ?? "–").toUpperCase()}${tr.hardware?.torch ? ` · torch ${tr.hardware.torch}` : ""}`} />
          </Table.Tbody></Table>
        </Card>
        <Card>
          <Text size="sm" fw={600} mb="xs">Data and evaluation</Text>
          <Table fz="sm" verticalSpacing={4}><Table.Tbody>
            <Row k="Dataset" v={`v${ds.version}`} />
            <Row k="Manifest hash" v={<Text size="xs" className="mono">{String(ds.manifest_hash ?? "").slice(0, 16)}…</Text>} />
            <Row k="Images train/val/test" v={ds.counts ? `${ds.counts.train_images} / ${ds.counts.val_images} / ${ds.counts.test_images}` : "–"} />
            <Row k="Test mAP 50:95 / 50" v={ev ? `${pct(ev.summary?.map50_95)} / ${pct(ev.summary?.map50)} on ${ev.images} images` : "not evaluated"} />
            <Row k="Threshold" v={ev?.recommended_threshold != null ? `${ev.recommended_threshold.toFixed(2)} (F1 ${pct(ev.at_threshold?.f1)})` : "–"} />
          </Table.Tbody></Table>
        </Card>
      </SimpleGrid>
      {m.note && <Card><Text size="sm">{m.note}</Text></Card>}
      <Card>
        <Text size="sm" fw={600} mb="xs">Full card</Text>
        <ScrollArea h={200} type="auto"><Code block fz={11}>{JSON.stringify(m.card, null, 2)}</Code></ScrollArea>
      </Card>
    </Stack>
  );
}
