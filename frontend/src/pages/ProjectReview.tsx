import {
  ActionIcon, Alert, Badge, Button, Card, Center, Code, Group, Image, Kbd, Loader, Modal, NumberInput, Pagination, ScrollArea, Select,
  Stack, Switch, Text, Tooltip, UnstyledButton,
} from "@mantine/core";
import {
  IconAlertTriangle, IconCheck, IconChevronLeft, IconChevronRight, IconCircleCheck, IconPencil, IconSquarePlus, IconX,
} from "@tabler/icons-react";
import { useEffect, useMemo, useState } from "react";
import { useOutletContext, useSearchParams } from "react-router-dom";
import { useBulkAction, useImageAnnotations, useImageMutations, useProviderResponse, useReviewQueue } from "../api/annotation";
import { imageFile, imageThumb } from "../api/client";
import type { Annotation, ProjectClass, ReviewFilter, ReviewImage } from "../api/types";
import { BoxCanvas, type Bbox } from "../components/BoxCanvas";
import { num } from "../lib/format";
import { STATUS_COLOR, STATUS_LABEL } from "./ProjectAnnotate";
import type { ProjectCtx } from "./ProjectDetail";

const FILTERS: { value: ReviewFilter; label: string }[] = [
  { value: "needs_review", label: "Needs review" }, { value: "missed", label: "Missed objects" }, { value: "unreviewed", label: "Unreviewed images" },
  { value: "pending", label: "Pending" }, { value: "approved", label: "Has approved" }, { value: "rejected", label: "Has rejected" },
  { value: "no_objects", label: "No objects" }, { value: "failed", label: "Annotation failed" }, { value: "reviewed", label: "Reviewed" },
  { value: "all", label: "All images" },
];

function QueueItem({ img, active, onClick }: { img: ReviewImage; active: boolean; onClick: () => void }) {
  const c = img.counts;
  return (
    <UnstyledButton onClick={onClick} p={6} style={{ borderRadius: 8, background: active ? "var(--mantine-color-dark-5)" : undefined }}>
      <Group gap={8} wrap="nowrap">
        <Image src={imageThumb(img.id)} w={64} h={44} radius="sm" fit="cover" />
        <Stack gap={2} style={{ minWidth: 0 }}>
          <Text size="xs" lineClamp={1}>{img.original_filename}</Text>
          <Group gap={4}>
            {img.review_state === "reviewed" && <Badge size="xs" color="teal" variant="light" leftSection={<IconCheck size={10} />}>done</Badge>}
            {(c.needs_review ?? 0) + (c.pending ?? 0) > 0 && <Badge size="xs" color="yellow" variant="light">{(c.needs_review ?? 0) + (c.pending ?? 0)} open</Badge>}
            {!!c.approved && <Badge size="xs" color="teal" variant="outline">{c.approved} approved</Badge>}
            {!!c.missed && <Badge size="xs" color="orange" variant="light">missed</Badge>}
            {img.annotation_state === "failed" && <Badge size="xs" color="red" variant="light">failed</Badge>}
          </Group>
        </Stack>
      </Group>
    </UnstyledButton>
  );
}

function Evidence({ a, onRaw }: { a: Annotation; onRaw: (id: string) => void }) {
  const judge = a.validations.find((v) => v.kind === "judge");
  const geo = a.validations.find((v) => v.kind === "geometric");
  return (
    <Stack gap={4}>
      {a.status_reason && <Text size="xs" c="dimmed">{a.status_reason}</Text>}
      {judge && (
        <Text size="xs">
          Judge: {judge.checks.object_present === false ? "no object" : "object present"}
          {judge.checks.correct_class === false ? `, wrong class${judge.checks.suggested_class ? ` → ${judge.checks.suggested_class}` : ""}` : ""}
          {judge.checks.box_quality ? `, box ${judge.checks.box_quality}` : ""}{judge.confidence != null ? ` · conf ${judge.confidence.toFixed(2)}` : ""}
        </Text>
      )}
      {geo && (geo.checks.warnings?.length > 0 || geo.checks.errors?.length > 0) && (
        <Text size="xs" c="yellow">Geometry: {[...(geo.checks.errors ?? []), ...(geo.checks.warnings ?? [])].join("; ")}</Text>
      )}
      <Group gap={8}>
        <Text size="xs" c="dimmed">{a.source === "manual" ? "manual" : `${a.model}${a.raw_label ? ` · “${a.raw_label}”` : ""}${a.score != null ? ` · score ${a.score.toFixed(2)}` : ""}`}</Text>
        {a.mask_rle && <Badge size="xs" variant="outline" color="grape">mask</Badge>}
        {a.original && <Tooltip label={a.original.bbox ? `AI proposal kept: ${a.original.bbox.map((v) => Math.round(v)).join(", ")}` : "AI proposal kept"}><Badge size="xs" variant="outline" color="gray">edited</Badge></Tooltip>}
        {a.provider_response_id && <Text size="xs" c="blue" style={{ cursor: "pointer" }} onClick={() => onRaw(a.provider_response_id!)}>raw response</Text>}
        {judge?.provider_response_id && <Text size="xs" c="blue" style={{ cursor: "pointer" }} onClick={() => onRaw(judge.provider_response_id!)}>judge response</Text>}
      </Group>
    </Stack>
  );
}

function RawModal({ id, onClose }: { id: string | null; onClose: () => void }) {
  const { data, isLoading } = useProviderResponse(id);
  return (
    <Modal opened={!!id} onClose={onClose} size="xl" title={data ? `${data.kind} · ${data.model} · ${data.latency_ms ?? "?"} ms` : "Provider response"}>
      {isLoading || !data ? <Center h={100}><Loader /></Center> : (
        <Stack gap="xs">
          {data.error && <Alert color="red">{data.error}</Alert>}
          <Text size="xs" fw={600}>Prompt</Text>
          <Code block mah={200} style={{ overflow: "auto", whiteSpace: "pre-wrap" }}>{String(data.request.prompt ?? "")}</Code>
          <Text size="xs" fw={600}>Parsed</Text>
          <Code block mah={200} style={{ overflow: "auto" }}>{JSON.stringify(data.parsed, null, 2)}</Code>
          <Text size="xs" fw={600}>Raw response</Text>
          <Code block mah={260} style={{ overflow: "auto" }}>{JSON.stringify(data.response, null, 2)}</Code>
        </Stack>
      )}
    </Modal>
  );
}

function BulkModal({ opened, onClose, projectId, classes }: { opened: boolean; onClose: () => void; projectId: string; classes: ProjectClass[] }) {
  const bulk = useBulkAction(projectId);
  const [conf, setConf] = useState<number>(0.9);
  const [classId, setClassId] = useState<string | null>(null);
  return (
    <Modal opened={opened} onClose={onClose} title="Bulk approve high-confidence annotations">
      <Stack>
        <Text size="sm" c="dimmed">Approves pending and needs-review boxes whose judge confidence meets the threshold.
          Boxes that failed geometric validation are never bulk-approved.</Text>
        <NumberInput label="Minimum judge confidence" min={0} max={1} step={0.05} decimalScale={2} value={conf} onChange={(v) => setConf(Number(v) || 0)} />
        <Select label="Class" placeholder="All classes" clearable value={classId} onChange={setClassId} data={classes.map((c) => ({ value: c.id, label: c.name }))} />
        <Group justify="flex-end">
          <Button variant="default" onClick={onClose}>Cancel</Button>
          <Button loading={bulk.isPending} onClick={() => bulk.mutate({ action: "approve", min_judge_confidence: conf, class_id: classId }, { onSuccess: onClose })}>
            Approve
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}

export function ProjectReview() {
  const { project } = useOutletContext<ProjectCtx>();
  const [params, setParams] = useSearchParams();
  const filter = (params.get("filter") as ReviewFilter) ?? "needs_review";
  const [classFilter, setClassFilter] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const { data: queue, isFetching } = useReviewQueue(project.id, filter, classFilter, page);
  const [imageId, setImageId] = useState<string | null>(null);
  const { data: detail } = useImageAnnotations(imageId);
  const m = useImageMutations(project.id, imageId);
  const [selected, setSelected] = useState<string | null>(null);
  const [drawClass, setDrawClass] = useState<string | null>(null);
  const [showRejected, setShowRejected] = useState(false);
  const [showMasks, setShowMasks] = useState(true);
  const [raw, setRaw] = useState<string | null>(null);
  const [bulkOpen, setBulkOpen] = useState(false);

  const classes = project.classes;
  const byId = useMemo(() => Object.fromEntries(classes.map((c) => [c.id, c])), [classes]);
  const items = queue?.items ?? [];

  useEffect(() => { if (!imageId && items.length) setImageId(items[0].id); }, [items, imageId]);
  useEffect(() => { setSelected(null); setDrawClass(null); }, [imageId]);

  const idx = items.findIndex((i) => i.id === imageId);
  const go = (d: 1 | -1) => {
    const next = idx === -1 ? items[0] : items[idx + d];
    if (next) setImageId(next.id);
    else if (d === 1 && queue && page * queue.page_size < queue.total) { setPage(page + 1); setImageId(null); }
    else if (d === -1 && page > 1) { setPage(page - 1); setImageId(null); }
  };

  const anns = (detail?.annotations ?? []).filter((a) => showRejected || a.status !== "rejected");
  const sel = detail?.annotations.find((a) => a.id === selected) ?? null;
  const openCount = detail?.annotations.filter((a) => a.status === "pending" || a.status === "needs_review").length ?? 0;

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest("input, textarea, [role=listbox]")) return;
      const k = e.key.toLowerCase();
      if (k === "arrowright" || k === "n") go(1);
      else if (k === "arrowleft" || k === "p") go(-1);
      else if (k === "a" && sel) m.patch.mutate({ id: sel.id, status: "approved" });
      else if ((k === "r" || k === "delete" || k === "backspace") && sel) m.patch.mutate({ id: sel.id, status: "rejected" });
      else if (k === "b") setDrawClass((d) => (d ? null : selected && sel ? sel.class_id : classes[0]?.id ?? null));
      else if (k === "escape") { setDrawClass(null); setSelected(null); }
      else if (/^[1-9]$/.test(k) && sel && classes[Number(k) - 1]) m.patch.mutate({ id: sel.id, class_id: classes[Number(k) - 1].id });
      else return;
      e.preventDefault();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const img = detail?.image;
  const missed = detail?.image_findings.filter((f) => f.kind === "judge_image") ?? [];
  const unmatched = detail?.image_findings.filter((f) => f.checks.unmatched_label) ?? [];

  return (
    <div className="grid gap-3" style={{ gridTemplateColumns: "250px minmax(0,1fr) 340px" }}>
      {/* Queue */}
      <Card padding="xs">
        <Stack gap="xs">
          <Select size="xs" value={filter} data={FILTERS} allowDeselect={false}
            onChange={(v) => { setParams({ filter: v! }); setPage(1); setImageId(null); }} />
          <Select size="xs" placeholder="Any class" clearable value={classFilter} onChange={(v) => { setClassFilter(v); setPage(1); setImageId(null); }}
            data={classes.map((c) => ({ value: c.id, label: c.name }))} />
          <Group justify="space-between">
            <Text size="xs" c="dimmed">{num(queue?.total ?? 0)} image(s)</Text>
            {isFetching && <Loader size={12} />}
          </Group>
          <ScrollArea h="calc(100vh - 360px)">
            <Stack gap={2}>
              {items.map((i) => <QueueItem key={i.id} img={i} active={i.id === imageId} onClick={() => setImageId(i.id)} />)}
              {!items.length && <Text size="sm" c="dimmed" ta="center" mt="lg">Nothing here 🎉</Text>}
            </Stack>
          </ScrollArea>
          {queue && queue.total > queue.page_size && (
            <Pagination size="xs" total={Math.ceil(queue.total / queue.page_size)} value={page} onChange={(p) => { setPage(p); setImageId(null); }} />
          )}
          <Button size="xs" variant="light" onClick={() => setBulkOpen(true)}>Bulk approve…</Button>
        </Stack>
      </Card>

      {/* Canvas */}
      <Stack gap="xs">
        <Group justify="space-between">
          <Group gap={6}>
            <ActionIcon variant="default" onClick={() => go(-1)}><IconChevronLeft size={16} /></ActionIcon>
            <ActionIcon variant="default" onClick={() => go(1)}><IconChevronRight size={16} /></ActionIcon>
            <Text size="sm" lineClamp={1} maw={260}>{img?.original_filename ?? "—"}</Text>
            {img && <Text size="xs" c="dimmed">{img.width}×{img.height}</Text>}
          </Group>
          <Group gap="xs">
            <Switch size="xs" label="Show rejected" checked={showRejected} onChange={(e) => setShowRejected(e.currentTarget.checked)} />
            {detail?.annotations.some((a) => a.mask_rle) && (
              <Switch size="xs" label="Masks" checked={showMasks} onChange={(e) => setShowMasks(e.currentTarget.checked)} />
            )}
            <Select size="xs" w={170} placeholder="Draw class" value={drawClass} onChange={setDrawClass} clearable
              leftSection={<IconSquarePlus size={14} />} data={classes.map((c) => ({ value: c.id, label: c.name }))} />
          </Group>
        </Group>
        {img ? (
          <BoxCanvas src={imageFile(img.id)} width={img.width} height={img.height} selectedId={selected} onSelect={setSelected}
            drawColor={drawClass ? byId[drawClass]?.color ?? "#fff" : null} showMasks={showMasks}
            boxes={anns.map((a) => ({
              id: a.id, bbox: [a.x1, a.y1, a.x2, a.y2] as Bbox, color: byId[a.class_id]?.color ?? "#999",
              label: `${byId[a.class_id]?.name ?? "?"}${a.status === "approved" ? " ✓" : a.status === "rejected" ? " ✕" : ""}`,
              dimmed: a.status === "rejected", dashed: a.status === "needs_review" || a.status === "pending", mask: a.mask_rle,
            }))}
            onCommit={(id, bbox) => m.patch.mutate({ id, bbox })}
            onDraw={(bbox) => drawClass && m.add.mutate({ class_id: drawClass, bbox })} />
        ) : (
          <Center h="calc(100vh - 230px)"><Text c="dimmed">{items.length ? <Loader /> : "Select an image"}</Text></Center>
        )}
        <Group gap="md">
          {[["←/→", "prev/next"], ["A", "approve"], ["R", "reject"], ["1–9", "set class"], ["B", "draw box"], ["Esc", "cancel"]].map(([k, l]) => (
            <Group key={k} gap={4}><Kbd size="xs">{k}</Kbd><Text size="xs" c="dimmed">{l}</Text></Group>
          ))}
          <Text size="xs" c="dimmed">Dashed = awaiting review. Drag a box to move it, handles to resize.</Text>
        </Group>
      </Stack>

      {/* Inspector */}
      <Card padding="sm">
        <ScrollArea h="calc(100vh - 230px)">
          <Stack gap="sm">
            {img?.annotation_state === "failed" && <Alert color="red" title="Annotation failed" p="xs">{img.annotation_error}</Alert>}
            {missed.map((f) => (
              <Alert key={f.id} color="orange" icon={<IconAlertTriangle size={16} />} p="xs" title="Judge: possibly missed objects">
                {(f.checks.missed_objects as { class?: string; description?: string }[]).map((mo, i) => (
                  <Text size="xs" key={i}>• <b>{mo.class}</b>{mo.description ? `: ${mo.description}` : ""}</Text>
                ))}
                <Text size="xs" c="dimmed" mt={4}>Draw them with <Kbd size="xs">B</Kbd> if they're real.</Text>
              </Alert>
            ))}
            {unmatched.length > 0 && (
              <Text size="xs" c="dimmed">Unmatched model labels (not saved as annotations): {unmatched.map((u) => `“${u.checks.unmatched_label}”`).join(", ")}</Text>
            )}
            {detail && (
              <Group justify="space-between">
                <Text size="sm" fw={600}>{detail.annotations.length} annotation(s)</Text>
                {img?.review_state === "reviewed" ? (
                  <Button size="xs" variant="subtle" color="gray" onClick={() => m.review.mutate(false)}>Reopen image</Button>
                ) : (
                  <Tooltip label={openCount ? "Approve or reject open boxes first" : "Confirm this image's final annotations (including 'no objects')"}>
                    <Button size="xs" leftSection={<IconCircleCheck size={14} />} disabled={!!openCount}
                      onClick={() => m.review.mutate(true, { onSuccess: () => go(1) })}>Mark reviewed</Button>
                  </Tooltip>
                )}
              </Group>
            )}
            {openCount > 0 && (
              <Button size="xs" variant="light" color="teal" onClick={() => {
                const ids = detail!.annotations.filter((a) => a.status === "pending" || a.status === "needs_review").map((a) => a.id);
                Promise.all(ids.map((id) => m.patch.mutateAsync({ id, status: "approved" }))).catch(() => {});
              }}>Approve all {openCount} open on this image</Button>
            )}
            {detail?.annotations.map((a) => {
              const isSel = a.id === selected;
              return (
                <Card key={a.id} padding="xs" withBorder onClick={() => setSelected(a.id)}
                  style={{ cursor: "pointer", borderColor: isSel ? "var(--mantine-color-blue-6)" : undefined, opacity: a.status === "rejected" && !isSel ? 0.6 : 1 }}>
                  <Stack gap={6}>
                    <Group justify="space-between" wrap="nowrap">
                      <Group gap={6} wrap="nowrap">
                        <div style={{ width: 10, height: 10, borderRadius: 2, background: byId[a.class_id]?.color }} />
                        <Select size="xs" w={150} value={a.class_id} allowDeselect={false} onClick={(e) => e.stopPropagation()}
                          data={classes.map((c, i) => ({ value: c.id, label: `${i + 1}. ${c.name}` }))}
                          onChange={(v) => v && v !== a.class_id && m.patch.mutate({ id: a.id, class_id: v })} />
                      </Group>
                      <Badge size="sm" variant="light" color={STATUS_COLOR[a.status]}>{STATUS_LABEL[a.status]}</Badge>
                    </Group>
                    <Evidence a={a} onRaw={setRaw} />
                    <Group gap={6}>
                      <Button size="compact-xs" variant={a.status === "approved" ? "filled" : "light"} color="teal" leftSection={<IconCheck size={12} />}
                        onClick={(e) => { e.stopPropagation(); m.patch.mutate({ id: a.id, status: "approved" }); }}>Approve</Button>
                      <Button size="compact-xs" variant={a.status === "rejected" ? "filled" : "light"} color="red" leftSection={<IconX size={12} />}
                        onClick={(e) => { e.stopPropagation(); m.patch.mutate({ id: a.id, status: "rejected" }); }}>Reject</Button>
                      {isSel && <Text size="xs" c="dimmed"><IconPencil size={11} /> drag on image to adjust</Text>}
                    </Group>
                  </Stack>
                </Card>
              );
            })}
            {detail && detail.annotations.length === 0 && img?.annotation_state === "annotated" && (
              <Text size="sm" c="dimmed">The model found no objects. If that's right, mark the image reviewed. It will be kept as a negative example.</Text>
            )}
            {detail && img?.annotation_state === "unannotated" && <Text size="sm" c="dimmed">Not annotated yet. Run auto-annotation, or draw boxes manually.</Text>}
          </Stack>
        </ScrollArea>
      </Card>
      <RawModal id={raw} onClose={() => setRaw(null)} />
      <BulkModal opened={bulkOpen} onClose={() => setBulkOpen(false)} projectId={project.id} classes={classes} />
    </div>
  );
}
