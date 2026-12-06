import {
  ActionIcon, Badge, Button, Card, Center, Group, Image, Modal, Pagination, SegmentedControl, Select, SimpleGrid, Stack, Switch,
  Table, Text, Title, Tooltip,
} from "@mantine/core";
import { IconEye, IconEyeOff, IconPlayerPlay, IconRefresh } from "@tabler/icons-react";
import { useState } from "react";
import { useOutletContext } from "react-router-dom";
import { imageFile, imageThumb, videoThumb } from "../api/client";
import { useExtract, useImages, useSetImageStatus, useVideos } from "../api/hooks";
import type { DatasetImage, ExtractionConfig, Video } from "../api/types";
import { ExtractionForm } from "../components/ExtractionForm";
import { StatusBadge } from "../components/StatusBadge";
import { UploadPanel } from "../components/UploadPanel";
import { bytes, duration, num } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

function ExtractModal({ video, defaults, onClose, projectId }: { video: Video | null; defaults: ExtractionConfig; onClose: () => void; projectId: string }) {
  const extract = useExtract(projectId);
  const [cfg, setCfg] = useState<ExtractionConfig>(defaults);
  const [replace, setReplace] = useState(false);
  if (!video) return null;
  return (
    <Modal opened onClose={onClose} title={`Extract frames: ${video.original_filename}`} size="lg">
      <Stack>
        <ExtractionForm value={cfg} onChange={setCfg} />
        <Switch label="Replace previously extracted frames from this video" description="Off: keeps existing frames and only adds new ones"
          checked={replace} onChange={(e) => setReplace(e.currentTarget.checked)} />
        <Group justify="flex-end">
          <Button variant="default" onClick={onClose}>Cancel</Button>
          <Button loading={extract.isPending} onClick={() => extract.mutate({ videoId: video.id, config: cfg, replace }, { onSuccess: onClose })}>
            Queue extraction
          </Button>
        </Group>
      </Stack>
    </Modal>
  );
}

function VideosTable({ videos, onExtract }: { videos: Video[]; onExtract: (v: Video) => void }) {
  return (
    <Table verticalSpacing="sm">
      <Table.Thead>
        <Table.Tr><Table.Th w={110} /><Table.Th>Video</Table.Th><Table.Th>Status</Table.Th><Table.Th>Frames kept</Table.Th><Table.Th>Skipped</Table.Th><Table.Th w={50} /></Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {videos.map((v) => (
          <Table.Tr key={v.id}>
            <Table.Td><Image src={videoThumb(v.id)} h={56} w={96} radius="sm" fit="cover" fallbackSrc="data:image/gif;base64,R0lGODlhAQABAAAAACw=" /></Table.Td>
            <Table.Td>
              <Text size="sm" lineClamp={1}>{v.original_filename}</Text>
              <Text size="xs" c="dimmed">
                {duration(v.duration_s)} · {v.fps ? `${v.fps.toFixed(1)} fps` : "? fps"} · {v.width}×{v.height} · {v.codec ?? "?"} · {bytes(v.file_size)}
              </Text>
              {v.error && <Text size="xs" c="red" lineClamp={1}>{v.error}</Text>}
            </Table.Td>
            <Table.Td><StatusBadge status={v.status} /></Table.Td>
            <Table.Td><Text size="sm" className="tabular-nums">{num(v.frames_extracted)}</Text></Table.Td>
            <Table.Td><Text size="xs" c="dimmed" className="tabular-nums">{num(v.frames_skipped_duplicate)} near-dup · {num(v.frames_skipped_blurry)} blurry</Text></Table.Td>
            <Table.Td>
              <Tooltip label={v.status === "uploaded" ? "Extract frames" : "Re-extract with new settings"}>
                <ActionIcon variant="subtle" disabled={v.status === "queued" || v.status === "extracting"} onClick={() => onExtract(v)}>
                  {v.status === "uploaded" ? <IconPlayerPlay size={16} /> : <IconRefresh size={16} />}
                </ActionIcon>
              </Tooltip>
            </Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

function ImageTile({ img, onOpen, onToggle }: { img: DatasetImage; onOpen: () => void; onToggle: () => void }) {
  const excluded = img.status === "excluded";
  return (
    <Card padding={0} className="group relative overflow-hidden" style={{ opacity: excluded ? 0.4 : 1 }}>
      <Image src={imageThumb(img.id)} h={120} fit="cover" onClick={onOpen} style={{ cursor: "zoom-in" }} loading="lazy" />
      <Group justify="space-between" px={6} py={4} wrap="nowrap" gap={4}>
        <Text size="10px" c="dimmed" lineClamp={1} className="mono">
          {img.source === "video_frame" ? `t=${img.frame_time_s?.toFixed(1)}s` : img.original_filename}
        </Text>
        <Tooltip label={excluded ? "Include in dataset" : "Exclude from dataset"}>
          <ActionIcon size="xs" variant="subtle" color="gray" onClick={onToggle}>
            {excluded ? <IconEyeOff size={12} /> : <IconEye size={12} />}
          </ActionIcon>
        </Tooltip>
      </Group>
    </Card>
  );
}

export function ProjectData() {
  const { project } = useOutletContext<ProjectCtx>();
  const { data: videos } = useVideos(project.id);
  const [source, setSource] = useState("all");
  const [videoId, setVideoId] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const [preview, setPreview] = useState<DatasetImage | null>(null);
  const [extractFor, setExtractFor] = useState<Video | null>(null);
  const extracting = !!videos?.some((v) => v.status === "queued" || v.status === "extracting");
  const pageSize = 48;
  const { data: images } = useImages(project.id, { source: source === "all" ? null : source, video_id: videoId, page, page_size: pageSize }, extracting);
  const setStatus = useSetImageStatus(project.id);

  return (
    <Stack gap="xl">
      <UploadPanel project={project} />

      {!!videos?.length && (
        <Card>
          <Title order={5} mb="sm">Videos</Title>
          <VideosTable videos={videos} onExtract={setExtractFor} />
        </Card>
      )}
      <ExtractModal key={extractFor?.id} video={extractFor} defaults={project.extraction_config} projectId={project.id} onClose={() => setExtractFor(null)} />

      <Card>
        <Group justify="space-between" mb="md">
          <Group gap="xs">
            <Title order={5}>Images</Title>
            <Badge variant="light" color="gray">{num(images?.total ?? 0)}</Badge>
          </Group>
          <Group gap="sm">
            <SegmentedControl size="xs" value={source} onChange={(v) => { setSource(v); setPage(1); }}
              data={[{ value: "all", label: "All" }, { value: "upload", label: "Uploads" }, { value: "zip", label: "ZIP" }, { value: "video_frame", label: "Frames" }]} />
            <Select size="xs" placeholder="Any video" clearable w={200} value={videoId} onChange={(v) => { setVideoId(v); setPage(1); }}
              data={(videos ?? []).map((v) => ({ value: v.id, label: v.original_filename }))} />
          </Group>
        </Group>
        {images?.items.length === 0 ? (
          <Center h={120}><Text size="sm" c="dimmed">No images yet. Upload some above.</Text></Center>
        ) : (
          <SimpleGrid cols={{ base: 3, sm: 4, md: 6, lg: 8 }} spacing="xs">
            {images?.items.map((img) => (
              <ImageTile key={img.id} img={img} onOpen={() => setPreview(img)}
                onToggle={() => setStatus.mutate({ imageId: img.id, status: img.status === "active" ? "excluded" : "active" })} />
            ))}
          </SimpleGrid>
        )}
        {images && images.total > pageSize && (
          <Group justify="center" mt="md"><Pagination total={Math.ceil(images.total / pageSize)} value={page} onChange={setPage} size="sm" /></Group>
        )}
      </Card>

      <Modal opened={!!preview} onClose={() => setPreview(null)} size="xl" title={preview?.original_filename}>
        {preview && (
          <Stack gap="xs">
            <Image src={imageFile(preview.id)} radius="sm" />
            <Group gap="lg">
              <Text size="xs" c="dimmed">{preview.width}×{preview.height}</Text>
              <Text size="xs" c="dimmed">{bytes(preview.file_size)}</Text>
              <Text size="xs" c="dimmed">sharpness {preview.sharpness?.toFixed(0) ?? "—"}</Text>
              {preview.frame_index != null && <Text size="xs" c="dimmed">frame #{preview.frame_index} @ {preview.frame_time_s?.toFixed(2)}s</Text>}
              <Text size="xs" c="dimmed" className="mono">split group {preview.split_group.slice(0, 14)}…</Text>
              <StatusBadge status={preview.status} size="xs" />
            </Group>
          </Stack>
        )}
      </Modal>
    </Stack>
  );
}
