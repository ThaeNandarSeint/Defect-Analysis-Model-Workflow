import { Alert, Button, Card, Collapse, Group, List, Progress, Stack, Switch, Text } from "@mantine/core";
import { Dropzone } from "@mantine/dropzone";
import { notifications } from "@mantine/notifications";
import { IconAdjustments, IconCloudUpload, IconFileZip, IconPhoto, IconVideo } from "@tabler/icons-react";
import { useState } from "react";
import { useInvalidateProject } from "../api/hooks";
import { uploadFiles } from "../api/client";
import type { ExtractionConfig, Project, UploadReport } from "../api/types";
import { ExtractionForm } from "./ExtractionForm";

const ACCEPT = {
  "image/*": [".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"],
  "video/*": [".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"],
  "application/zip": [".zip"],
  "application/x-zip-compressed": [".zip"],
};

export function UploadPanel({ project }: { project: Project }) {
  const invalidate = useInvalidateProject(project.id);
  const [progress, setProgress] = useState<number | null>(null);
  const [report, setReport] = useState<UploadReport | null>(null);
  const [autoExtract, setAutoExtract] = useState(true);
  const [showCfg, setShowCfg] = useState(false);
  const [cfg, setCfg] = useState<ExtractionConfig>(project.extraction_config);

  const onDrop = async (files: File[]) => {
    const form = new FormData();
    files.forEach((f) => form.append("files", f, f.name));
    form.append("auto_extract", String(autoExtract));
    form.append("extraction_config", JSON.stringify(cfg));
    setReport(null);
    setProgress(0);
    try {
      const r = await uploadFiles<UploadReport>(`/projects/${project.id}/uploads`, form, setProgress);
      setReport(r);
      invalidate();
    } catch (e) {
      notifications.show({ color: "red", title: "Upload failed", message: (e as Error).message });
    } finally {
      setProgress(null);
    }
  };

  return (
    <Card>
      <Stack gap="md">
        <Dropzone onDrop={onDrop} accept={ACCEPT} loading={progress !== null} multiple
          onReject={(r) => notifications.show({ color: "yellow", message: `${r.length} file(s) have an unsupported type` })}>
          <Group justify="center" gap="xl" mih={130} style={{ pointerEvents: "none" }}>
            <Dropzone.Idle><IconCloudUpload size={44} stroke={1.4} color="var(--mantine-color-dimmed)" /></Dropzone.Idle>
            <Dropzone.Accept><IconCloudUpload size={44} stroke={1.4} color="var(--mantine-color-blue-5)" /></Dropzone.Accept>
            <div>
              <Text size="lg" fw={500}>Drop images, ZIP archives or videos</Text>
              <Group gap="lg" mt={6}>
                <Group gap={4}><IconPhoto size={14} /><Text size="xs" c="dimmed">JPG PNG WEBP BMP TIFF</Text></Group>
                <Group gap={4}><IconFileZip size={14} /><Text size="xs" c="dimmed">ZIP</Text></Group>
                <Group gap={4}><IconVideo size={14} /><Text size="xs" c="dimmed">MP4 MOV AVI MKV WEBM</Text></Group>
              </Group>
              <Text size="xs" c="dimmed" mt={4}>Exact duplicates are detected automatically and skipped.</Text>
            </div>
          </Group>
        </Dropzone>
        {progress !== null && <Progress value={progress * 100} size="sm" animated />}

        <Group justify="space-between">
          <Switch label="Extract frames from videos automatically" checked={autoExtract} onChange={(e) => setAutoExtract(e.currentTarget.checked)} />
          <Button variant="subtle" size="xs" leftSection={<IconAdjustments size={14} />} onClick={() => setShowCfg((s) => !s)}>
            Frame extraction settings
          </Button>
        </Group>
        <Collapse in={showCfg}><ExtractionForm value={cfg} onChange={setCfg} /></Collapse>

        {report && (
          <Alert color={report.rejected.length ? "yellow" : "teal"} title="Upload complete" withCloseButton onClose={() => setReport(null)}>
            <Text size="sm">
              {report.images_added} image(s) added · {report.duplicates} duplicate(s) skipped · {report.videos.length} video(s) ·{" "}
              {report.jobs.length} background job(s) queued
            </Text>
            {report.rejected.length > 0 && (
              <List size="xs" mt={6}>
                {report.rejected.map((r, i) => <List.Item key={i}><b>{r.filename}</b>: {r.reason}</List.Item>)}
              </List>
            )}
          </Alert>
        )}
      </Stack>
    </Card>
  );
}
