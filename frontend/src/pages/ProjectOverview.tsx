import { Card, SimpleGrid, Stack, Title } from "@mantine/core";
import { useOutletContext } from "react-router-dom";
import { usePipeline, useStats } from "../api/hooks";
import { BarChartCard } from "../components/BarChartCard";
import { PipelineView } from "../components/PipelineView";
import { StatTile } from "../components/StatTile";
import { bytes, num } from "../lib/format";
import type { ProjectCtx } from "./ProjectDetail";

const SOURCE_LABEL: Record<string, string> = { upload: "Uploaded images", zip: "From ZIP archives", video_frame: "Video frames" };

export function ProjectOverview() {
  const { project } = useOutletContext<ProjectCtx>();
  const { data: stages } = usePipeline(project.id);
  const running = !!stages?.some((s) => s.active_jobs > 0);
  const { data: st } = useStats(project.id, running);
  return (
    <Stack gap="xl">
      <Card>
        <Title order={5} mb="md">Pipeline</Title>
        {stages && <PipelineView stages={stages} />}
      </Card>
      <SimpleGrid cols={{ base: 2, md: 5 }}>
        <StatTile label="Images" value={st ? num(st.image_count) : "—"} hint={st ? `${num(st.excluded_image_count)} excluded` : undefined} />
        <StatTile label="Videos" value={st ? num(st.video_count) : "—"} />
        <StatTile label="Classes" value={st ? st.class_count : "—"} />
        <StatTile label="Near-duplicates skipped" value={st ? num(st.duplicates_skipped) : "—"} hint={st ? `${num(st.blurry_skipped)} blurry skipped` : undefined} />
        <StatTile label="Storage" value={st ? bytes(st.total_bytes) : "—"} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, lg: 3 }}>
        <BarChartCard title="Images by source" data={st?.by_source ?? []} labelFormat={(l) => SOURCE_LABEL[l] ?? l} />
        <BarChartCard title="Top resolutions" data={st?.resolutions ?? []} />
        <BarChartCard title="Frames kept per video" data={st?.frames_per_video ?? []} unit="frames" />
      </SimpleGrid>
    </Stack>
  );
}
