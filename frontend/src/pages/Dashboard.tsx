import { Alert, Button, Card, Group, SimpleGrid, Stack, Text, Title } from "@mantine/core";
import { IconAlertTriangle, IconFolders, IconPhoto, IconPlus, IconVideo } from "@tabler/icons-react";
import { Link } from "react-router-dom";
import { useAllJobs, useDashboard, useProjects, useSystemInfo } from "../api/hooks";
import { JobsTable } from "../components/JobsTable";
import { PageHeader } from "../components/PageHeader";
import { StatTile } from "../components/StatTile";
import { ago, num } from "../lib/format";

const FLOW = ["Data Collection", "Auto Annotation", "AI Validation", "Dataset Generation", "Model Training", "Evaluation", "Deployment"];

export function Dashboard() {
  const { data: s } = useDashboard();
  const { data: projects } = useProjects();
  const { data: jobs } = useAllJobs();
  const { data: sys } = useSystemInfo();
  return (
    <>
      <PageHeader title="Dashboard" subtitle={FLOW.join("  →  ")}
        actions={<Button component={Link} to="/projects?new=1" leftSection={<IconPlus size={16} />}>New project</Button>} />
      {sys?.warnings.map((w) => (
        <Alert key={w} color="yellow" variant="light" icon={<IconAlertTriangle size={16} />} mb="sm">{w}</Alert>
      ))}
      <SimpleGrid cols={{ base: 2, md: 4 }} mb="xl">
        <StatTile label="Projects" value={s ? num(s.projects) : "—"} icon={<IconFolders size={16} />} />
        <StatTile label="Images" value={s ? num(s.images) : "—"} icon={<IconPhoto size={16} />} />
        <StatTile label="Videos" value={s ? num(s.videos) : "—"} icon={<IconVideo size={16} />} />
        <StatTile label="Active jobs" value={s ? num(s.jobs_active) : "—"} hint={s?.jobs_failed ? `${s.jobs_failed} failed` : "none failed"} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, lg: 3 }}>
        <Card style={{ gridColumn: "span 2" }}>
          <Title order={5} mb="sm">Recent jobs</Title>
          <JobsTable jobs={jobs ?? []} compact />
        </Card>
        <Card>
          <Title order={5} mb="sm">Projects</Title>
          <Stack gap="xs">
            {projects?.length === 0 && <Text size="sm" c="dimmed">No projects yet.</Text>}
            {projects?.slice(0, 8).map((p) => (
              <Card key={p.id} component={Link} to={`/projects/${p.id}`} padding="sm" bg="dark.7">
                <Group justify="space-between" wrap="nowrap">
                  <Text size="sm" fw={500} lineClamp={1}>{p.name}</Text>
                  <Text size="xs" c="dimmed">{ago(p.updated_at)}</Text>
                </Group>
                <Text size="xs" c="dimmed">{p.class_count} classes · {num(p.image_count)} images · {p.video_count} videos</Text>
              </Card>
            ))}
          </Stack>
        </Card>
      </SimpleGrid>
    </>
  );
}
