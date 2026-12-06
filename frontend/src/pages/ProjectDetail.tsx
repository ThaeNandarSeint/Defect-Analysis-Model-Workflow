import { Anchor, Breadcrumbs, Center, Loader, Tabs, Text } from "@mantine/core";
import { Link, Outlet, useLocation, useNavigate, useParams } from "react-router-dom";
import { useProject } from "../api/hooks";
import type { Project } from "../api/types";
import { PageHeader } from "../components/PageHeader";

const TABS = [
  { value: "overview", label: "Overview" },
  { value: "data", label: "Dataset" },
  { value: "classes", label: "Classes" },
  { value: "annotate", label: "Annotate" },
  { value: "review", label: "Review" },
  { value: "datasets", label: "Datasets" },
  { value: "training", label: "Training" },
  { value: "evaluation", label: "Evaluation" },
  { value: "models", label: "Models" },
  { value: "inference", label: "Inference" },
  { value: "jobs", label: "Jobs" },
  { value: "settings", label: "Settings" },
];

export type ProjectCtx = { project: Project };

export function ProjectDetail() {
  const { projectId = "" } = useParams();
  const { data: project, isLoading, error } = useProject(projectId);
  const nav = useNavigate();
  const { pathname } = useLocation();
  const tab = pathname.split("/")[3] || "overview";
  if (isLoading) return <Center h={300}><Loader /></Center>;
  if (error || !project) return <Text c="red">{(error as Error)?.message ?? "Project not found"}</Text>;
  return (
    <>
      <Breadcrumbs mb="xs" fz="sm">
        <Anchor component={Link} to="/projects" c="dimmed">Projects</Anchor>
        <Text size="sm">{project.name}</Text>
      </Breadcrumbs>
      <PageHeader title={project.name} subtitle={project.description || undefined} />
      <Tabs value={tab} onChange={(v) => nav(`/projects/${projectId}${v && v !== "overview" ? `/${v}` : ""}`)} mb="lg">
        <Tabs.List>{TABS.map((t) => <Tabs.Tab key={t.value} value={t.value}>{t.label}</Tabs.Tab>)}</Tabs.List>
      </Tabs>
      <Outlet context={{ project } satisfies ProjectCtx} />
    </>
  );
}
