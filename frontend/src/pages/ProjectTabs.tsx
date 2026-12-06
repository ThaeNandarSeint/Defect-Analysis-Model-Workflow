import { Alert, Button, Card, Group, NumberInput, SegmentedControl, Select, SimpleGrid, Stack, Text, Textarea, TextInput, Title } from "@mantine/core";
import { IconTrash } from "@tabler/icons-react";
import { useState } from "react";
import { useNavigate, useOutletContext } from "react-router-dom";
import { useDeleteProject, useJobs, useUpdateProject } from "../api/hooks";
import type { ExtractionConfig, TrainingConfig } from "../api/types";
import { ClassEditor } from "../components/ClassEditor";
import { ExtractionForm } from "../components/ExtractionForm";
import { JobsTable } from "../components/JobsTable";
import type { ProjectCtx } from "./ProjectDetail";

export function ProjectClasses() {
  const { project } = useOutletContext<ProjectCtx>();
  return <Card><ClassEditor projectId={project.id} classes={project.classes} /></Card>;
}

export function ProjectJobs() {
  const { project } = useOutletContext<ProjectCtx>();
  const { data } = useJobs(project.id);
  return <Card><JobsTable jobs={data ?? []} projectId={project.id} /></Card>;
}

const num = (v: string | number, d: number) => (typeof v === "number" ? v : Number(v) || d);

export function ProjectSettings() {
  const { project } = useOutletContext<ProjectCtx>();
  const update = useUpdateProject(project.id);
  const del = useDeleteProject(project.id);
  const nav = useNavigate();
  const [name, setName] = useState(project.name);
  const [description, setDescription] = useState(project.description);
  const [tr, setTr] = useState<TrainingConfig>(project.training_config);
  const [ex, setEx] = useState<ExtractionConfig>(project.extraction_config);

  return (
    <Stack gap="lg">
      <Card>
        <Title order={5} mb="sm">General</Title>
        <SimpleGrid cols={{ base: 1, md: 2 }}>
          <TextInput label="Name" value={name} onChange={(e) => setName(e.currentTarget.value)} />
          <Select label="Model architecture" value={project.model_type} data={[{ value: "rfdetr_small", label: "RF-DETR Small" }]}
            description="More architectures arrive with the training engine (Phase 4)" />
        </SimpleGrid>
        <Textarea label="Description" mt="sm" autosize minRows={2} value={description} onChange={(e) => setDescription(e.currentTarget.value)} />
      </Card>
      <Card>
        <Title order={5} mb="sm">Training defaults</Title>
        <SimpleGrid cols={{ base: 2, md: 4 }}>
          <NumberInput label="Epochs" min={1} value={tr.epochs} onChange={(v) => setTr({ ...tr, epochs: num(v, 50) })} />
          <NumberInput label="Batch size" min={1} value={tr.batch_size} onChange={(v) => setTr({ ...tr, batch_size: num(v, 4) })} />
          <NumberInput label="Grad accumulation" min={1} value={tr.grad_accum_steps} onChange={(v) => setTr({ ...tr, grad_accum_steps: num(v, 4) })} />
          <NumberInput label="Learning rate" min={0} step={0.00001} decimalScale={6} value={tr.learning_rate} onChange={(v) => setTr({ ...tr, learning_rate: num(v, 1e-4) })} />
          <NumberInput label="Image size" min={128} step={32} value={tr.image_size} onChange={(v) => setTr({ ...tr, image_size: num(v, 512) })} />
          <Stack gap={4}>
            <Text size="sm" fw={500}>Device</Text>
            <SegmentedControl size="xs" value={tr.device} onChange={(v) => setTr({ ...tr, device: v as TrainingConfig["device"] })}
              data={["auto", "mps", "cuda", "cpu"]} />
          </Stack>
        </SimpleGrid>
      </Card>
      <Card>
        <Title order={5} mb="sm">Default frame extraction</Title>
        <ExtractionForm value={ex} onChange={setEx} />
      </Card>
      <Group justify="flex-end">
        <Button loading={update.isPending}
          onClick={() => update.mutate({ name, description, training_config: tr, extraction_config: ex })}>
          Save settings
        </Button>
      </Group>
      <Alert color="red" variant="outline" title="Delete project">
        <Group justify="space-between">
          <Text size="sm">Permanently deletes this project, its images, videos and all derived files.</Text>
          <Button color="red" variant="light" leftSection={<IconTrash size={16} />} loading={del.isPending}
            onClick={() => prompt(`Type the project name to confirm: ${project.name}`) === project.name && del.mutate(undefined, { onSuccess: () => nav("/projects") })}>
            Delete
          </Button>
        </Group>
      </Alert>
    </Stack>
  );
}
