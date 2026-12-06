import { Badge, Button, Card, Group, Modal, SimpleGrid, Stack, TagsInput, Text, Textarea, TextInput } from "@mantine/core";
import { IconPlus } from "@tabler/icons-react";
import { useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { useCreateProject, useProjects } from "../api/hooks";
import { PageHeader } from "../components/PageHeader";
import { ago, num } from "../lib/format";

function CreateProjectModal({ opened, onClose }: { opened: boolean; onClose: () => void }) {
  const create = useCreateProject();
  const nav = useNavigate();
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [classes, setClasses] = useState<string[]>([]);
  const submit = () =>
    create.mutate(
      { name, description, classes: classes.map((c) => ({ name: c })) },
      { onSuccess: (p) => { onClose(); nav(`/projects/${p.id}/data`); } },
    );
  return (
    <Modal opened={opened} onClose={onClose} title="New project" size="lg">
      <Stack>
        <TextInput label="Project name" placeholder="Barbell Plate Detection" required value={name} onChange={(e) => setName(e.currentTarget.value)} data-autofocus />
        <Textarea label="Description" placeholder="Detect different types of barbell plates" autosize minRows={2} value={description} onChange={(e) => setDescription(e.currentTarget.value)} />
        <TagsInput label="Object classes" description="Press Enter after each. You can add descriptions and prompt aliases later."
          placeholder="bumper plate, iron plate, change plate" value={classes} onChange={setClasses} splitChars={[","]} />
        <Text size="xs" c="dimmed">Model: RF-DETR Small (default). Dataset, training and extraction settings use sensible defaults and can be edited in project settings.</Text>
        <Group justify="flex-end">
          <Button variant="default" onClick={onClose}>Cancel</Button>
          <Button onClick={submit} loading={create.isPending} disabled={!name.trim()}>Create project</Button>
        </Group>
      </Stack>
    </Modal>
  );
}

export function Projects() {
  const { data, isLoading } = useProjects();
  const [params, setParams] = useSearchParams();
  const opened = params.get("new") === "1";
  return (
    <>
      <PageHeader title="Projects" subtitle="Each project is an independent detection task with its own classes, data and models."
        actions={<Button leftSection={<IconPlus size={16} />} onClick={() => setParams({ new: "1" })}>New project</Button>} />
      <CreateProjectModal opened={opened} onClose={() => setParams({})} />
      {!isLoading && data?.length === 0 && (
        <Card py={48}>
          <Stack align="center" gap="xs">
            <Text fw={500}>No projects yet</Text>
            <Text size="sm" c="dimmed">Create one, e.g. “Detect different types of barbell plates”.</Text>
            <Button mt="sm" onClick={() => setParams({ new: "1" })}>Create your first project</Button>
          </Stack>
        </Card>
      )}
      <SimpleGrid cols={{ base: 1, sm: 2, lg: 3 }}>
        {data?.map((p) => (
          <Card key={p.id} component={Link} to={`/projects/${p.id}`} className="transition-colors hover:border-[var(--mantine-color-blue-7)]">
            <Group justify="space-between" wrap="nowrap" mb={4}>
              <Text fw={600} lineClamp={1}>{p.name}</Text>
              <Badge variant="outline" color="gray" size="sm">{p.model_type}</Badge>
            </Group>
            <Text size="sm" c="dimmed" lineClamp={2} mih={40}>{p.description || "No description"}</Text>
            <Group gap="lg" mt="md">
              <Text size="xs"><b>{p.class_count}</b> <Text span c="dimmed" size="xs">classes</Text></Text>
              <Text size="xs"><b>{num(p.image_count)}</b> <Text span c="dimmed" size="xs">images</Text></Text>
              <Text size="xs"><b>{p.video_count}</b> <Text span c="dimmed" size="xs">videos</Text></Text>
              <Text size="xs" c="dimmed" ml="auto">{ago(p.updated_at)}</Text>
            </Group>
          </Card>
        ))}
      </SimpleGrid>
    </>
  );
}
