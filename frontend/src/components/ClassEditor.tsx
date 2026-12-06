import { ActionIcon, Button, ColorInput, Group, Stack, Table, TagsInput, Text, TextInput, Tooltip } from "@mantine/core";
import { IconPlus, IconTrash } from "@tabler/icons-react";
import { useState } from "react";
import { useClassMutations } from "../api/hooks";
import type { ProjectClass } from "../api/types";

function Row({ c, projectId }: { c: ProjectClass; projectId: string }) {
  const { update, remove } = useClassMutations(projectId);
  const save = (patch: Partial<ProjectClass>) => update.mutate({ classId: c.id, ...patch });
  return (
    <Table.Tr>
      <Table.Td><Text size="sm" c="dimmed" className="mono">{c.index}</Text></Table.Td>
      <Table.Td>
        <TextInput size="xs" defaultValue={c.name} onBlur={(e) => e.currentTarget.value.trim() !== c.name && save({ name: e.currentTarget.value })} />
      </Table.Td>
      <Table.Td>
        <TextInput size="xs" placeholder="What it looks like (used in AI prompts)" defaultValue={c.description}
          onBlur={(e) => e.currentTarget.value !== c.description && save({ description: e.currentTarget.value })} />
      </Table.Td>
      <Table.Td>
        <TagsInput size="xs" placeholder="Aliases" defaultValue={c.prompt_aliases} onChange={(v) => save({ prompt_aliases: v })} />
      </Table.Td>
      <Table.Td w={130}>
        <ColorInput size="xs" defaultValue={c.color} onChangeEnd={(v) => v !== c.color && save({ color: v })} withEyeDropper={false} />
      </Table.Td>
      <Table.Td w={40}>
        <Tooltip label="Delete class">
          <ActionIcon variant="subtle" color="red" onClick={() => confirm(`Delete class "${c.name}"?`) && remove.mutate(c.id)}>
            <IconTrash size={16} />
          </ActionIcon>
        </Tooltip>
      </Table.Td>
    </Table.Tr>
  );
}

export function ClassEditor({ projectId, classes }: { projectId: string; classes: ProjectClass[] }) {
  const { add } = useClassMutations(projectId);
  const [name, setName] = useState("");
  const submit = () => {
    if (!name.trim()) return;
    add.mutate({ name }, { onSuccess: () => setName("") });
  };
  return (
    <Stack>
      <Text size="sm" c="dimmed">
        Classes are what the annotators will look for. Descriptions and aliases are passed to the vision models as prompts,
        so specific wording helps (e.g. “black rubber bumper plate, 45 cm diameter”).
      </Text>
      <Table>
        <Table.Thead>
          <Table.Tr><Table.Th w={40}>ID</Table.Th><Table.Th>Name</Table.Th><Table.Th>Description</Table.Th><Table.Th>Prompt aliases</Table.Th><Table.Th>Color</Table.Th><Table.Th /></Table.Tr>
        </Table.Thead>
        <Table.Tbody>{classes.map((c) => <Row key={c.id} c={c} projectId={projectId} />)}</Table.Tbody>
      </Table>
      <Group>
        <TextInput placeholder="New class name" value={name} onChange={(e) => setName(e.currentTarget.value)}
          onKeyDown={(e) => e.key === "Enter" && submit()} w={260} />
        <Button leftSection={<IconPlus size={16} />} onClick={submit} loading={add.isPending} variant="light">Add class</Button>
      </Group>
    </Stack>
  );
}
