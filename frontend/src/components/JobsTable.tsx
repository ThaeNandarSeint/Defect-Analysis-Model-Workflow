import { ActionIcon, Code, Group, Progress, Stack, Table, Text, Tooltip } from "@mantine/core";
import { IconPlayerStop, IconRefresh } from "@tabler/icons-react";
import { Fragment, useState } from "react";
import { useJobActions } from "../api/hooks";
import type { Job } from "../api/types";
import { ago, duration, num } from "../lib/format";
import { StatusBadge } from "./StatusBadge";

export function JobsTable({ jobs, projectId, compact = false }: { jobs: Job[]; projectId?: string; compact?: boolean }) {
  const { cancel, retry } = useJobActions(projectId);
  const [open, setOpen] = useState<string | null>(null);
  if (!jobs.length) return <Text size="sm" c="dimmed">No jobs yet.</Text>;
  return (
    <Table verticalSpacing="sm" highlightOnHover>
      <Table.Thead>
        <Table.Tr>
          <Table.Th>Job</Table.Th>
          <Table.Th w={130}>Status</Table.Th>
          <Table.Th w={200}>Progress</Table.Th>
          {!compact && <Table.Th w={170}>Items</Table.Th>}
          {!compact && <Table.Th w={90}>Time</Table.Th>}
          <Table.Th w={70} />
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {jobs.map((j) => {
          const active = j.status === "queued" || j.status === "running";
          return (
            <Fragment key={j.id}>
              <Table.Tr style={{ cursor: "pointer" }} onClick={() => setOpen(open === j.id ? null : j.id)}>
                <Table.Td>
                  <Text size="sm" lineClamp={1}>{j.title}</Text>
                  <Text size="xs" c="dimmed">{j.type} · {ago(j.created_at)}{j.attempts > 1 ? ` · attempt ${j.attempts}` : ""}</Text>
                </Table.Td>
                <Table.Td><StatusBadge status={j.status} /></Table.Td>
                <Table.Td>
                  <Group gap={8} wrap="nowrap">
                    <Progress value={j.progress * 100} size={4} flex={1} animated={j.status === "running"}
                      color={j.status === "failed" ? "red" : j.status === "succeeded" ? "teal" : "blue"} />
                    <Text size="xs" c="dimmed" w={34} ta="right" className="tabular-nums">{Math.round(j.progress * 100)}%</Text>
                  </Group>
                </Table.Td>
                {!compact && (
                  <Table.Td>
                    <Text size="xs" className="tabular-nums">
                      {num(j.succeeded_items)} ok · {num(j.skipped_items)} skipped · {num(j.failed_items)} failed
                    </Text>
                  </Table.Td>
                )}
                {!compact && <Table.Td><Text size="xs" className="tabular-nums">{duration(j.duration_s)}</Text></Table.Td>}
                <Table.Td onClick={(e) => e.stopPropagation()}>
                  {active && (
                    <Tooltip label="Cancel"><ActionIcon variant="subtle" color="gray" loading={cancel.isPending} onClick={() => cancel.mutate(j.id)}>
                      <IconPlayerStop size={16} /></ActionIcon></Tooltip>
                  )}
                  {(j.status === "failed" || j.status === "cancelled") && (
                    <Tooltip label="Retry (resumes where it stopped)"><ActionIcon variant="subtle" loading={retry.isPending} onClick={() => retry.mutate(j.id)}>
                      <IconRefresh size={16} /></ActionIcon></Tooltip>
                  )}
                </Table.Td>
              </Table.Tr>
              {open === j.id && (
                <Table.Tr>
                  <Table.Td colSpan={compact ? 4 : 6} bg="var(--mantine-color-dark-8)">
                    <Stack gap="xs">
                      {Object.keys(j.result).length > 0 && <Text size="xs"><b>Result:</b> <Code>{JSON.stringify(j.result)}</Code></Text>}
                      {j.error && <Code block color="red.9" mah={160} style={{ overflow: "auto" }}>{j.error}</Code>}
                      <Code block mah={180} style={{ overflow: "auto" }}>
                        {j.log.length ? j.log.map((l) => `${l.ts.slice(11, 19)}  ${l.msg}`).join("\n") : "No log lines."}
                      </Code>
                    </Stack>
                  </Table.Td>
                </Table.Tr>
              )}
            </Fragment>
          );
        })}
      </Table.Tbody>
    </Table>
  );
}
