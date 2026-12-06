import { Card, Group, Progress, SimpleGrid, Stack, Text, Tooltip } from "@mantine/core";
import { IconChevronRight } from "@tabler/icons-react";
import type { StageStatus } from "../api/types";
import { duration, num } from "../lib/format";
import { StatusBadge } from "./StatusBadge";

const BAR: Record<string, string> = { running: "blue", queued: "gray", succeeded: "teal", failed: "red", partial: "yellow", needs_review: "yellow" };

function StageCard({ s, index }: { s: StageStatus; index: number }) {
  const locked = !s.available;
  const pct = s.total_items ? (s.processed_items / s.total_items) * 100 : s.status === "succeeded" ? 100 : 0;
  return (
    <Card padding="sm" style={{ opacity: locked ? 0.55 : 1, height: "100%" }}>
      <Stack gap={8}>
        <Group justify="space-between" wrap="nowrap" gap={4}>
          <Text size="xs" c="dimmed" fw={600}>{String(index + 1).padStart(2, "0")}</Text>
          {locked ? (
            <Tooltip label={`Arrives in Phase ${s.phase}`}><span><StatusBadge status="locked" size="xs" /></span></Tooltip>
          ) : (
            <StatusBadge status={s.status} size="xs" />
          )}
        </Group>
        <Text size="sm" fw={600} lh={1.2}>{s.label}</Text>
        <Progress value={pct} size={4} color={BAR[s.status] ?? "gray"} animated={s.status === "running"} />
        {locked ? (
          <Text size="xs" c="dimmed">Phase {s.phase}</Text>
        ) : (
          <Stack gap={0}>
            <Text size="xs" c="dimmed" className="tabular-nums">{num(s.succeeded_items)} ok · {num(s.failed_items)} failed</Text>
            <Text size="xs" c="dimmed" className="tabular-nums">
              {s.active_jobs ? `${s.active_jobs} active job${s.active_jobs > 1 ? "s" : ""}` : `Time ${duration(s.duration_s)}`}
            </Text>
          </Stack>
        )}
      </Stack>
    </Card>
  );
}

export function PipelineView({ stages }: { stages: StageStatus[] }) {
  return (
    <SimpleGrid cols={{ base: 2, sm: 4, lg: 7 }} spacing="xs">
      {stages.map((s, i) => (
        <div key={s.stage} className="relative">
          <StageCard s={s} index={i} />
          {i < stages.length - 1 && (
            <IconChevronRight size={14} className="absolute top-1/2 -right-[11px] hidden -translate-y-1/2 lg:block"
              color="var(--mantine-color-dark-3)" />
          )}
        </div>
      ))}
    </SimpleGrid>
  );
}
