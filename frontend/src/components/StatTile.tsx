import { Card, Group, Text } from "@mantine/core";

export function StatTile({ label, value, hint, icon }: { label: string; value: React.ReactNode; hint?: React.ReactNode; icon?: React.ReactNode }) {
  return (
    <Card padding="md">
      <Group justify="space-between" align="flex-start" wrap="nowrap">
        <Text size="xs" c="dimmed" tt="uppercase" fw={600}>{label}</Text>
        {icon && <Text c="dimmed" lh={0}>{icon}</Text>}
      </Group>
      <Text fz={28} fw={600} mt={6} lh={1.1} className="tabular-nums">{value}</Text>
      {hint && <Text size="xs" c="dimmed" mt={4}>{hint}</Text>}
    </Card>
  );
}
