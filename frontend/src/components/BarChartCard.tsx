import { Card, Center, Text } from "@mantine/core";
import { Bar, BarChart, CartesianGrid, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { LabelCount } from "../api/types";

/** Single-series horizontal bar: one hue, no legend (title names the series), direct value labels, hover tooltip. */
export function BarChartCard({ title, data, unit = "images", labelFormat }: {
  title: string; data: LabelCount[]; unit?: string; labelFormat?: (l: string) => string;
}) {
  const rows = data.map((d) => ({ ...d, label: labelFormat ? labelFormat(d.label) : d.label }));
  const height = Math.max(120, rows.length * 34 + 24);
  return (
    <Card>
      <Text size="sm" fw={600} mb="sm">{title}</Text>
      {rows.length === 0 ? (
        <Center h={120}><Text size="sm" c="dimmed">No data yet</Text></Center>
      ) : (
        <ResponsiveContainer width="100%" height={height}>
          <BarChart data={rows} layout="vertical" margin={{ left: 0, right: 40, top: 0, bottom: 0 }} barCategoryGap={8}>
            <CartesianGrid horizontal={false} stroke="var(--viz-grid)" />
            <XAxis type="number" allowDecimals={false} tick={{ fill: "var(--viz-text-secondary)", fontSize: 11 }} axisLine={false} tickLine={false} />
            <YAxis type="category" dataKey="label" width={130} tick={{ fill: "var(--viz-text-secondary)", fontSize: 12 }} axisLine={false} tickLine={false}
              tickFormatter={(v: string) => (v.length > 18 ? v.slice(0, 17) + "…" : v)} />
            <Tooltip
              cursor={{ fill: "rgba(255,255,255,0.04)" }}
              contentStyle={{ background: "var(--mantine-color-dark-7)", border: "1px solid var(--mantine-color-dark-4)", borderRadius: 8, fontSize: 12 }}
              labelStyle={{ color: "var(--mantine-color-text)" }} itemStyle={{ color: "var(--mantine-color-text)" }}
              formatter={(v: number) => [v.toLocaleString(), unit]}
            />
            <Bar dataKey="count" fill="var(--viz-series-1)" radius={[0, 4, 4, 0]} maxBarSize={22} isAnimationActive={false}>
              <LabelList dataKey="count" position="right" fill="var(--mantine-color-text)" fontSize={12} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}
