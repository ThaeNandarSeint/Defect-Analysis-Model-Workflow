import { Alert, Badge, Card, Group, SimpleGrid, Stack, Table, Text, Title } from "@mantine/core";
import { IconAlertTriangle } from "@tabler/icons-react";
import { useSystemInfo } from "../api/hooks";
import { PageHeader } from "../components/PageHeader";
import { bytes } from "../lib/format";

const yes = (ok: boolean | undefined, label = ok ? "Available" : "Not available") => <Badge color={ok ? "teal" : "gray"} variant="light">{label}</Badge>;

export function Settings() {
  const { data: s } = useSystemInfo();
  if (!s) return null;
  const freePct = (s.storage.free_bytes / s.storage.total_bytes) * 100;
  const rows: [string, React.ReactNode][] = [
    ["CPU", `${s.platform.cpu} (${s.platform.cpu_count} cores)`],
    ["Memory", bytes(s.memory_bytes)],
    ["OS", `${s.platform.system} ${s.platform.release} · ${s.platform.machine}`],
    ["Python", s.platform.python],
    ["Apple Silicon", yes(s.platform.apple_silicon, s.platform.apple_silicon ? "Yes" : "No")],
    ["PyTorch", s.torch.installed ? s.torch.version : yes(false, "Not installed")],
    ["MPS", yes(s.torch.mps)],
    ["CUDA", yes(s.torch.cuda)],
    ["Recommended device", <Badge variant="outline">{s.recommended_device}</Badge>],
    ["OpenCV", s.opencv],
    ["ffmpeg / ffprobe", <Group gap={4}>{yes(!!s.ffmpeg.ffmpeg, s.ffmpeg.ffmpeg ? "ffmpeg" : "no ffmpeg")}{yes(!!s.ffmpeg.ffprobe, s.ffmpeg.ffprobe ? "ffprobe" : "no ffprobe")}</Group>],
  ];
  return (
    <>
      <PageHeader title="Settings" subtitle="Environment, hardware and storage. API keys are read from environment variables, never stored here." />
      <Stack>
        {s.warnings.map((w) => <Alert key={w} color="yellow" variant="light" icon={<IconAlertTriangle size={16} />}>{w}</Alert>)}
        <SimpleGrid cols={{ base: 1, lg: 2 }}>
          <Card>
            <Title order={5} mb="sm">Hardware & runtime</Title>
            <Table><Table.Tbody>{rows.map(([k, v]) => (
              <Table.Tr key={k}><Table.Td w={180}><Text size="sm" c="dimmed">{k}</Text></Table.Td><Table.Td><Text size="sm" component="div">{v}</Text></Table.Td></Table.Tr>
            ))}</Table.Tbody></Table>
          </Card>
          <Card>
            <Title order={5} mb="sm">Storage</Title>
            <Text size="sm">Backend: <b>{s.storage.backend}</b></Text>
            <Text size="xs" c="dimmed" className="mono" mb="sm">{s.storage.root}</Text>
            <Text size="sm">{bytes(s.storage.free_bytes)} free of {bytes(s.storage.total_bytes)} ({freePct < 1 ? "<1" : freePct.toFixed(0)}%)</Text>
            <Title order={5} mt="lg" mb="xs">AI providers</Title>
            <Text size="sm" c="dimmed">SAM 3.1, VLM Run and Qwen adapters are configured in Phase 2 through environment variables
              (<span className="mono">VLMRUN_API_KEY</span>, <span className="mono">DASHSCOPE_API_KEY</span>, <span className="mono">HF_TOKEN</span>, <span className="mono">SAM_REMOTE_URL</span>).</Text>
          </Card>
        </SimpleGrid>
      </Stack>
    </>
  );
}
