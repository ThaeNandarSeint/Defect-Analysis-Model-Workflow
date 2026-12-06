import { Badge, Loader } from "@mantine/core";
import { IconAlertTriangle, IconCheck, IconClock, IconLock, IconPlayerStop, IconX } from "@tabler/icons-react";

// Status always carries an icon + label, never color alone.
const MAP: Record<string, { color: string; label: string; icon: React.ReactNode }> = {
  queued: { color: "gray", label: "Queued", icon: <IconClock size={12} /> },
  running: { color: "blue", label: "Running", icon: <Loader size={10} color="blue" /> },
  extracting: { color: "blue", label: "Extracting", icon: <Loader size={10} color="blue" /> },
  succeeded: { color: "teal", label: "Succeeded", icon: <IconCheck size={12} /> },
  extracted: { color: "teal", label: "Extracted", icon: <IconCheck size={12} /> },
  failed: { color: "red", label: "Failed", icon: <IconX size={12} /> },
  needs_review: { color: "yellow", label: "Needs review", icon: <IconAlertTriangle size={12} /> },
  partial: { color: "yellow", label: "Partial", icon: <IconAlertTriangle size={12} /> },
  cancelled: { color: "gray", label: "Cancelled", icon: <IconPlayerStop size={12} /> },
  uploaded: { color: "gray", label: "Not extracted", icon: <IconClock size={12} /> },
  not_started: { color: "gray", label: "Not started", icon: <IconClock size={12} /> },
  locked: { color: "dark", label: "Locked", icon: <IconLock size={12} /> },
  active: { color: "teal", label: "Active", icon: <IconCheck size={12} /> },
  ready: { color: "teal", label: "Ready", icon: <IconCheck size={12} /> },
  stopping: { color: "yellow", label: "Stopping", icon: <Loader size={10} color="yellow" /> },
  stopped: { color: "gray", label: "Stopped", icon: <IconPlayerStop size={12} /> },
  production: { color: "teal", label: "Production", icon: <IconCheck size={12} /> },
  candidate: { color: "blue", label: "Candidate", icon: <IconClock size={12} /> },
  archived: { color: "gray", label: "Archived", icon: <IconLock size={12} /> },
  building: { color: "blue", label: "Exporting", icon: <Loader size={10} color="blue" /> },
  excluded: { color: "gray", label: "Excluded", icon: <IconX size={12} /> },
};

export function StatusBadge({ status, size = "sm" }: { status: string; size?: "xs" | "sm" | "md" }) {
  const m = MAP[status] ?? { color: "gray", label: status, icon: null };
  return (
    <Badge color={m.color} variant="light" size={size} leftSection={m.icon} styles={{ section: { display: "flex" } }}>
      {m.label}
    </Badge>
  );
}
