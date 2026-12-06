import { AppShell, Group, NavLink, ScrollArea, Stack, Text, ThemeIcon } from "@mantine/core";
import {
  IconCube, IconDatabase, IconFolders, IconLayoutDashboard, IconSettings,
} from "@tabler/icons-react";
import { NavLink as RouterLink, Outlet, useLocation } from "react-router-dom";

const main = [
  { to: "/", label: "Dashboard", icon: IconLayoutDashboard },
  { to: "/projects", label: "Projects", icon: IconFolders },
  { to: "/settings", label: "Settings", icon: IconSettings },
];

export function Layout() {
  const { pathname } = useLocation();
  return (
    <AppShell navbar={{ width: 240, breakpoint: "sm" }} padding="xl">
      <AppShell.Navbar p="sm">
        <Group gap="xs" px="xs" py="md">
          <ThemeIcon variant="light" size="lg"><IconCube size={20} /></ThemeIcon>
          <div>
            <Text fw={600} size="sm">CV Model Factory</Text>
            <Text size="xs" c="dimmed">local · v0.1</Text>
          </div>
        </Group>
        <ScrollArea flex={1}>
          <Stack gap={2}>
            {main.map((l) => (
              <NavLink
                key={l.to} component={RouterLink} to={l.to} label={l.label} leftSection={<l.icon size={18} />}
                active={l.to === "/" ? pathname === "/" : pathname.startsWith(l.to)}
              />
            ))}
          </Stack>
        </ScrollArea>
        <Group gap={6} px="xs" py="xs">
          <IconDatabase size={14} color="var(--mantine-color-dimmed)" />
          <Text size="xs" c="dimmed">Single-user local mode</Text>
        </Group>
      </AppShell.Navbar>
      <AppShell.Main>
        <div className="mx-auto max-w-7xl"><Outlet /></div>
      </AppShell.Main>
    </AppShell>
  );
}
