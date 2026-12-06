import { Button, Center, Code, Stack, Text, Title } from "@mantine/core";
import { Link, useRouteError } from "react-router-dom";

export function RouteError() {
  const err = useRouteError() as Error | { statusText?: string };
  const msg = err instanceof Error ? err.message : err?.statusText ?? "Unknown error";
  return (
    <Center h="100vh">
      <Stack align="center" maw={560}>
        <Title order={3}>Something broke on this page</Title>
        <Code block>{msg}</Code>
        <Text size="sm" c="dimmed">Your data is safe: uploads and jobs live on the server.</Text>
        <Button component={Link} to="/" variant="light">Back to dashboard</Button>
      </Stack>
    </Center>
  );
}
