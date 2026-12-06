import "@mantine/core/styles.layer.css";
import "@mantine/dropzone/styles.layer.css";
import "@mantine/notifications/styles.layer.css";
import "./index.css";

import { MantineProvider } from "@mantine/core";
import { Notifications } from "@mantine/notifications";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { createBrowserRouter, RouterProvider } from "react-router-dom";
import { Layout } from "./components/Layout";
import { RouteError } from "./components/RouteError";
import { Dashboard } from "./pages/Dashboard";
import { ProjectAnnotate } from "./pages/ProjectAnnotate";
import { ProjectData } from "./pages/ProjectData";
import { ProjectDatasets } from "./pages/ProjectDatasets";
import { ProjectTraining } from "./pages/ProjectTraining";
import { ProjectEvaluation } from "./pages/ProjectEvaluation";
import { ProjectInference } from "./pages/ProjectInference";
import { ProjectModels } from "./pages/ProjectModels";
import { ProjectReview } from "./pages/ProjectReview";
import { ProjectDetail } from "./pages/ProjectDetail";
import { ProjectOverview } from "./pages/ProjectOverview";
import { ProjectClasses, ProjectJobs, ProjectSettings } from "./pages/ProjectTabs";
import { Projects } from "./pages/Projects";
import { Settings } from "./pages/Settings";
import { theme } from "./theme";

const queryClient = new QueryClient({ defaultOptions: { queries: { staleTime: 5_000, retry: 1, refetchOnWindowFocus: true } } });

const router = createBrowserRouter([
  {
    element: <Layout />,
    errorElement: <RouteError />,
    children: [
      { path: "/", element: <Dashboard /> },
      { path: "/projects", element: <Projects /> },
      {
        path: "/projects/:projectId",
        element: <ProjectDetail />,
        children: [
          { index: true, element: <ProjectOverview /> },
          { path: "data", element: <ProjectData /> },
          { path: "classes", element: <ProjectClasses /> },
          { path: "annotate", element: <ProjectAnnotate /> },
          { path: "review", element: <ProjectReview /> },
          { path: "datasets", element: <ProjectDatasets /> },
          { path: "training", element: <ProjectTraining /> },
          { path: "evaluation", element: <ProjectEvaluation /> },
          { path: "models", element: <ProjectModels /> },
          { path: "inference", element: <ProjectInference /> },
          { path: "jobs", element: <ProjectJobs /> },
          { path: "settings", element: <ProjectSettings /> },
        ],
      },
      { path: "/settings", element: <Settings /> },
    ],
  },
]);

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MantineProvider theme={theme} forceColorScheme="dark">
      <Notifications position="bottom-right" />
      <QueryClientProvider client={queryClient}>
        <RouterProvider router={router} />
      </QueryClientProvider>
    </MantineProvider>
  </StrictMode>,
);
