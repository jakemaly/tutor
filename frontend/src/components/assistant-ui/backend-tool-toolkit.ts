import { defineToolkit } from "@assistant-ui/react";
import { HtmlPreviewTool, StudyElementTool, StudySetTool } from "./study-element-tool";

export const backendToolToolkit = defineToolkit({
  present_study_element: {
    type: "backend",
    display: "standalone",
    render: StudyElementTool,
  },
  present_study_elements: {
    type: "backend",
    display: "standalone",
    render: StudySetTool,
  },
  present_html_preview: {
    type: "backend",
    display: "standalone",
    render: HtmlPreviewTool,
  },
});
