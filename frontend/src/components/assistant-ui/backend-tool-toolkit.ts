import { defineToolkit, type ToolCallMessagePartComponent } from "@assistant-ui/react";
import { HtmlPreviewTool, StudyElementTool, StudySetTool } from "./study-element-tool";

const backendTool = (render: ToolCallMessagePartComponent) =>
  ({ type: "backend", display: "standalone", render }) as const;

export const backendToolToolkit = defineToolkit({
  present_study_element: backendTool(StudyElementTool),
  present_study_elements: backendTool(StudySetTool),
  present_html_preview: backendTool(HtmlPreviewTool),
});
