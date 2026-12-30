import { defineToolkit } from "@assistant-ui/react";
import { DocumentCard, HtmlPreviewTool, StudyElementTool, StudySetTool } from "./study-element-tool";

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
  create_study_document: {
    type: "backend",
    display: "standalone",
    render: DocumentCard,
  },
  present_html_preview: {
    type: "backend",
    display: "standalone",
    render: HtmlPreviewTool,
  },
});
