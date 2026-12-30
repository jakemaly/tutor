import type { ToolCallMessagePartComponent } from "@assistant-ui/react";
import { GeneratedToolView } from "../study-element-tool";

export const DocumentCard: ToolCallMessagePartComponent = ({ args, result, status }) =>
  <GeneratedToolView tool="create_study_document" args={args} result={result} status={status} />;
