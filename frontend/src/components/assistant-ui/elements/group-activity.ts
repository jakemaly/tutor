// Follow-up suggestions render as buttons below the reply, not inside the tool activity group.
const UNGROUPED_TOOLS = new Set([
  "suggest_next_prompts",
  "present_study_element",
  "present_study_elements",
  "present_html_preview",
  "create_study_document",
]);

export function groupAdjacentTools(parts: readonly { type: string; toolName?: string }[]) {
  const groups: { groupKey: string | undefined; indices: number[] }[] = [];
  parts.forEach((part, index) => {
    if (part.type === "tool-call" && !UNGROUPED_TOOLS.has(part.toolName ?? "")) {
      const last = groups[groups.length - 1];
      if (last?.groupKey === "tools") last.indices.push(index);
      else groups.push({ groupKey: "tools", indices: [index] });
    } else groups.push({ groupKey: undefined, indices: [index] });
  });
  return groups;
}
