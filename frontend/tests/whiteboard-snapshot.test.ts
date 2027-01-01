import { expect, it } from "vitest";
import { exportSelection } from "../src/lib/whiteboard-snapshot";

it("retries a large selection at a smaller scale within the attachment limit", async () => {
  const scales: number[] = [];
  const editor = {
    toImage: async (_ids: string[], { scale }: { scale: number }) => {
      scales.push(scale);
      return { blob: new Blob([new Uint8Array((scale === 2 ? 5 : 3) * 1024 * 1024)]) };
    },
    getShapeAndDescendantIds: () => [],
  };
  const snapshot = await exportSelection(editor as never, []);
  expect(scales).toEqual([2, 1]);
  expect(snapshot.file.size).toBe(3 * 1024 * 1024);
});
