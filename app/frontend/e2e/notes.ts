import { expect, type APIRequestContext } from "@playwright/test";

/**
 * Notes live in the library since ADR-0025, so the seeded backend keeps the notes one test wrote for the next.
 * A test that counts or reads notes starts by deleting them all through the API.
 */
export async function deleteAllNotes(request: APIRequestContext): Promise<void> {
  const listed = await request.get("/api/v1/notes");
  expect(listed.ok()).toBe(true);
  const { items } = (await listed.json()) as { items: { video_id: string; note_id: string }[] };
  for (const note of items) {
    const done = await request.delete(`/api/v1/videos/${note.video_id}/notes/${note.note_id}`);
    expect(done.status()).toBe(204);
  }
}
