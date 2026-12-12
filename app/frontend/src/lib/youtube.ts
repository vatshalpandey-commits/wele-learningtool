import { tx } from "@/i18n";
/**
 * The YouTube link check done before anything is sent, mirroring the server's rules (wele/video/youtube.py, WF-01 1b):
 * watch, youtu.be, shorts, live and embed links are videos; a playlist link is refused with its reason; a video link that
 * also names a playlist is the single video. The server checks again; this only gives the reason at once.
 */
const SHORT_HOSTS = new Set(["youtu.be", "www.youtu.be"]);
const WATCH_HOSTS = new Set(["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtube-nocookie.com", "www.youtube-nocookie.com"]);
const VIDEO_ID = /^[\w-]{6,}$/;

export function youtubeLinkProblem(text: string): string | null {
  let url: URL;
  try {
    url = new URL(text.trim());
  } catch {
    return "That is not a YouTube link.";
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") return "That is not a YouTube link.";
  const host = url.hostname.toLowerCase();
  const segments = url.pathname.split("/").filter(Boolean);
  let id: string | null = null;
  if (SHORT_HOSTS.has(host)) {
    id = segments[0] ?? null;
  } else if (WATCH_HOSTS.has(host)) {
    if (segments[0] === "playlist") return "Playlists are not supported. Add one video at a time.";
    if (segments[0] === "watch") id = url.searchParams.get("v");
    else if (["shorts", "embed", "live", "v"].includes(segments[0] ?? "") && segments.length > 1) id = segments[1];
  } else {
    return "That is not a YouTube link.";
  }
  return id && VIDEO_ID.test(id) ? null : tx("That link does not point to one YouTube video.");
}
