/**
 * A title that is really a file name (ADR-0018): "videoplayback", "IMG_1234", a hash, a long run of digits, a name ending
 * in a video extension, or a long single token with an underscore or a digit ("lec_04_final_v2"). A one-word title such
 * as "Thermodynamics" is a name (H7).
 */
export function looksLikeFileName(title: string): boolean {
  const t = title.trim();
  return /^(videoplayback|untitled|IMG[_-]?\d|VID[_-]?\d|[0-9a-f]{8}(-[0-9a-f]{4}){0,3}|\d{6,})/i.test(t) || /\.(mp4|mkv|mov|webm|avi|m4v)$/i.test(t) || (/^[\w.-]+$/.test(t) && /[_\d]/.test(t) && t.length >= 12);
}
