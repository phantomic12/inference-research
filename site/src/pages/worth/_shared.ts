/** Rows per page for the /worth/ table. Both routes import this constant. */
export const WORTH_PAGE_SIZE = 100;

/** Page 1 keeps the canonical /worth/ URL; continuations live under /worth/N/. */
export function worthPageHref(page: number, base: string): string {
  return page === 1 ? `${base}worth/` : `${base}worth/${page}/`;
}
