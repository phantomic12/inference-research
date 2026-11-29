/**
 * Rows per page for the source type index.
 *
 * Kept in one place because both the first page (the generic [type] route) and
 * the continuation pages (/source/2/ …) must agree on the slice size.
 */
export const SOURCE_PAGE_SIZE = 250;