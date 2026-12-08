const PATHS = {
  menu: "M4 7h16M4 12h16M4 17h16",
  close: "M6 6l12 12M18 6L6 18",
  chevron: "M6 9l6 6 6-6",
  plus: "M12 5v14M5 12h14",
  send: "M5 12h14M13 6l6 6-6 6",
  stop: "M7 7h10v10H7z",
  settings: "M12 15a3 3 0 100-6 3 3 0 000 6zm7-3l2-1-2-4-2 .5a7 7 0 00-1.5-1L15 4H9l-.5 2.5a7 7 0 00-1.5 1L5 7 3 11l2 1v1l-2 1 2 4 2-.5a7 7 0 001.5 1L9 20h6l.5-2.5a7 7 0 001.5-1l2 .5 2-4-2-1z",
  upload: "M12 16V4m0 0L7 9m5-5l5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3",
  trash: "M5 7h14M10 7V4h4v3m-7 0l1 13h8l1-13",
  alert: "M12 8v5m0 3.5v.01M10.3 3.9L2.5 18a2 2 0 001.7 3h15.6a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z",
} as const;

export function Icon({ name, size = 18 }: { name: keyof typeof PATHS; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true" focusable="false">
      <path d={PATHS[name]} />
    </svg>
  );
}
