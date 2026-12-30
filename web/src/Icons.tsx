import React from 'react';

interface IconProps {
  size?: number;
  className?: string;
}

const base = (size: number, className?: string) => ({
  width: size,
  height: size,
  viewBox: '0 0 24 24',
  fill: 'none',
  stroke: 'currentColor',
  strokeWidth: 1.75,
  strokeLinecap: 'round' as const,
  strokeLinejoin: 'round' as const,
  className,
  'aria-hidden': true as const,
});

export function IconJudge({ size = 20, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="8.5" />
      <path d="M6.2 6.8c2.6 2.1 2.6 8.3 0 10.4" />
      <path d="M17.8 6.8c-2.6 2.1-2.6 8.3 0 10.4" />
      <line x1="2.5" y1="12" x2="21.5" y2="12" strokeOpacity="0.45" />
    </svg>
  );
}

export function IconScore({ size = 20, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="3" y="4.5" width="18" height="15" rx="3" />
      <line x1="12" y1="4.5" x2="12" y2="19.5" />
      <path d="M6.5 10.5h2M6.5 14h2M15.5 10.5h2M15.5 14h2" />
    </svg>
  );
}

export function IconReplay({ size = 20, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="3" y="5" width="18" height="14" rx="3" />
      <polygon points="10,9 15.5,12 10,15" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconCoach({ size = 20, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M20 11.5a7.5 7.5 0 0 1-7.5 7.5c-1.3 0-2.5-.3-3.6-.9L4 19.5l1.3-4.2A7.5 7.5 0 1 1 20 11.5Z" />
    </svg>
  );
}

export function IconSettings({ size = 20, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="3.2" />
      <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9c.26.6.85 1 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1Z" />
    </svg>
  );
}

export function IconCamera({ size = 18, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M4 8.5A2.5 2.5 0 0 1 6.5 6h1.2l1.1-1.6A1.5 1.5 0 0 1 10 3.8h4a1.5 1.5 0 0 1 1.2.6L16.3 6h1.2A2.5 2.5 0 0 1 20 8.5v8a2.5 2.5 0 0 1-2.5 2.5h-11A2.5 2.5 0 0 1 4 16.5v-8Z" />
      <circle cx="12" cy="12.5" r="3.2" />
    </svg>
  );
}

export function IconStream({ size = 18, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="2.2" fill="currentColor" stroke="none" />
      <path d="M8.2 15.8a5.4 5.4 0 0 1 0-7.6" />
      <path d="M15.8 8.2a5.4 5.4 0 0 1 0 7.6" />
      <path d="M5.2 18.8a9.6 9.6 0 0 1 0-13.6" />
      <path d="M18.8 5.2a9.6 9.6 0 0 1 0 13.6" />
    </svg>
  );
}

export function IconRefresh({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M20 11a8 8 0 1 0 2 5.3" />
      <polyline points="20 5 20 11 14 11" />
    </svg>
  );
}

export function IconUpload({ size = 18, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 15V4" />
      <polyline points="7.5 8.5 12 4 16.5 8.5" />
      <path d="M4 15.5v2.2A2.3 2.3 0 0 0 6.3 20h11.4a2.3 2.3 0 0 0 2.3-2.3v-2.2" />
    </svg>
  );
}

export function IconChevronRight({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polyline points="9 6 15 12 9 18" />
    </svg>
  );
}

export function IconPlay({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polygon points="7 5 19 12 7 19" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconPause({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="6.5" y="5" width="3.8" height="14" rx="1.2" fill="currentColor" stroke="none" />
      <rect x="13.7" y="5" width="3.8" height="14" rx="1.2" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconStop({ size = 14, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconSkipBack({ size = 18, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 5a7.5 7.5 0 1 1-7.2 5.4" />
      <polyline points="8.5 5.2 4.6 5.2 4.6 9.1" />
      <text x="12" y="15.2" textAnchor="middle" fill="currentColor" stroke="none" fontSize="7.4" fontWeight="700" fontFamily="-apple-system, system-ui, sans-serif">10</text>
    </svg>
  );
}

export function IconSkipForward({ size = 18, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 5a7.5 7.5 0 1 0 7.2 5.4" />
      <polyline points="15.5 5.2 19.4 5.2 19.4 9.1" />
      <text x="12" y="15.2" textAnchor="middle" fill="currentColor" stroke="none" fontSize="7.4" fontWeight="700" fontFamily="-apple-system, system-ui, sans-serif">10</text>
    </svg>
  );
}

export function IconVolumeOn({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polygon points="11 5 6 9 3 9 3 15 6 15 11 19 11 5" fill="currentColor" fillOpacity="0.18" />
      <path d="M15.2 9.1a4.2 4.2 0 0 1 0 5.8" />
      <path d="M18 6.5a8 8 0 0 1 0 11" />
    </svg>
  );
}

export function IconVolumeOff({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polygon points="11 5 6 9 3 9 3 15 6 15 11 19 11 5" fill="currentColor" fillOpacity="0.12" />
      <line x1="20" y1="9.5" x2="15" y2="14.5" />
      <line x1="15" y1="9.5" x2="20" y2="14.5" />
    </svg>
  );
}

export function IconMoreHorizontal({ size = 17, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="6" cy="12" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="12" cy="12" r="1.4" fill="currentColor" stroke="none" />
      <circle cx="18" cy="12" r="1.4" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconRotateCw({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M20 11a8 8 0 1 1-2.3-5.6L20 8" />
      <polyline points="20 3.5 20 8 15.5 8" />
    </svg>
  );
}

export function IconStar({ size = 16, className, filled = false }: IconProps & { filled?: boolean }) {
  return (
    <svg {...base(size, className)}>
      <polygon
        points="12 3.2 14.8 8.9 21 9.8 16.5 14.2 17.6 20.4 12 17.5 6.4 20.4 7.5 14.2 3 9.8 9.2 8.9 12 3.2"
        fill={filled ? 'currentColor' : 'none'}
      />
    </svg>
  );
}

export function IconShare({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 14V3.5" />
      <polyline points="8 7.5 12 3.5 16 7.5" />
      <path d="M5 12.5v6a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2v-6" />
    </svg>
  );
}

export function IconClose({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <line x1="6" y1="6" x2="18" y2="18" />
      <line x1="18" y1="6" x2="6" y2="18" />
    </svg>
  );
}

export function IconCheck({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polyline points="5 12.5 9.8 17.2 19 7.5" />
    </svg>
  );
}

export function IconSparkles({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 3l1.7 5.3L19 10l-5.3 1.7L12 17l-1.7-5.3L5 10l5.3-1.7L12 3Z" />
      <path d="M19 16.5l.7 2.1L21.8 19.3l-2.1.7L19 22.1l-.7-2.1-2.1-.7 2.1-.7L19 16.5Z" />
    </svg>
  );
}

export function IconBolt({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polygon points="13 2.5 4.5 13 11.5 13 10.5 21.5 19.5 11 12.5 11 13 2.5" />
    </svg>
  );
}

export function IconArrowUp({ size = 17, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <line x1="12" y1="19" x2="12" y2="5" />
      <polyline points="6.5 10.5 12 5 17.5 10.5" />
    </svg>
  );
}

export function IconSliders({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <line x1="4" y1="7" x2="20" y2="7" />
      <line x1="4" y1="12" x2="20" y2="12" />
      <line x1="4" y1="17" x2="20" y2="17" />
      <circle cx="9" cy="7" r="2" fill="var(--surface, #141416)" />
      <circle cx="15" cy="12" r="2" fill="var(--surface, #141416)" />
      <circle cx="10" cy="17" r="2" fill="var(--surface, #141416)" />
    </svg>
  );
}

export function IconCorners({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M4 9V5.5A1.5 1.5 0 0 1 5.5 4H9" />
      <path d="M15 4h3.5A1.5 1.5 0 0 1 20 5.5V9" />
      <path d="M20 15v3.5a1.5 1.5 0 0 1-1.5 1.5H15" />
      <path d="M9 20H5.5A1.5 1.5 0 0 1 4 18.5V15" />
    </svg>
  );
}

export function IconMessage({ size = 16, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M4 6.5A2.5 2.5 0 0 1 6.5 4h11A2.5 2.5 0 0 1 20 6.5v8a2.5 2.5 0 0 1-2.5 2.5H9l-5 3.5V6.5Z" />
      <line x1="8" y1="9.2" x2="16" y2="9.2" />
      <line x1="8" y1="12.6" x2="13.5" y2="12.6" />
    </svg>
  );
}

export function IconUndo({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M4 10h11a5 5 0 1 1 0 10h-2" />
      <polyline points="8.5 5.5 4 10 8.5 14.5" />
    </svg>
  );
}

export function IconSwap({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polyline points="17 4 20.5 7.5 17 11" />
      <line x1="4" y1="7.5" x2="20.5" y2="7.5" />
      <polyline points="7 13 3.5 16.5 7 20" />
      <line x1="20" y1="16.5" x2="3.5" y2="16.5" />
    </svg>
  );
}

export function IconTrash({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polyline points="4.5 7 19.5 7" />
      <path d="M7 7l1 12.5a1.5 1.5 0 0 0 1.5 1.5h5a1.5 1.5 0 0 0 1.5-1.5L17 7" />
      <path d="M9.5 7V4.5a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1V7" />
    </svg>
  );
}

export function IconAlertTriangle({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0Z" />
      <line x1="12" y1="9" x2="12" y2="13.2" />
      <circle cx="12" cy="17" r="0.6" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconTrophy({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M6 4h12v5a6 6 0 0 1-12 0V4Z" />
      <path d="M6 6H4a2 2 0 0 0 0 4h2" />
      <path d="M18 6h2a2 2 0 0 1 0 4h-2" />
      <line x1="12" y1="15" x2="12" y2="19.5" />
      <line x1="8" y1="19.5" x2="16" y2="19.5" />
    </svg>
  );
}

export function IconXCircle({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="8.5" />
      <line x1="9" y1="9" x2="15" y2="15" />
      <line x1="15" y1="9" x2="9" y2="15" />
    </svg>
  );
}

export function IconTarget({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="8.5" />
      <circle cx="12" cy="12" r="4.5" />
      <circle cx="12" cy="12" r="1.2" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconActivity({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polyline points="3 12 7 12 10 5 14 19 17 12 21 12" />
    </svg>
  );
}

export function IconClock({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <circle cx="12" cy="12" r="8.5" />
      <polyline points="12 7.5 12 12 15.2 13.8" />
    </svg>
  );
}

export function IconLayers({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <polygon points="12 3 3 8 12 13 21 8 12 3" />
      <polyline points="3 12.5 12 17.5 21 12.5" />
      <polyline points="3 17 12 22 21 17" />
    </svg>
  );
}

export function IconEye({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M2.5 12s3.5-6.5 9.5-6.5 9.5 6.5 9.5 6.5-3.5 6.5-9.5 6.5S2.5 12 2.5 12Z" />
      <circle cx="12" cy="12" r="2.7" />
    </svg>
  );
}

export function IconFlag({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M5 20.5V4.5h12l-2.5 4.2L17 13H5" />
    </svg>
  );
}

export function IconEdit({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 20h8" />
      <path d="M16.5 3.8a2.1 2.1 0 0 1 3 3L7.5 18.8 3.5 20l1.2-4L16.5 3.8Z" />
    </svg>
  );
}

export function IconDownload({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12 4v11" />
      <polyline points="7.5 10.5 12 15 16.5 10.5" />
      <path d="M4 16.5v2A2 2 0 0 0 6 20.5h12a2 2 0 0 0 2-2v-2" />
    </svg>
  );
}

export function IconGrid({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="3.5" y="4.5" width="17" height="15" rx="2" />
      <line x1="12" y1="4.5" x2="12" y2="19.5" />
      <line x1="3.5" y1="12" x2="20.5" y2="12" />
    </svg>
  );
}

export function IconBell({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M18 9a6 6 0 1 0-12 0c0 6-2.5 7.5-2.5 7.5h17S18 15 18 9Z" />
      <path d="M10.2 19.5a2 2 0 0 0 3.6 0" />
    </svg>
  );
}

export function IconServer({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="3.5" y="4.5" width="17" height="6" rx="1.8" />
      <rect x="3.5" y="13.5" width="17" height="6" rx="1.8" />
      <circle cx="7.5" cy="7.5" r="0.8" fill="currentColor" stroke="none" />
      <circle cx="7.5" cy="16.5" r="0.8" fill="currentColor" stroke="none" />
    </svg>
  );
}

export function IconBarChart({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <line x1="5" y1="19" x2="19" y2="19" />
      <rect x="6.2" y="11.5" width="2.8" height="7.5" rx="0.8" />
      <rect x="10.6" y="7" width="2.8" height="12" rx="0.8" />
      <rect x="15" y="13.5" width="2.8" height="5.5" rx="0.8" />
    </svg>
  );
}

export function IconGoogle({ size = 16, className }: IconProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <path
        d="M21.35 12.23c0-.64-.06-1.26-.16-1.85H12v3.5h5.25a4.48 4.48 0 0 1-1.95 2.94v2.44h3.15c1.85-1.7 2.9-4.2 2.9-7.03Z"
        fill="currentColor"
      />
      <path
        d="M12 21.75c2.63 0 4.84-.87 6.45-2.36l-3.15-2.44c-.87.58-1.99.93-3.3.93-2.54 0-4.69-1.71-5.46-4.01H3.28v2.52A9.74 9.74 0 0 0 12 21.75Z"
        fill="currentColor"
        fillOpacity="0.82"
      />
      <path
        d="M6.54 13.87a5.85 5.85 0 0 1 0-3.74V7.61H3.28a9.74 9.74 0 0 0 0 8.78l3.26-2.52Z"
        fill="currentColor"
        fillOpacity="0.65"
      />
      <path
        d="M12 6.12c1.43 0 2.71.49 3.72 1.46l2.79-2.79C16.83 3.22 14.63 2.25 12 2.25a9.74 9.74 0 0 0-8.72 5.36l3.26 2.52C7.31 7.83 9.46 6.12 12 6.12Z"
        fill="currentColor"
        fillOpacity="0.9"
      />
    </svg>
  );
}

export function IconDatabase({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <ellipse cx="12" cy="5.5" rx="7.5" ry="2.8" />
      <path d="M4.5 5.5v6.5c0 1.55 3.36 2.8 7.5 2.8s7.5-1.25 7.5-2.8V5.5" />
      <path d="M4.5 12v6.5c0 1.55 3.36 2.8 7.5 2.8s7.5-1.25 7.5-2.8V12" />
    </svg>
  );
}

export function IconHardDrive({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M4 14h16l-1.8-8.2A2 2 0 0 0 16.24 4H7.76a2 2 0 0 0-1.96 1.8L4 14Z" />
      <rect x="4" y="14" width="16" height="5.5" rx="1.8" />
      <circle cx="8" cy="16.8" r="0.8" fill="currentColor" stroke="none" />
      <line x1="12" y1="16.8" x2="16.5" y2="16.8" />
    </svg>
  );
}

export function IconFlame({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <path d="M12.2 2.8c.5 3.1-1.9 4.7-2 7.2 1-.6 1.9-1.6 2.2-2.7 2.5 2 3.8 4.4 3.8 7.1a4.2 4.2 0 0 1-8.4 0c0-2.6 1.4-4.7 2.4-6.4.8-1.4 1.6-3.1 2-5.2Z" />
    </svg>
  );
}

export function IconCpu({ size = 15, className }: IconProps) {
  return (
    <svg {...base(size, className)}>
      <rect x="6.5" y="6.5" width="11" height="11" rx="2" />
      <rect x="9.5" y="9.5" width="5" height="5" rx="1" />
      <path d="M9.5 3.5v3M14.5 3.5v3M9.5 17.5v3M14.5 17.5v3M3.5 9.5h3M3.5 14.5h3M17.5 9.5h3M17.5 14.5h3" />
    </svg>
  );
}
