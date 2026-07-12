"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  IconLayoutDashboard,
  IconFilePlus,
  IconHistory,
  IconSettings,
  IconHelp,
  IconLayoutSidebar,
  type Icon,
} from "@tabler/icons-react";
import { cn } from "@/lib/utils";
import { useApp } from "@/components/shell/AppContext";

// Figma: Components → Sidebar (68:17). App shell nav per ADR-015 —
// 256px sidebar with wordmark + five destinations, emerald active state.
const NAV_ITEMS: { href: string; label: string; icon: Icon; exact?: boolean }[] =
  [
    { href: "/dashboard", label: "Dashboard", icon: IconLayoutDashboard, exact: true },
    { href: "/dashboard/new", label: "New declaration", icon: IconFilePlus },
    { href: "/dashboard/history", label: "History", icon: IconHistory },
    { href: "/dashboard/settings", label: "Settings", icon: IconSettings },
    { href: "/dashboard/help", label: "Help", icon: IconHelp },
  ];

export function Sidebar() {
  const pathname = usePathname();
  const { isExtracting, setIsSidebarHidden } = useApp();

  return (
    <aside className="flex w-full flex-col gap-6 px-5 py-7 h-full">
      {/* Sidebar Header with Logo and Collapse Button */}
      <div className="flex items-center justify-between pb-2">
        <Link
          href={isExtracting ? "#" : "/"}
          onClick={(e) => {
            if (isExtracting) e.preventDefault();
          }}
          className={cn(
            "pl-2.5 transition-opacity",
            isExtracting && "pointer-events-none opacity-40 cursor-not-allowed"
          )}
        >
          <span className="text-xl font-medium text-foreground">LINTAS</span>
        </Link>
        <button
          onClick={() => setIsSidebarHidden(true)}
          disabled={isExtracting}
          className={cn(
            "p-1.5 rounded hover:bg-elevated text-muted-foreground hover:text-foreground transition-all duration-150",
            isExtracting && "pointer-events-none opacity-40 cursor-not-allowed"
          )}
          title="Collapse sidebar"
        >
          <IconLayoutSidebar size={20} />
        </button>
      </div>

      <nav className="flex flex-col gap-1.5">
        {NAV_ITEMS.map(({ href, label, icon: ItemIcon, exact }) => {
          const isActive = exact ? pathname === href : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={isExtracting ? "#" : href}
              onClick={(e) => {
                if (isExtracting) {
                  e.preventDefault();
                }
              }}
              aria-current={isActive ? "page" : undefined}
              className={cn(
                "flex items-center gap-3 rounded-md px-3 py-2.5 text-sm transition-colors duration-150 ease-out-expo",
                isActive
                  ? "bg-accent-subtle font-medium text-primary"
                  : "font-normal text-muted-foreground hover:bg-elevated hover:text-foreground",
                isExtracting && "pointer-events-none opacity-40 cursor-not-allowed"
              )}
            >
              <ItemIcon size={20} stroke={2} />
              {label}
            </Link>
          );
        })}
      </nav>
    </aside>
  );
}
