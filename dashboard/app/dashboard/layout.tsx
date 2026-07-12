"use client";

import { AppContextProvider, useApp } from "@/components/shell/AppContext";
import { Sidebar } from "@/components/shell/Sidebar";
import { IconLayoutSidebar } from "@tabler/icons-react";
import { cn } from "@/lib/utils";

// Inner shell component that consumes global sidebar / extraction states
function DashboardLayoutContent({ children }: { children: React.ReactNode }) {
  const { isSidebarHidden, setIsSidebarHidden, isExtracting } = useApp();

  return (
    <div className="flex min-h-screen w-full relative bg-background">
      {/* Sidebar with animated sliding width */}
      <div
        className={cn(
          "transition-all duration-300 ease-out-expo overflow-hidden shrink-0 border-r border-border bg-card flex flex-col",
          isSidebarHidden ? "w-0 border-r-0" : "w-64"
        )}
      >
        <Sidebar />
      </div>

      <main className="min-w-0 flex-1 px-10 py-8 relative">
        {/* Toggle Button to show the sidebar when hidden */}
        {isSidebarHidden && (
          <button
            onClick={() => setIsSidebarHidden(false)}
            disabled={isExtracting}
            className={cn(
              "absolute left-4 top-[32px] p-1.5 rounded border border-border bg-card text-muted-foreground hover:text-foreground transition-all duration-150 shadow-sm hover:shadow-md",
              isExtracting && "pointer-events-none opacity-40 cursor-not-allowed"
            )}
            title="Show sidebar"
          >
            <IconLayoutSidebar size={20} />
          </button>
        )}
        
        {/* Indent main layout content slightly when the show button is visible */}
        <div className={cn("transition-all duration-300", isSidebarHidden && "pl-8")}>
          {children}
        </div>
      </main>
    </div>
  );
}

export default function DashboardLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <AppContextProvider>
      <DashboardLayoutContent>{children}</DashboardLayoutContent>
    </AppContextProvider>
  );
}
