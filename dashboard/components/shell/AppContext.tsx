"use client";

import React, { createContext, useContext, useState, useEffect } from "react";

interface AppContextType {
  isExtracting: boolean;
  setIsExtracting: (val: boolean) => void;
  isSidebarHidden: boolean;
  setIsSidebarHidden: (val: boolean) => void;
}

const AppContext = createContext<AppContextType | undefined>(undefined);

export function AppContextProvider({ children }: { children: React.ReactNode }) {
  const [isExtracting, setIsExtracting] = useState(false);
  const [isSidebarHidden, setIsSidebarHidden] = useState(false);

  // Prevent unload / reload / refresh when extracting
  useEffect(() => {
    const handleBeforeUnload = (e: BeforeUnloadEvent) => {
      if (isExtracting) {
        e.preventDefault();
        e.returnValue = "Document extraction is in progress. Leaving now will cancel the operation.";
        return e.returnValue;
      }
    };
    window.addEventListener("beforeunload", handleBeforeUnload);
    return () => {
      window.removeEventListener("beforeunload", handleBeforeUnload);
    };
  }, [isExtracting]);

  return (
    <AppContext.Provider
      value={{
        isExtracting,
        setIsExtracting,
        isSidebarHidden,
        setIsSidebarHidden,
      }}
    >
      {children}
    </AppContext.Provider>
  );
}

export function useApp() {
  const context = useContext(AppContext);
  if (!context) {
    throw new Error("useApp must be used within an AppContextProvider");
  }
  return context;
}
