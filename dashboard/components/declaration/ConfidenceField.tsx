import { cn } from "@/lib/utils";

// Figma: field row + confidence legend inside "Extracted Fields" (84:602).
// PRD §5.2 FR-2.3. Confidence thresholds per DESIGN_SYSTEM §2.5 / FIGMA_TOKENS
// §1.6: ≥85 high (green), 70–84 medium (amber), <70 low (red).
function tone(confidence: number): { dot: string; text: string } {
  // Normalize confidence to 0-1 range if it is in 0-100 range
  const normalized = confidence > 1.0 ? confidence / 100 : confidence;
  if (normalized >= 0.85)
    return { dot: "bg-confidence-high", text: "text-confidence-high" };
  if (normalized >= 0.7)
    return { dot: "bg-confidence-medium", text: "text-confidence-medium" };
  return { dot: "bg-confidence-low", text: "text-confidence-low" };
}

/** Confidence pill — accepts a 0–1 or 0–100 score. */
export function ConfidencePill({ confidence }: { confidence: number }) {
  const normalized = confidence > 1.0 ? confidence / 100 : confidence;
  const t = tone(normalized);
  
  // Format percentage: round to 1 decimal place. Clean .0, e.g. 100.0% -> 100%
  const percentage = (normalized * 100).toFixed(1);
  const cleanPercentage = percentage.endsWith(".0") ? percentage.slice(0, -2) : percentage;

  return (
    <span className={cn("inline-flex items-center gap-1.5 text-badge", t.text)}>
      <span className={cn("size-1.5 rounded-full", t.dot)} />
      {cleanPercentage}%
    </span>
  );
}

export function ConfidenceField({
  label,
  value,
  rawValue,
  confidence,
  onChange,
  readOnly = false,
}: {
  label: string;
  value: string;
  rawValue: string;
  confidence: number | null;
  onChange?: (val: string) => void;
  readOnly?: boolean;
}) {
  return (
    <div className="flex items-center gap-4 border-b border-border px-5 py-2 last:border-b-0">
      <span className="w-[220px] shrink-0 text-body-sm text-muted-foreground">
        {label}
      </span>
      
      {/* If editable and onChange is provided, render input */}
      <span className="min-w-0 flex-1 flex items-center">
        {!readOnly && onChange ? (
          <input
            type="text"
            value={rawValue}
            onChange={(e) => onChange(e.target.value)}
            className="w-full bg-transparent py-1 px-1.5 text-body-sm text-foreground focus:bg-elevated hover:bg-elevated/50 focus:outline-none focus:ring-1 focus:ring-primary rounded transition-all"
            placeholder="—"
          />
        ) : (
          <span className="truncate text-body-sm text-foreground px-1.5">
            {value}
          </span>
        )}
      </span>

      <span className="flex w-[90px] shrink-0 justify-end">
        {confidence !== null ? (
          <ConfidencePill confidence={confidence} />
        ) : (
          <span className="text-body-sm text-faint pr-1.5">—</span>
        )}
      </span>
    </div>
  );
}
