"use client";

import Collapsible from "@/components/ui/Collapsible";
import type { ToolCallRecord } from "@/lib/types";

interface InlinePlanProps {
  runId: string;
  toolCalls?: ToolCallRecord[] | null;
}

export default function InlinePlan({ runId, toolCalls }: InlinePlanProps) {
  const hasToolCalls = toolCalls && toolCalls.length > 0;

  if (!hasToolCalls) return null;

  return (
    <div className="mt-3 border-t border-od-border-light pt-2 space-y-2">
      {/* Tool calls toggle */}
      <Collapsible title="Tool Calls" count={toolCalls!.length}>
        <div className="mt-2 space-y-1">
          {toolCalls!.map((tc, i) => (
            <div key={i} className="flex items-start gap-2 text-xs text-od-muted pl-2">
              <span className="shrink-0 mt-0.5 w-1.5 h-1.5 rounded-full bg-od-green" />
              <span>
                <span className="font-mono text-od-green">{tc.tool}</span>
                {"path" in tc.input && tc.input.path != null && (
                  <span className="text-od-muted ml-1">({String(tc.input.path)})</span>
                )}
              </span>
            </div>
          ))}
        </div>
      </Collapsible>
    </div>
  );
}
