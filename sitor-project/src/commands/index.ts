import type { ModelMessage } from 'ai';
import type { ToolRegistry } from '../tools/registry.ts';
import type { PromptBuilder, PromptContext } from '../context/prompt-builder.ts';
import type { UsageTracker } from '../usage/tracker.ts';
import type { SessionStore } from '../session/store.ts';
import type { MemoryStore } from '../memory/store.ts';

export interface CommandContext {
  messages: ModelMessage[];
  timestamps: Map<number, number>;
  registry: ToolRegistry;
  builder: PromptBuilder;
  tracker: UsageTracker;
  sessionStore: SessionStore;
  model: any;
  makePromptCtx: () => PromptContext;
  ask: () => void;
  memoryStore?: MemoryStore;
  [key: string]: any;
}

export type CommandHandler = (cmd: string, ctx: CommandContext) => boolean | 'async';

export function createDispatcher(handlers: CommandHandler[]): CommandHandler {
  return (cmd, ctx) => {
    for (const h of handlers) {
      const result = h(cmd, ctx);
      if (result) return result;
    }
    return false;
  };
}
