/**
 * 子 Agent 派遣模块
 * ------------------------------------------------------------------
 * 负责把父 Agent 接到的复杂任务，派给一个全新的、上下文独立的子 Agent 执行。
 * 子 Agent 会在自己的对话历史里多轮调用工具，最终只把一段文本结论交回父 Agent。
 *
 * 导出：
 * - spawnAgent：执行单个子 Agent（内部跑一个“模型回合 → 调工具 → 再回合”的循环）。
 * - spawnParallel：受最大并发数约束，并行执行多个子 Agent。
 *
 * 设计约定：所有失败/拒绝都不抛异常，而是返回带前缀的说明字符串，
 * 这样父 Agent 可把它当作普通工具结果读取，Promise.all 也不会被单个失败带崩。
 */

import { type ModelMessage, streamText } from 'ai';
import type { ToolRegistry } from '../tools/registry.js';
import type { SubAgentRegistry } from './registry.js';
import type { SpawnRequest } from './types.js';

/** 派遣子 Agent 时由父层注入的共享运行环境 */
export interface SpawnContext {
  /** 子 Agent 使用的大模型实例（当前为宽松类型 any） */
  model: any;
  /** 工具注册中心，子 Agent 从中获取可调用的工具 */
  registry: ToolRegistry;
  /** 子 Agent 台账：负责编号、深度/并发校验、记录运行状态与结果 */
  agentRegistry: SubAgentRegistry;
  /** 生成父级系统提示词的函数，子 Agent 会在其基础上追加“子 Agent 模式”说明 */
  buildSystem: () => string;
  /** 当前所处的嵌套深度，用于限制“子 Agent 再派生子 Agent” */
  currentDepth: number;
}

/**
 * 预留的步数上限常量。
 * 注意：当前代码并未引用它，实际生效的是 spawnAgent 内部的 maxSteps = 30，
 * 属于遗留的不一致常量，维护时不要误以为它在生效。
 */
const SUB_AGENT_MAX_STEPS = 10;

/** 子 Agent 必须排除的工具：禁止它再次调用 spawn_agent，从工具层面防止无限递归派生 */
const EXCLUDED_TOOLS = new Set(['spawn_agent']);

/** 并行子 Agent 日志使用的 ANSI 颜色，按序号循环取色，便于在控制台区分不同 Agent */
const AGENT_COLORS = [
  '\x1b[36m', // cyan 青
  '\x1b[33m', // yellow 黄
  '\x1b[35m', // magenta 紫
  '\x1b[32m', // green 绿
  '\x1b[34m', // blue 蓝
];
/** 控制台颜色重置码 */
const RESET = '\x1b[0m';

/**
 * 生成带颜色的 Agent 日志前缀，例如 `[Agent-1:sub-1-a1b2]`。
 * @param index 并行场景下的序号（从 0 开始），决定颜色和展示编号
 * @param runId 本次运行的唯一 ID
 */
function agentTag(index: number, runId: string): string {
  const color = AGENT_COLORS[index % AGENT_COLORS.length];
  return `${color}[Agent-${index + 1}:${runId}]${RESET}`;
}

/**
 * 执行单个子 Agent，返回其最终结论文本（或错误/部分结果说明）。
 *
 * 流程：
 * 1. 校验嵌套深度与并发名额；
 * 2. 在台账中登记本次运行；
 * 3. 组装独立的消息历史、系统提示词与工具集；
 * 4. 进入最多 maxSteps 轮的工具调用循环，最后一步强制模型只做文字总结；
 * 5. 从最后一条 assistant 消息提取文本，标记台账完成并返回；
 * 6. 超时/异常时标记失败，超时还会尝试抢救已产生的部分文本。
 *
 * @param request  任务描述、可选工具与超时配置
 * @param ctx      父层注入的模型/工具/台账等共享环境
 * @param index    并行时的序号，仅用于日志着色
 */
export async function spawnAgent(request: SpawnRequest, ctx: SpawnContext, index = 0): Promise<string> {
  // 1. 准入校验：深度是否超限、当前活跃数是否已达并发上限
  const { ok, reason } = ctx.agentRegistry.canSpawn(ctx.currentDepth);
  if (!ok) return `[spawn] 拒绝: ${reason}`;

  // 2. 生成运行 ID、日志标签，并在台账中登记一条 running 记录
  const runId = ctx.agentRegistry.generateId();
  const tag = agentTag(index, runId);
  const run = {
    id: runId,
    task: request.task,
    status: 'running' as const,
    depth: ctx.currentDepth + 1, // 子 Agent 深度 = 父深度 + 1
    startedAt: new Date().toISOString(),
  };
  ctx.agentRegistry.register(run);

  // 超时时间：优先用请求指定值，否则默认 60s
  const timeout = request.timeout || 60000;
  // 单次执行允许的最大“模型回合数”，防止模型无限调用工具
  const maxSteps = 30;
  const ac = new AbortController();
  console.log(`  ${tag} 启动: ${request.task.slice(0, 50)}`);

  try {
    // 3. 初始化独立的对话历史，首条消息即任务本身
    const messages: ModelMessage[] = [{ role: 'user', content: request.task }];

    // 系统提示词 = 父级提示 + 子 Agent 专属行为约束
    const system =
      ctx.buildSystem() +
      '\n\n[子 Agent 模式] 你是一个被派出去执行具体任务的子 Agent。直接完成任务并输出结论，保持简洁。' +
      '\n当你需要同时获取多个独立信息时（比如读多个文件、搜多个关键词），尽可能在一次回复中并行调用多个工具，不要一个个串行调。';

    // 导出全部工具，但排除 spawn_agent（禁止子 Agent 再派生）；Unlocked 版本绕过工具层并发排队/hook
    const tools = ctx.registry.toAISDKFormatUnlocked(EXCLUDED_TOOLS);
    // 超时定时器：到点触发 abort，中断模型流式请求
    const timer = setTimeout(() => ac.abort(), timeout);

    try {
      // 4. 多轮工具调用循环：每轮是一次独立的模型请求
      let step = 0;
      while (step < maxSteps) {
        step++;
        const isLastStep = step === maxSteps;
        console.log(`  ${tag} Step ${step}/${maxSteps}${isLastStep ? ' (总结)' : ''}`);

        // 最后一步：追加指令并把 toolChoice 设为 none，强制模型输出文字总结、不再调工具
        if (isLastStep) {
          messages.push({
            role: 'user',
            content: '你已经收集了足够的信息。请直接输出文字总结，不要再调用任何工具。',
          });
        }

        const result = streamText({
          model: ctx.model,
          system,
          tools,
          toolChoice: isLastStep ? 'none' : 'auto', // 末轮强制不调工具，其余轮由模型自行决定
          messages,
          maxRetries: 0,
          abortSignal: ac.signal,
          providerOptions: { openai: { parallelToolCalls: true } }, // 允许模型一轮并行调用多个工具
          onError: () => {}, // 错误在下方流/response 中统一处理，这里吞掉回调
        });

        let hasToolCall = false;
        // 消费流式分片：用于打印调用日志，并判断本轮模型是否发起了工具调用
        for await (const part of result.fullStream) {
          if (part.type === 'tool-call') {
            hasToolCall = true;
            const argsPreview = JSON.stringify(part.input).slice(0, 80);
            console.log(`  ${tag} 调用 ${part.toolName}(${argsPreview})`);
          }
        }

        // response.messages 已包含本轮的 assistant 消息及工具执行结果，追加进历史供下一轮使用
        const response = await result.response;
        messages.push(...response.messages);

        // 本轮没有工具调用，说明模型已给出最终文字答案，结束循环
        if (!hasToolCall) break;
      }
    } finally {
      // 无论正常结束还是异常，都清理超时定时器，避免泄漏
      clearTimeout(timer);
    }

    // 5. 从历史中倒序找最后一条 assistant 消息，提取纯文本作为结论
    const lastAssistant = [...messages].reverse().find((m) => m.role === 'assistant');
    let result = '(无输出)';
    if (lastAssistant) {
      if (typeof lastAssistant.content === 'string') {
        result = lastAssistant.content;
      } else if (Array.isArray(lastAssistant.content)) {
        // content 为分片数组时，只拼接 text 类型分片（忽略 tool-call 等）
        result =
          lastAssistant.content
            .filter((p: any) => p.type === 'text')
            .map((p: any) => p.text)
            .join('') || '(无输出)';
      }
    }

    // 标记台账完成并返回结论
    ctx.agentRegistry.complete(runId, result);
    console.log(`  ${tag} 完成 ✓ (${result.length} 字符)`);
    return result;
  } catch (err: any) {
    // 6. 异常处理：区分超时与普通错误，统一转成文本返回，不向上抛异常
    const isAbort = err.name === 'AbortError' || ac.signal.aborted;
    const errorMsg = isAbort ? `执行超时 (${timeout / 1000}s)` : err.message || String(err);
    ctx.agentRegistry.fail(runId, errorMsg);
    console.log(`  ${tag} ${isAbort ? '超时' : '失败'} ✗: ${errorMsg}`);

    // 超时情况下尝试抢救最后一条 assistant 文本（可能是已生成但未走完的部分结论）
    if (isAbort) {
      const partial = [...messages].reverse().find((m) => m.role === 'assistant');
      if (partial) {
        const text =
          typeof partial.content === 'string'
            ? partial.content
            : Array.isArray(partial.content)
              ? partial.content
                  .filter((p: any) => p.type === 'text')
                  .map((p: any) => p.text)
                  .join('')
              : '';
        if (text) return `[部分结果] ${text}`;
      }
    }
    return `[sub-agent 执行失败] ${errorMsg}`;
  }
}

/**
 * 在最大并发数约束下并行执行多个子 Agent。
 *
 * 并发名额 = maxConcurrent - 当前活跃 run 数；超出名额的请求不会排队，而是直接返回拒绝说明。
 * 结果顺序与输入 requests 保持一致（先执行的，后追加被拒绝的）。
 *
 * @param requests 待执行的任务列表
 * @param ctx      共享运行环境
 * @returns 每项包含原始 task 与对应 result 文本
 */
export async function spawnParallel(
  requests: SpawnRequest[],
  ctx: SpawnContext,
): Promise<Array<{ task: string; result: string }>> {
  const maxConcurrent = ctx.agentRegistry.getConfig().maxConcurrent;
  const activeCount = ctx.agentRegistry.getActiveRuns().length;
  const available = maxConcurrent - activeCount;

  // 没有剩余名额：全部直接拒绝
  if (available <= 0) {
    return requests.map((r) => ({ task: r.task, result: `[spawn] 拒绝: 已达最大并发数 ${maxConcurrent}` }));
  }

  // 只执行前 available 个，其余记为拒绝（超出部分不排队等待）
  const toRun = requests.slice(0, available);
  const rejected = requests.slice(available);
  if (rejected.length > 0) {
    console.log(
      `  ⚠ 请求 ${requests.length} 个子 Agent，但最大并发为 ${maxConcurrent}，只执行前 ${toRun.length} 个`,
    );
  }

  console.log(`\n  ┌─ 派发 ${toRun.length} 个子 Agent 并行执行 ─┐`);

  // 并行执行；每个 spawnAgent 内部自行登记台账，且失败只返回字符串，不会 reject
  const results = await Promise.all(
    toRun.map(async (req, i) => {
      const result = await spawnAgent(req, ctx, i);
      return { task: req.task, result };
    }),
  );

  // 补全被拒绝任务的结果，保证返回数量与输入一致、顺序对齐
  for (const r of rejected) {
    results.push({ task: r.task, result: `[spawn] 拒绝: 超出最大并发数 ${maxConcurrent}，本次未执行` });
  }
  console.log(`  └─ 全部完成 (${results.length}/${requests.length}) ─┘\n`);
  return results;
}
