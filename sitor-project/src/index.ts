import 'dotenv/config';
import { ModelMessage } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';
import { createMockModel } from './mock-model';
import { createInterface } from 'readline';
import { weatherTool, calculatorTool, allTools } from './tools.js';
import { agentLoop } from './agent-loop.js';
import { ToolRegistry } from './tool-registry.js';

const openai = createOpenAI({
  apiKey: process.env.OPENAI_API_KEY,
});

const model = process.env.OPENAI_API_KEY ? openai.responses('gpt-5.3-codex') : createMockModel();

const tools = {
  get_weather: weatherTool,
  calculate: calculatorTool,
};

const rl = createInterface({
  input: process.stdin,
  output: process.stdout,
});

const registry = new ToolRegistry();
registry.register(...allTools);

console.log(`已注册 ${registry.getAll().length} 个工具：`);
for (const tool of registry.getAll()) {
  const flags = [
    tool.isConcurrencySafe ? '可并发' : '串行',
    tool.isReadOnly ? '只读' : '读写',
  ].join(', ');
  console.log(`  - ${tool.name}（${flags}）`);
}

const messages: ModelMessage[] = [];
const system = `你是 Super Agent，一个专注于软件开发的 AI 助手。
你说话简洁直接，喜欢用代码示例来解释问题。
如果用户的问题不够清晰，你会反问而不是瞎猜。`;

function ask() {
  rl.question('\nYou: ', async (input) => {
    const trimmed = input.trim();
    if (!trimmed || trimmed === 'exit') {
      console.log('Bye!');
      rl.close();
      return;
    }

    messages.push({ role: 'user', content: trimmed });

    await agentLoop(model, registry, messages, system);

    ask();
  });
}

console.log('Super Agent v0.1 (type "exit" to quit)\n');
ask();
