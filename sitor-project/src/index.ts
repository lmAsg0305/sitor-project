import 'dotenv/config';
import { ModelMessage } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';
import { createMockModel } from './mock-model';
import { createInterface } from 'readline';
import { weatherTool, calculatorTool, allTools } from './tools.js';
import { agentLoop } from './agent-loop.js';
import { ToolRegistry } from './tool-registry.js';

const qwen = createOpenAI({
  baseURL: 'https://dashscope.aliyuncs.com/compatible-mode/v1',
  apiKey: process.env.DASHSCOPE_API_KEY,
});

const model = process.env.DASHSCOPE_API_KEY
  ? qwen.chat('qwen4-35b-a3b')
  : createMockModel();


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
如果用户的问题不够清晰，你会反问而不是瞎猜。

开发网页应用时，必须遵守以下脚手架约束：
- app/index.html 是预置的运行时脚手架，禁止创建、覆盖或修改它。
- 使用 app/App.tsx 作为应用入口，并使用 createRoot 渲染应用。
- 可复用 React 组件写入 app/ 下的独立 .tsx 文件，样式写入 app/styles.css。
- 生成完应用文件后，立即调用 start_preview 启动预览。`;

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
