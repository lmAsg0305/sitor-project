import 'dotenv/config';
import { ModelMessage } from 'ai';
import { createOpenAI } from '@ai-sdk/openai';
import { createMockModel } from './mock-model';
import { createInterface } from 'readline';
import { weatherTool, calculatorTool } from './tools.js';
import { agentLoop, BudgetState } from './agent-loop.js';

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

const messages: ModelMessage[] = [];
// 预算由调用方持有，跨轮持续累计——agentLoop 只负责消费它
const budget: BudgetState = { used: 0, limit: 15000 };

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

    await agentLoop(model, tools, messages, system, budget);

    ask();
  });
}

console.log('Super Agent v0.1 (type "exit" to quit)\n');
ask();
