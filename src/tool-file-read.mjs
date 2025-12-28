import dotenv from "dotenv";
dotenv.config();
import {
  HumanMessage,
  SystemMessage,
  ToolMessage,
} from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import fs from "fs/promises";
import { z } from "zod";

const model = new ChatOpenAI({
  modelName: "qwen-coder-turbo",
  apiKey: process.env.QWEN_API_KEY,
  configuration: {
    baseURL: process.env.QWEN_BASE_URL,
  },
  temperature: 0,
});

// const readFileTool = new Tool({
//   name: "read_file",
//   description: "read file content",
//   func: async () => {},
//   // schema: 1,
// });

const readFileTool = tool(
  async ({ path }) => {
    const content = await fs.readFile(path, "utf-8");
    console.log(`[工具调用]:读取文件 ${path}, 成功读取${content.length}个字符`);
    return content;
  },
  {
    name: "read_file",
    description: "read file content",
    schema: z.object({
      path: z.string().describe("file path"),
    }),
  }
);
const tools = [readFileTool];
const modelWithTools = model.bindTools(tools);

const messages = [
  new SystemMessage(`
    你是一个代码解释助手, 可以使用工具读取代码并解释代码的运行原理。
    请按照以下步骤进行思考:
    1. 使用read_file工具读取文件内容
    2. 解释代码的运行原理
    3. 返回解释结果

    可用工具:
    - read_file: 读取文件内容
    `),
  new HumanMessage("读取hello.mjs文件内容, 并解释代码"),
];

let response = await modelWithTools.invoke(messages);
// console.log(response);
// console.log(response.content);
messages.push(response);

while (response.tool_calls?.length > 0) {
  console.log(`检测到${response.tool_calls.length}个工具调用`);

  const toolResults = await Promise.all(
    response.tool_calls.map(async (toolCall) => {
      const tool = tools.find((tool) => tool.name === toolCall.name);
      if (!tool) {
        throw new Error(`未找到工具${toolCall.name}`);
      } else {
        try {
          const result = await tool.invoke(toolCall.args);
          return result;
        } catch (e) {
          return `tool错误:${e.message}`;
        }
      }
    })
  );

  // messages.push(...toolResults);
  response.tool_calls.forEach((toolCall, index) => {
    messages.push(
      new ToolMessage({
        content: toolResults[index],
        toolCallId: toolCall.id,
      })
    );
  });
  response = await modelWithTools.invoke(messages);
}

console.log(response.content);
