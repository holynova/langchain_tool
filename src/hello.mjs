import { ChatOpenAI } from "@langchain/openai";
import dotenv from "dotenv";
dotenv.config();

const model = new ChatOpenAI({
  modelName: "qwen-coder-turbo",
  apiKey: process.env.QWEN_API_KEY,
  configuration: {
    baseURL: process.env.QWEN_BASE_URL,
  },
});
const response = await model.invoke("天为什么是蓝色的");
console.log(response.content);
