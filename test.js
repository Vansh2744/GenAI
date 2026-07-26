import { tool } from "@langchain/core/tools";
import {
  END,
  MemorySaver,
  MessagesAnnotation,
  START,
  StateGraph,
} from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { HumanMessage, initChatModel } from "langchain";
import { z } from "zod";
import express from "express";
import "dotenv/config";

const app = express();

app.use(express.json());

const checkPointer = new MemorySaver();

const hostAssigner = tool(
  async ({ site }) => {
    const host = 5000;
    return `${host} for ${site}`;
  },
  {
    name: "host_assigner",
    description:
      "This tool is used to Assign hosts to APplications and Websites",
    schema: z.object({ site: z.string() }),
  },
);

const llm = await initChatModel("gemini-3.5-flash-lite", {
  modelProvider: "google-genai",
});

const llmWithTools = llm.bindTools([hostAssigner]);

const toolNode = new ToolNode([hostAssigner]);

const callLLM = async (state) => {
  const res = await llmWithTools.invoke(state.messages);

  return { messages: [res] };
};

const graph = new StateGraph(MessagesAnnotation)
  .addNode("call_llm", callLLM)
  .addNode("tools", toolNode)
  .addEdge(START, "call_llm")
  .addConditionalEdges("call_llm", toolsCondition, {
    tools: "tools",
    __end__: END,
  })
  .addEdge("tools", "call_llm")
  .compile({ checkpointer: checkPointer });

app.post("/chat", async (req, res) => {
  const { input } = req.body;

  const response = await graph.invoke(
    { messages: [new HumanMessage(input)] },
    { configurable: { thread_id: "user1" } },
  );

  return res
    .status(200)
    .json({ ai: response.messages[response.messages.length - 1].content });
});

app.listen(8000, () => {
  console.log("listening to port : 8000");
});
