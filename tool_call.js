import "dotenv/config";
import express from "express";
import { z } from "zod";
import { initChatModel } from "langchain";
import { tool } from "@langchain/core/tools";
import { AIMessage, HumanMessage } from "@langchain/core/messages";
import {
  Annotation,
  START,
  END,
  StateGraph,
  MessagesAnnotation,
} from "@langchain/langgraph";
import { ToolNode, toolsCondition } from "@langchain/langgraph/prebuilt";
import { TavilySearch } from "@langchain/tavily";

const app = express();
app.use(express.json());

const llm = await initChatModel("gemini-3.5-flash-lite", {
  modelProvider: "google-genai",
});

const webSearchTool = new TavilySearch({
  maxResults: 5,
  topic: "general",
});

const weatherTool = tool(
  async ({ city }) => {
    const weather = {
      delhi: "35°C Sunny",
      mumbai: "30°C Cloudy",
      london: "20°C Rainy",
    };

    return weather[city.toLowerCase()] ?? "Weather not available";
  },
  {
    name: "weather",
    description: "Get current weather of a city.",
    schema: z.object({
      city: z.string(),
    }),
  },
);

const model = llm.bindTools([weatherTool, webSearchTool]);

const callModel = async (state) => {
  const response = await model.invoke(state.messages);

  return {
    messages: [response],
  };
};

const toolNode = new ToolNode([weatherTool, webSearchTool]);

const graph = new StateGraph(MessagesAnnotation)
  .addNode("agent", callModel)
  .addNode("tools", toolNode)

  .addEdge(START, "agent")

  .addConditionalEdges("agent", toolsCondition, {
    tools: "tools",
    __end__: END,
  })

  .addEdge("tools", "agent")

  .compile();

app.post("/chat", async (req, res) => {
  try {
    const { input } = req.body;

    const result = await graph.invoke({
      messages: [new HumanMessage(input)],
    });

    const lastMessage = result.messages[result.messages.length - 1];

    res.json({
      response: lastMessage.content,
    });
  } catch (err) {
    console.error(err);

    res.status(500).json({
      error: err.message,
    });
  }
});

app.listen(3000, () => {
  console.log("Server running on port 3000");
});
